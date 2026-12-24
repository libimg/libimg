#![forbid(unsafe_code)]

//! Clean-room image decoders/encoders (`PNM`/`PAM`, `QOI`, `PNG`, `JPEG`, packed `RAW` Bayer,
//! `TIFF`, `WebP`, `OpenEXR`, `GIF`) and `B1–B10` adversarial container preflight guards for `libimg`.

#[cfg(feature = "dng")]
pub mod dng_codec;
#[cfg(feature = "exr")]
pub mod exr_codec;
#[cfg(feature = "gif")]
pub mod gif_codec;
#[cfg(feature = "jpeg")]
pub mod jpeg_codec;
#[cfg(feature = "png")]
pub mod png_codec;
#[cfg(feature = "pnm")]
pub mod pnm;
#[cfg(not(feature = "pnm"))]
mod pnm;
pub mod preflight;
#[cfg(feature = "qoi")]
pub mod qoi;
#[cfg(feature = "raw")]
pub mod raw_unpack;
pub mod stream;
#[cfg(feature = "tiff")]
pub mod tiff_codec;
#[cfg(feature = "webp")]
pub mod webp_codec;

use libimg_core::{
    ChannelLayout, CodecRegistry, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    ResourceBudget, SampleType,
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
    feature = "dng"
))]
use libimg_core::{CodecInfo, CodecOrigin, FormatProbe, SeekTier};
use serde::{Deserialize, Serialize};

#[cfg(feature = "dng")]
pub use dng_codec::{decode_dng, develop_dng, encode_dng};

#[cfg(feature = "exr")]
pub use exr_codec::{decode_exr, encode_exr};
#[cfg(feature = "gif")]
pub use gif_codec::{
    GifDecodedFrame, GifDisposal, GifFrameInput, decode_gif, decode_gif_frames, encode_gif,
    encode_gif_frames,
};
#[cfg(feature = "jpeg")]
pub use jpeg_codec::decode_jpeg;
#[cfg(feature = "png")]
pub use png_codec::{decode_png, encode_png};
#[cfg(feature = "pnm")]
pub use pnm::{PnmKind, decode_pnm, encode_pam, encode_pnm};
pub use preflight::{
    ContainerKind, PREFLIGHT_HEADER_WINDOW, PreflightReport, check_container_prefix_preflight,
    check_container_preflight, check_source_preflight, sniff_container,
};
#[cfg(feature = "qoi")]
pub use qoi::{decode_qoi, encode_qoi};
#[cfg(feature = "raw")]
pub use raw_unpack::{RawPackFormat, RawUnpackParams, pack_raw_bayer, unpack_raw_bayer};
#[cfg(feature = "tiff")]
pub use tiff_codec::{decode_tiff, decode_tiff_pages, encode_tiff};
#[cfg(feature = "webp")]
pub use webp_codec::{decode_webp, decode_webp_frames, encode_webp};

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
        }
    }

    /// Map a registry codec ID string to [`CodecFormat`].
    pub fn from_id(id: &str) -> Option<Self> {
        match id.to_ascii_lowercase().as_str() {
            "pnm" | "pam" | "pgm" | "ppm" => Some(Self::Pnm),
            "qoi" => Some(Self::Qoi),
            "png" | "apng" => Some(Self::Png),
            "jpeg" | "jpg" => Some(Self::Jpeg),
            "raw" | "bayer" => Some(Self::Raw),
            "dng" => Some(Self::Dng),
            "tiff" | "tif" => Some(Self::Tiff),
            "webp" => Some(Self::Webp),
            "exr" | "openexr" => Some(Self::Exr),
            "gif" => Some(Self::Gif),
            _ => None,
        }
    }
}

/// Owned decoded pixel raster paired with validated [`ImageSpec`] and [`DecodeCapabilities`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub spec: ImageSpec,
    pub capabilities: DecodeCapabilities,
    pub data: Vec<u8>,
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
        })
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
        for pair in self.data.chunks_exact(2) {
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
        for quad in self.data.chunks_exact(4) {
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
                for px in self.data.chunks_exact(2) {
                    let g = f32::from(px[0]) / 255.0;
                    let a = f32::from(px[1]) / 255.0;
                    out.push([g, g, g, a]);
                }
            }
            (SampleType::U8, ChannelLayout::Rgb) => {
                for px in self.data.chunks_exact(3) {
                    out.push([
                        f32::from(px[0]) / 255.0,
                        f32::from(px[1]) / 255.0,
                        f32::from(px[2]) / 255.0,
                        1.0,
                    ]);
                }
            }
            (SampleType::U8, ChannelLayout::Rgba) => {
                for px in self.data.chunks_exact(4) {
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
                for pair in self.data.chunks_exact(2) {
                    let g = f32::from(u16::from_ne_bytes([pair[0], pair[1]])) / scale;
                    out.push([g, g, g, 1.0]);
                }
            }
            (SampleType::U16, ChannelLayout::GrayAlpha) => {
                let scale =
                    f32::from((1u32 << self.spec.format.bit_depth.bits()).saturating_sub(1) as u16);
                for chunk in self.data.chunks_exact(4) {
                    let g = f32::from(u16::from_ne_bytes([chunk[0], chunk[1]])) / scale;
                    let a = f32::from(u16::from_ne_bytes([chunk[2], chunk[3]])) / scale;
                    out.push([g, g, g, a]);
                }
            }
            (SampleType::U16, ChannelLayout::Rgb) => {
                let scale =
                    f32::from((1u32 << self.spec.format.bit_depth.bits()).saturating_sub(1) as u16);
                for chunk in self.data.chunks_exact(6) {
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
                for chunk in self.data.chunks_exact(8) {
                    out.push([
                        f32::from(u16::from_ne_bytes([chunk[0], chunk[1]])) / scale,
                        f32::from(u16::from_ne_bytes([chunk[2], chunk[3]])) / scale,
                        f32::from(u16::from_ne_bytes([chunk[4], chunk[5]])) / scale,
                        f32::from(u16::from_ne_bytes([chunk[6], chunk[7]])) / scale,
                    ]);
                }
            }
            (SampleType::F32, ChannelLayout::Rgba) => {
                for chunk in self.data.chunks_exact(16) {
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
        can_encode: false,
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
        display_name: "Bayer RAW Unpack (12/14/16-bit)".to_owned(),
        probe: FormatProbe::new(
            "raw",
            "image/x-raw",
            vec!["raw".to_owned(), "cfa".to_owned(), "dng".to_owned()],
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

    Ok(())
}

/// Decode bytes by probing container magic and enforcing `budget` before allocation.
pub fn decode_auto(src: &[u8], budget: &ResourceBudget) -> ImgResult<(CodecFormat, DecodedImage)> {
    let report = check_container_preflight(src, budget)?;
    match report.container {
        #[cfg(feature = "png")]
        ContainerKind::Png => Ok((CodecFormat::Png, decode_png(src, budget)?)),
        #[cfg(feature = "jpeg")]
        ContainerKind::Jpeg => Ok((CodecFormat::Jpeg, decode_jpeg(src, budget)?)),
        #[cfg(feature = "qoi")]
        ContainerKind::Qoi => Ok((CodecFormat::Qoi, decode_qoi(src, budget)?)),
        #[cfg(feature = "pnm")]
        ContainerKind::Pnm => Ok((CodecFormat::Pnm, decode_pnm(src, budget)?)),
        #[cfg(any(feature = "tiff", feature = "dng"))]
        ContainerKind::Tiff => {
            #[cfg(feature = "dng")]
            if libimg_raw::looks_like_dng(src) {
                return Ok((CodecFormat::Dng, decode_dng(src, budget)?));
            }
            #[cfg(feature = "tiff")]
            {
                Ok((CodecFormat::Tiff, decode_tiff(src, budget)?))
            }
            #[cfg(not(feature = "tiff"))]
            Err(ImgError::unsupported(
                "TIFF input is not a Bayer CFA DNG and the `tiff` codec feature is disabled",
                Some(0),
            ))
        }
        #[cfg(feature = "webp")]
        ContainerKind::Webp => Ok((CodecFormat::Webp, decode_webp(src, budget)?)),
        #[cfg(feature = "exr")]
        ContainerKind::OpenExr => Ok((CodecFormat::Exr, decode_exr(src, budget)?)),
        #[cfg(feature = "gif")]
        ContainerKind::Gif => Ok((CodecFormat::Gif, decode_gif(src, budget)?)),
        other => Err(ImgError::unsupported(
            format!("no built-in enabled decoder for detected container {other:?}"),
            Some(0),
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
        CodecFormat::Jpeg => Err(ImgError::unsupported(
            "JPEG encoding is not enabled in built-in clean-room codecs",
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
