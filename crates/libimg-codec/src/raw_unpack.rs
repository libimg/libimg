use libimg_core::{
    BitDepth, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};
use serde::{Deserialize, Serialize};

use crate::DecodedImage;

/// Supported clean-room packed/unpacked Bayer sensor encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawPackFormat {
    /// Two 12-bit pixels packed into 3 bytes, MSB-first (`[p0[11:4], p0[3:0]<<4 | p1[11:8], p1[7:0]]`).
    Packed12Be,
    /// Two 12-bit pixels packed into 3 bytes, LSB-first (`[p0[7:0], (p1[3:0]<<4) | p0[11:8], p1[11:4]]`).
    Packed12Le,
    /// Four 14-bit pixels packed into 7 bytes, MSB-first bitstream.
    Packed14Be,
    /// Four 14-bit pixels packed into 7 bytes, LSB-first bitstream.
    Packed14Le,
    /// Unpacked 16-bit little-endian samples (masked to `bit_depth`).
    Unpacked16Le { bit_depth: u8 },
    /// Unpacked 16-bit big-endian samples (masked to `bit_depth`).
    Unpacked16Be { bit_depth: u8 },
}

impl RawPackFormat {
    /// Nominal sample bit depth of this packing layout.
    pub fn bit_depth(self) -> ImgResult<BitDepth> {
        match self {
            Self::Packed12Be | Self::Packed12Le => Ok(BitDepth::B12),
            Self::Packed14Be | Self::Packed14Le => Ok(BitDepth::B14),
            Self::Unpacked16Le { bit_depth } | Self::Unpacked16Be { bit_depth } => {
                if !(8..=16).contains(&bit_depth) {
                    return Err(ImgError::malformed_bounds(
                        "unpacked RAW bit depth must be in 8..=16",
                        None,
                        16,
                        u64::from(bit_depth),
                    ));
                }
                BitDepth::new(bit_depth)
            }
        }
    }

    /// Minimum tight packed bytes required for one row of `width` CFA samples.
    pub fn min_row_bytes(self, width: u32) -> ImgResult<usize> {
        let bits = u64::from(self.bit_depth()?.bits());
        let row_bytes_u64 = match self {
            Self::Packed12Be | Self::Packed12Le | Self::Packed14Be | Self::Packed14Le => {
                let total_bits = u64::from(width).checked_mul(bits).ok_or_else(|| {
                    ImgError::overflow("raw_row_bits", Some(u64::from(width)), Some(bits))
                })?;
                total_bits.div_ceil(8)
            }
            Self::Unpacked16Le { .. } | Self::Unpacked16Be { .. } => {
                u64::from(width).checked_mul(2).ok_or_else(|| {
                    ImgError::overflow("raw_row_bytes_16", Some(u64::from(width)), Some(2))
                })?
            }
        };
        usize::try_from(row_bytes_u64)
            .map_err(|_| ImgError::overflow("raw_row_bytes_usize", Some(row_bytes_u64), None))
    }
}

/// Geometry and packing descriptor for clean-room Bayer RAW unpack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawUnpackParams {
    pub width: u32,
    pub height: u32,
    pub pattern: CfaPatternAlias,
    pub pack: RawPackFormat,
    /// Optional byte stride between consecutive sensor rows (`None` = tight packed row bytes).
    pub row_stride_bytes: Option<usize>,
}

// Re-use canonical `libimg_core::CfaPattern`.
pub type CfaPatternAlias = libimg_core::CfaPattern;

/// Unpack packed 12-bit/14-bit/16-bit Bayer CFA bytes into a native `U16` single-channel
/// [`DecodedImage`] with `ChannelLayout::Cfa { pattern }`, enforcing `budget` before allocation.
pub fn unpack_raw_bayer(
    src: &[u8],
    params: RawUnpackParams,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    budget.validate()?;
    budget.check_bytes_read(src.len() as u64)?;
    budget.check_dimensions(params.width, params.height)?;

    let bit_depth = params.pack.bit_depth()?;
    let format = PixelFormat::new(
        ChannelLayout::Cfa {
            pattern: params.pattern,
        },
        SampleType::U16,
        bit_depth,
        false,
    )?;
    let mut spec = ImageSpec::new(params.width, params.height, format)?;
    spec.color = ColorInfo {
        primaries: Primaries::Unspecified,
        transfer: TransferFn::Linear,
        alpha: libimg_core::AlphaMode::Opaque,
        ..ColorInfo::default()
    };
    budget.check_spec(&spec)?;

    let min_row_bytes = params.pack.min_row_bytes(params.width)?;
    let row_stride = params.row_stride_bytes.unwrap_or(min_row_bytes);
    let raw_pack = match params.pack {
        RawPackFormat::Packed12Be => libimg_raw::RawPackFormat::Packed12Be,
        RawPackFormat::Packed12Le => libimg_raw::RawPackFormat::Packed12Le,
        RawPackFormat::Packed14Be => libimg_raw::RawPackFormat::Packed14Be,
        RawPackFormat::Packed14Le => libimg_raw::RawPackFormat::Packed14Le,
        RawPackFormat::Unpacked16Le { bit_depth } => {
            libimg_raw::RawPackFormat::Unpacked16Le { bit_depth }
        }
        RawPackFormat::Unpacked16Be { bit_depth } => {
            libimg_raw::RawPackFormat::Unpacked16Be { bit_depth }
        }
    };
    let out = libimg_raw::unpack::unpack_packed_rows_to_ne_bytes(
        src,
        params.width,
        params.height,
        raw_pack,
        row_stride,
        budget,
    )?;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierBStrip1D,
        supports_roi: true,
        supports_streaming: true,
        max_bit_depth: bit_depth.bits(),
        min_working_set_bytes: min_row_bytes as u64,
        ..DecodeCapabilities::default()
    };

    Ok(DecodedImage {
        spec,
        capabilities,
        data: out,
        gain_map: None,
    })
}

/// Pack native `U16` CFA samples into a tight packed RAW buffer using `pack`.
pub fn pack_raw_bayer(spec: &ImageSpec, data: &[u8], pack: RawPackFormat) -> ImgResult<Vec<u8>> {
    spec.format.validate()?;
    if spec.format.sample_type != SampleType::U16
        || !matches!(
            spec.format.layout,
            ChannelLayout::Cfa { .. } | ChannelLayout::Gray
        )
    {
        return Err(ImgError::unsupported(
            "RAW packer requires single-channel U16 CFA or Gray samples",
            None,
        ));
    }
    let expected_bytes = spec.buffer_bytes()?;
    if data.len() != expected_bytes {
        return Err(ImgError::malformed_bounds(
            "RAW pack buffer length mismatch",
            None,
            expected_bytes as u64,
            data.len() as u64,
        ));
    }
    let bits = pack.bit_depth()?.bits();
    let mask = u16::MAX >> (16 - bits);
    let min_row = pack.min_row_bytes(spec.width)?;
    let w = spec.width as usize;
    let h = spec.height as usize;
    let mut out = Vec::with_capacity(min_row * h);

    for y in 0..h {
        let row_bytes = &data[y * w * 2..(y + 1) * w * 2];
        let samples: Vec<u16> = row_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes([c[0], c[1]]) & mask)
            .collect();
        match pack {
            RawPackFormat::Packed12Be => pack_row_12_be(&samples, &mut out),
            RawPackFormat::Packed12Le => pack_row_12_le(&samples, &mut out),
            RawPackFormat::Packed14Be => pack_row_14_be(&samples, &mut out),
            RawPackFormat::Packed14Le => pack_row_14_le(&samples, &mut out),
            RawPackFormat::Unpacked16Le { .. } => {
                for &s in &samples {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
            RawPackFormat::Unpacked16Be { .. } => {
                for &s in &samples {
                    out.extend_from_slice(&s.to_be_bytes());
                }
            }
        }
    }
    Ok(out)
}

fn pack_row_12_be(samples: &[u16], out: &mut Vec<u8>) {
    let mut x = 0usize;
    while x + 1 < samples.len() {
        let p0 = samples[x] & 0x0FFF;
        let p1 = samples[x + 1] & 0x0FFF;
        out.push((p0 >> 4) as u8);
        out.push((((p0 & 0x0F) << 4) | (p1 >> 8)) as u8);
        out.push((p1 & 0xFF) as u8);
        x += 2;
    }
    if x < samples.len() {
        let p0 = samples[x] & 0x0FFF;
        out.push((p0 >> 4) as u8);
        out.push(((p0 & 0x0F) << 4) as u8);
    }
}

fn pack_row_12_le(samples: &[u16], out: &mut Vec<u8>) {
    let mut x = 0usize;
    while x + 1 < samples.len() {
        let p0 = samples[x] & 0x0FFF;
        let p1 = samples[x + 1] & 0x0FFF;
        out.push((p0 & 0xFF) as u8);
        out.push((((p1 & 0x0F) << 4) | (p0 >> 8)) as u8);
        out.push((p1 >> 4) as u8);
        x += 2;
    }
    if x < samples.len() {
        let p0 = samples[x] & 0x0FFF;
        out.push((p0 & 0xFF) as u8);
        out.push((p0 >> 8) as u8);
    }
}

fn pack_row_14_be(samples: &[u16], out: &mut Vec<u8>) {
    let mut acc: u32 = 0;
    let mut bits: u8 = 0;
    for &s in samples {
        acc = (acc << 14) | u32::from(s & 0x3FFF);
        bits += 14;
        while bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
        acc &= (1u32 << bits) - 1;
    }
    if bits > 0 {
        out.push(((acc << (8 - bits)) & 0xFF) as u8);
    }
}

fn pack_row_14_le(samples: &[u16], out: &mut Vec<u8>) {
    let mut acc: u32 = 0;
    let mut bits: u8 = 0;
    for &s in samples {
        acc |= u32::from(s & 0x3FFF) << bits;
        bits += 14;
        while bits >= 8 {
            out.push((acc & 0xFF) as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push((acc & 0xFF) as u8);
    }
}
