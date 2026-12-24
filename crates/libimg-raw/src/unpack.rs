use libimg_core::{
    AlphaMode, BitDepth, CfaPattern, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, ImgResult, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};
use serde::{Deserialize, Serialize};

/// Primary Bayer color filter array channel at a sensor coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CfaChannel {
    Red,
    GreenOnRedRow,
    GreenOnBlueRow,
    Blue,
}

impl CfaChannel {
    /// Coarse RGB index (`0 = R, 1 = G, 2 = B`).
    #[inline]
    pub const fn rgb_index(self) -> usize {
        match self {
            Self::Red => 0,
            Self::GreenOnRedRow | Self::GreenOnBlueRow => 1,
            Self::Blue => 2,
        }
    }
}

/// Validate that `pattern` is one of the four 2x2 Bayer CFA layouts.
#[inline]
pub fn validate_bayer_pattern(pattern: CfaPattern) -> ImgResult<()> {
    match pattern {
        CfaPattern::Rggb | CfaPattern::Bggr | CfaPattern::Grbg | CfaPattern::Gbrg => Ok(()),
        CfaPattern::XTrans6x6 | CfaPattern::FourColor => Err(ImgError::unsupported(
            format!("2x2 Bayer pattern required, got {pattern:?}"),
            None,
        )),
    }
}

/// Return the 2x2 CFA phase index `0..4` (`(y & 1) * 2 + (x & 1)`).
#[inline]
pub const fn bayer_phase_index(x: u32, y: u32) -> usize {
    (((y & 1) << 1) | (x & 1)) as usize
}

/// Resolve the Bayer CFA channel at `(x, y)` for `pattern`.
#[inline]
pub fn bayer_channel_at(pattern: CfaPattern, x: u32, y: u32) -> ImgResult<CfaChannel> {
    let phase = bayer_phase_index(x, y);
    match pattern {
        CfaPattern::Rggb => Ok(match phase {
            0 => CfaChannel::Red,
            1 => CfaChannel::GreenOnRedRow,
            2 => CfaChannel::GreenOnBlueRow,
            _ => CfaChannel::Blue,
        }),
        CfaPattern::Bggr => Ok(match phase {
            0 => CfaChannel::Blue,
            1 => CfaChannel::GreenOnBlueRow,
            2 => CfaChannel::GreenOnRedRow,
            _ => CfaChannel::Red,
        }),
        CfaPattern::Grbg => Ok(match phase {
            0 => CfaChannel::GreenOnRedRow,
            1 => CfaChannel::Red,
            2 => CfaChannel::Blue,
            _ => CfaChannel::GreenOnBlueRow,
        }),
        CfaPattern::Gbrg => Ok(match phase {
            0 => CfaChannel::GreenOnBlueRow,
            1 => CfaChannel::Blue,
            2 => CfaChannel::Red,
            _ => CfaChannel::GreenOnRedRow,
        }),
        CfaPattern::XTrans6x6 | CfaPattern::FourColor => Err(ImgError::unsupported(
            format!("2x2 Bayer pattern required, got {pattern:?}"),
            None,
        )),
    }
}

/// Shift a 2x2 Bayer pattern when cropping by `(origin_x, origin_y)`.
pub fn shift_bayer_pattern(
    pattern: CfaPattern,
    origin_x: u32,
    origin_y: u32,
) -> ImgResult<CfaPattern> {
    validate_bayer_pattern(pattern)?;
    let tl = bayer_channel_at(pattern, origin_x, origin_y)?;
    Ok(match tl {
        CfaChannel::Red => CfaPattern::Rggb,
        CfaChannel::Blue => CfaPattern::Bggr,
        CfaChannel::GreenOnRedRow => CfaPattern::Grbg,
        CfaChannel::GreenOnBlueRow => CfaPattern::Gbrg,
    })
}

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
    pub pattern: CfaPattern,
    pub pack: RawPackFormat,
    /// Optional byte stride between consecutive sensor rows (`None` = tight packed row bytes).
    pub row_stride_bytes: Option<usize>,
}

/// Validated native 16-bit single-channel Bayer CFA mosaic raster.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawMosaicBuffer {
    pub spec: ImageSpec,
    pub samples: Vec<u16>,
    pub capabilities: DecodeCapabilities,
}

impl RawMosaicBuffer {
    /// Construct a validated [`RawMosaicBuffer`] from native `u16` CFA samples.
    pub fn new(
        width: u32,
        height: u32,
        pattern: CfaPattern,
        bit_depth: BitDepth,
        samples: Vec<u16>,
    ) -> ImgResult<Self> {
        validate_bayer_pattern(pattern)?;
        if !(8..=16).contains(&bit_depth.bits()) {
            return Err(ImgError::malformed_bounds(
                "RAW mosaic bit depth must be in 8..=16",
                None,
                16,
                u64::from(bit_depth.bits()),
            ));
        }
        let format = PixelFormat::new(
            ChannelLayout::Cfa { pattern },
            SampleType::U16,
            bit_depth,
            false,
        )?;
        let mut spec = ImageSpec::new(width, height, format)?;
        spec.color = ColorInfo {
            primaries: Primaries::Unspecified,
            transfer: TransferFn::Linear,
            alpha: AlphaMode::Opaque,
            ..ColorInfo::default()
        };
        let expected_px = usize::try_from(spec.pixel_count()?)
            .map_err(|_| ImgError::overflow("raw_mosaic_pixels", None, None))?;
        if samples.len() != expected_px {
            return Err(ImgError::malformed_bounds(
                "RAW mosaic sample count mismatch",
                None,
                expected_px as u64,
                samples.len() as u64,
            ));
        }
        let capabilities = DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: true,
            supports_streaming: true,
            max_bit_depth: bit_depth.bits(),
            min_working_set_bytes: spec.row_bytes()? as u64,
            ..DecodeCapabilities::default()
        };
        Ok(Self {
            spec,
            samples,
            capabilities,
        })
    }

    /// Reconstruct a [`RawMosaicBuffer`] from native-endian `U16` CFA raster bytes.
    pub fn from_ne_bytes(
        spec: ImageSpec,
        capabilities: DecodeCapabilities,
        data: &[u8],
    ) -> ImgResult<Self> {
        spec.format.validate()?;
        if !(8..=16).contains(&spec.format.bit_depth.bits()) {
            return Err(ImgError::malformed_bounds(
                "RawMosaicBuffer bit depth must be in 8..=16",
                None,
                16,
                u64::from(spec.format.bit_depth.bits()),
            ));
        }
        if spec.format.sample_type != SampleType::U16 {
            return Err(ImgError::unsupported(
                format!(
                    "RawMosaicBuffer requires SampleType::U16, got {:?}",
                    spec.format.sample_type
                ),
                None,
            ));
        }
        let pattern = match spec.format.layout {
            ChannelLayout::Cfa { pattern } => pattern,
            other => {
                return Err(ImgError::unsupported(
                    format!("RawMosaicBuffer requires ChannelLayout::Cfa, got {other:?}"),
                    None,
                ));
            }
        };
        validate_bayer_pattern(pattern)?;
        let expected_bytes = spec.buffer_bytes()?;
        if data.len() != expected_bytes {
            return Err(ImgError::malformed_bounds(
                "RawMosaicBuffer byte length mismatch",
                None,
                expected_bytes as u64,
                data.len() as u64,
            ));
        }
        let mut samples = Vec::with_capacity(data.len() / 2);
        for pair in data.chunks_exact(2) {
            samples.push(u16::from_ne_bytes([pair[0], pair[1]]));
        }
        Ok(Self {
            spec,
            samples,
            capabilities,
        })
    }

    /// Serialize `samples` into native-endian `u16` bytes matching `self.spec`.
    pub fn to_ne_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.samples.len() * 2);
        for &s in &self.samples {
            out.extend_from_slice(&s.to_ne_bytes());
        }
        out
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.spec.width
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.spec.height
    }

    #[inline]
    pub const fn bit_depth(&self) -> BitDepth {
        self.spec.format.bit_depth
    }

    pub fn pattern(&self) -> ImgResult<CfaPattern> {
        match self.spec.format.layout {
            ChannelLayout::Cfa { pattern } => Ok(pattern),
            other => Err(ImgError::unsupported(
                format!("expected CFA layout, got {other:?}"),
                None,
            )),
        }
    }

    #[inline]
    pub fn sample_at(&self, x: u32, y: u32) -> Option<u16> {
        if x >= self.spec.width || y >= self.spec.height {
            return None;
        }
        let idx = (y as usize) * (self.spec.width as usize) + (x as usize);
        self.samples.get(idx).copied()
    }
}

/// Unpack packed 12-bit/14-bit/16-bit Bayer CFA bytes into a validated [`RawMosaicBuffer`],
/// enforcing `budget` before allocation.
pub fn unpack_raw_bayer(
    src: &[u8],
    params: RawUnpackParams,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    budget.validate()?;
    budget.check_bytes_read(src.len() as u64)?;
    budget.check_dimensions(params.width, params.height)?;
    validate_bayer_pattern(params.pattern)?;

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
        alpha: AlphaMode::Opaque,
        ..ColorInfo::default()
    };
    budget.check_spec(&spec)?;

    let min_row_bytes = params.pack.min_row_bytes(params.width)?;
    let row_stride = params.row_stride_bytes.unwrap_or(min_row_bytes);
    if row_stride < min_row_bytes {
        return Err(ImgError::malformed_bounds(
            "RAW row_stride_bytes smaller than minimum packed row",
            None,
            min_row_bytes as u64,
            row_stride as u64,
        ));
    }
    let required_src_bytes = u64::from(params.height)
        .checked_mul(row_stride as u64)
        .ok_or_else(|| {
            ImgError::overflow(
                "raw_src_bytes",
                Some(u64::from(params.height)),
                Some(row_stride as u64),
            )
        })?;
    if (src.len() as u64) < required_src_bytes {
        return Err(ImgError::malformed_bounds(
            "truncated packed RAW Bayer buffer",
            Some(src.len() as u64),
            required_src_bytes,
            src.len() as u64,
        ));
    }

    let px_count = usize::try_from(spec.pixel_count()?)
        .map_err(|_| ImgError::overflow("raw_unpack_pixels", None, None))?;
    let mut samples = Vec::with_capacity(px_count);
    let w = params.width as usize;
    let h = params.height as usize;

    for y in 0..h {
        let row_start = y * row_stride;
        let row = &src[row_start..row_start + min_row_bytes];
        match params.pack {
            RawPackFormat::Packed12Be => unpack_row_12_be(row, w, &mut samples)?,
            RawPackFormat::Packed12Le => unpack_row_12_le(row, w, &mut samples)?,
            RawPackFormat::Packed14Be => unpack_row_14_be(row, w, &mut samples)?,
            RawPackFormat::Packed14Le => unpack_row_14_le(row, w, &mut samples)?,
            RawPackFormat::Unpacked16Le { bit_depth: bits } => {
                let mask = u16::MAX >> (16 - bits);
                for pair in row.chunks_exact(2) {
                    samples.push(u16::from_le_bytes([pair[0], pair[1]]) & mask);
                }
            }
            RawPackFormat::Unpacked16Be { bit_depth: bits } => {
                let mask = u16::MAX >> (16 - bits);
                for pair in row.chunks_exact(2) {
                    samples.push(u16::from_be_bytes([pair[0], pair[1]]) & mask);
                }
            }
        }
    }

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierBStrip1D,
        supports_roi: true,
        supports_streaming: true,
        max_bit_depth: bit_depth.bits(),
        min_working_set_bytes: min_row_bytes as u64,
        ..DecodeCapabilities::default()
    };

    Ok(RawMosaicBuffer {
        spec,
        samples,
        capabilities,
    })
}

/// Pack a [`RawMosaicBuffer`] into tight packed RAW bytes using `pack`.
pub fn pack_raw_bayer(mosaic: &RawMosaicBuffer, pack: RawPackFormat) -> ImgResult<Vec<u8>> {
    mosaic.spec.format.validate()?;
    if mosaic.spec.format.sample_type != SampleType::U16
        || !matches!(
            mosaic.spec.format.layout,
            ChannelLayout::Cfa { .. } | ChannelLayout::Gray
        )
    {
        return Err(ImgError::unsupported(
            "RAW packer requires single-channel U16 CFA or Gray samples",
            None,
        ));
    }
    let expected_px = usize::try_from(mosaic.spec.pixel_count()?)
        .map_err(|_| ImgError::overflow("raw_pack_pixels", None, None))?;
    if mosaic.samples.len() != expected_px {
        return Err(ImgError::malformed_bounds(
            "RAW pack sample count mismatch",
            None,
            expected_px as u64,
            mosaic.samples.len() as u64,
        ));
    }

    let bits = pack.bit_depth()?.bits();
    let mask = u16::MAX >> (16 - bits);
    let min_row = pack.min_row_bytes(mosaic.spec.width)?;
    let w = mosaic.spec.width as usize;
    let h = mosaic.spec.height as usize;
    let mut out = Vec::with_capacity(min_row * h);
    let mut row_scratch = vec![0u16; w];

    for y in 0..h {
        let src_row = &mosaic.samples[y * w..(y + 1) * w];
        for (dst, &s) in row_scratch.iter_mut().zip(src_row) {
            *dst = s & mask;
        }
        match pack {
            RawPackFormat::Packed12Be => pack_row_12_be(&row_scratch, &mut out),
            RawPackFormat::Packed12Le => pack_row_12_le(&row_scratch, &mut out),
            RawPackFormat::Packed14Be => pack_row_14_be(&row_scratch, &mut out),
            RawPackFormat::Packed14Le => pack_row_14_le(&row_scratch, &mut out),
            RawPackFormat::Unpacked16Le { .. } => {
                for &s in &row_scratch {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
            RawPackFormat::Unpacked16Be { .. } => {
                for &s in &row_scratch {
                    out.extend_from_slice(&s.to_be_bytes());
                }
            }
        }
    }
    Ok(out)
}

pub(crate) fn unpack_row_12_be(row: &[u8], width: usize, out: &mut Vec<u16>) -> ImgResult<()> {
    let mut idx = 0usize;
    let mut x = 0usize;
    while x + 1 < width {
        let b0 = u16::from(row[idx]);
        let b1 = u16::from(row[idx + 1]);
        let b2 = u16::from(row[idx + 2]);
        out.push((b0 << 4) | (b1 >> 4));
        out.push(((b1 & 0x0F) << 8) | b2);
        idx += 3;
        x += 2;
    }
    if x < width {
        let b0 = u16::from(
            *row.get(idx)
                .ok_or_else(|| ImgError::malformed("truncated 12-bit BE row", None))?,
        );
        let b1 = u16::from(
            *row.get(idx + 1)
                .ok_or_else(|| ImgError::malformed("truncated 12-bit BE row", None))?,
        );
        out.push((b0 << 4) | (b1 >> 4));
    }
    Ok(())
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

pub(crate) fn unpack_row_12_le(row: &[u8], width: usize, out: &mut Vec<u16>) -> ImgResult<()> {
    let mut idx = 0usize;
    let mut x = 0usize;
    while x + 1 < width {
        let b0 = u16::from(row[idx]);
        let b1 = u16::from(row[idx + 1]);
        let b2 = u16::from(row[idx + 2]);
        out.push(b0 | ((b1 & 0x0F) << 8));
        out.push((b1 >> 4) | (b2 << 4));
        idx += 3;
        x += 2;
    }
    if x < width {
        let b0 = u16::from(
            *row.get(idx)
                .ok_or_else(|| ImgError::malformed("truncated 12-bit LE row", None))?,
        );
        let b1 = u16::from(
            *row.get(idx + 1)
                .ok_or_else(|| ImgError::malformed("truncated 12-bit LE row", None))?,
        );
        out.push(b0 | ((b1 & 0x0F) << 8));
    }
    Ok(())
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

pub(crate) fn unpack_row_14_be(row: &[u8], width: usize, out: &mut Vec<u16>) -> ImgResult<()> {
    let mut acc: u32 = 0;
    let mut bits_in_acc: u8 = 0;
    let mut idx = 0usize;
    for _ in 0..width {
        while bits_in_acc < 14 {
            let byte = *row
                .get(idx)
                .ok_or_else(|| ImgError::malformed("truncated 14-bit BE row", None))?;
            idx += 1;
            acc = (acc << 8) | u32::from(byte);
            bits_in_acc += 8;
        }
        let shift = bits_in_acc - 14;
        let sample = ((acc >> shift) & 0x3FFF) as u16;
        bits_in_acc -= 14;
        acc &= (1u32 << bits_in_acc) - 1;
        out.push(sample);
    }
    Ok(())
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

pub(crate) fn unpack_row_14_le(row: &[u8], width: usize, out: &mut Vec<u16>) -> ImgResult<()> {
    let mut acc: u32 = 0;
    let mut bits_in_acc: u8 = 0;
    let mut idx = 0usize;
    for _ in 0..width {
        while bits_in_acc < 14 {
            let byte = *row
                .get(idx)
                .ok_or_else(|| ImgError::malformed("truncated 14-bit LE row", None))?;
            idx += 1;
            acc |= u32::from(byte) << bits_in_acc;
            bits_in_acc += 8;
        }
        let sample = (acc & 0x3FFF) as u16;
        acc >>= 14;
        bits_in_acc -= 14;
        out.push(sample);
    }
    Ok(())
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
