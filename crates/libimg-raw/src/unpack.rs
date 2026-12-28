use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, CfaPattern, ChannelLayout, ColorInfo, DecodeCapabilities,
    ImageSpec, ImgError, ImgResult, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier,
    TransferFn,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Primary color filter array channel at a sensor coordinate.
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

    /// Map a TIFF/EP / DNG / RAF RGB CFA byte (`0 = R, 1 = G, 2 = B`) to [`CfaChannel`].
    #[inline]
    pub fn from_rgb_byte(byte: u8) -> ImgResult<Self> {
        match byte {
            0 => Ok(Self::Red),
            1 => Ok(Self::GreenOnRedRow),
            2 => Ok(Self::Blue),
            other => Err(ImgError::malformed(
                format!("invalid CFA RGB channel byte {other} (expected 0=R, 1=G, 2=B)"),
                None,
            )),
        }
    }
}

/// Validated 6×6 RGB color filter array tile for Fujifilm X-Trans mosaics (row-major).
///
/// Serializes as a 36-character uppercase ASCII string of `R`, `G`, and `B` for
/// compact, human-readable `configs/cameras/*.toml` profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct XTransPattern([CfaChannel; 36]);

impl XTransPattern {
    /// Standard Fujifilm X-Trans 6×6 CFA layout (20 G, 8 R, 8 B; every row and column
    /// contains all three primaries):
    ///
    /// ```text
    /// G B G G R G
    /// R G R B G B
    /// G B G G R G
    /// G R G G B G
    /// B G B R G R
    /// G R G G B G
    /// ```
    pub const STANDARD: Self = {
        use CfaChannel::{Blue as B, GreenOnRedRow as G, Red as R};
        Self([
            G, B, G, G, R, G, // row 0
            R, G, R, B, G, B, // row 1
            G, B, G, G, R, G, // row 2
            G, R, G, G, B, G, // row 3
            B, G, B, R, G, R, // row 4
            G, R, G, G, B, G, // row 5
        ])
    };

    /// Construct a validated 6×6 X-Trans pattern from 36 row-major [`CfaChannel`] cells.
    ///
    /// Green variants are normalized to [`CfaChannel::GreenOnRedRow`], and the tile must
    /// contain at least one red, one green, and one blue photosite.
    pub fn new(mut cells: [CfaChannel; 36]) -> ImgResult<Self> {
        for cell in &mut cells {
            if *cell == CfaChannel::GreenOnBlueRow {
                *cell = CfaChannel::GreenOnRedRow;
            }
        }
        let pat = Self(cells);
        pat.validate()?;
        Ok(pat)
    }

    /// Construct a validated 6×6 pattern from 36 row-major RGB bytes (`0 = R, 1 = G, 2 = B`).
    pub fn from_rgb_bytes(bytes: &[u8]) -> ImgResult<Self> {
        if bytes.len() != 36 {
            return Err(ImgError::malformed_bounds(
                "X-Trans 6x6 CFA pattern must contain exactly 36 bytes",
                None,
                36,
                bytes.len() as u64,
            ));
        }
        let mut cells = [CfaChannel::GreenOnRedRow; 36];
        for (dst, &b) in cells.iter_mut().zip(bytes) {
            *dst = CfaChannel::from_rgb_byte(b)?;
        }
        Self::new(cells)
    }

    /// Parse a 36-character ASCII `R`/`G`/`B` row-major pattern string (case-insensitive).
    pub fn from_pattern_str(s: &str) -> ImgResult<Self> {
        let trimmed = s.trim();
        let bytes = trimmed.as_bytes();
        if bytes.len() != 36 {
            return Err(ImgError::malformed_bounds(
                "X-Trans 6x6 pattern string must be exactly 36 ASCII R/G/B characters",
                None,
                36,
                bytes.len() as u64,
            ));
        }
        let mut cells = [CfaChannel::GreenOnRedRow; 36];
        for (idx, &b) in bytes.iter().enumerate() {
            cells[idx] = match b {
                b'R' | b'r' => CfaChannel::Red,
                b'G' | b'g' => CfaChannel::GreenOnRedRow,
                b'B' | b'b' => CfaChannel::Blue,
                _ => {
                    return Err(ImgError::malformed(
                        format!(
                            "invalid X-Trans pattern character at index {idx} (expected R, G, or B)"
                        ),
                        Some(idx as u64),
                    ));
                }
            };
        }
        Self::new(cells)
    }

    /// Export this 6×6 tile as 36 row-major TIFF/EP / DNG RGB bytes (`0 = R, 1 = G, 2 = B`).
    #[must_use]
    pub const fn to_rgb_bytes(&self) -> [u8; 36] {
        let mut out = [0u8; 36];
        let mut i = 0usize;
        while i < 36 {
            out[i] = self.0[i].rgb_index() as u8;
            i += 1;
        }
        out
    }

    /// Format this 6×6 tile as a 36-character uppercase `R`/`G`/`B` string.
    pub fn to_pattern_string(&self) -> String {
        let mut out = String::with_capacity(36);
        for cell in &self.0 {
            out.push(match cell.rgb_index() {
                0 => 'R',
                1 => 'G',
                _ => 'B',
            });
        }
        out
    }

    /// Validate that the 6×6 tile contains at least one sample of each RGB primary.
    pub fn validate(&self) -> ImgResult<()> {
        let mut seen = [false; 3];
        for cell in &self.0 {
            seen[cell.rgb_index()] = true;
        }
        if !(seen[0] && seen[1] && seen[2]) {
            return Err(ImgError::malformed(
                "X-Trans 6x6 CFA pattern must contain at least one R, G, and B cell",
                None,
            ));
        }
        Ok(())
    }

    /// Borrow the underlying 36 row-major cells.
    #[inline]
    pub const fn cells(&self) -> &[CfaChannel; 36] {
        &self.0
    }

    /// Resolve the [`CfaChannel`] at sensor coordinate `(x, y)`.
    #[inline]
    pub const fn channel_at(&self, x: u32, y: u32) -> CfaChannel {
        self.0[((y % 6) * 6 + (x % 6)) as usize]
    }

    /// Resolve the coarse RGB index (`0 = R, 1 = G, 2 = B`) at `(x, y)`.
    #[inline]
    pub const fn rgb_index_at(&self, x: usize, y: usize) -> usize {
        self.0[(y % 6) * 6 + (x % 6)].rgb_index()
    }

    /// Return this 6×6 pattern cyclically shifted by crop origin `(origin_x, origin_y)`.
    #[must_use]
    pub const fn shifted(&self, origin_x: u32, origin_y: u32) -> Self {
        let ox = (origin_x % 6) as usize;
        let oy = (origin_y % 6) as usize;
        let mut out = [CfaChannel::GreenOnRedRow; 36];
        let mut y = 0usize;
        while y < 6 {
            let mut x = 0usize;
            while x < 6 {
                out[y * 6 + x] = self.0[((y + oy) % 6) * 6 + ((x + ox) % 6)];
                x += 1;
            }
            y += 1;
        }
        Self(out)
    }
}

impl Default for XTransPattern {
    fn default() -> Self {
        Self::STANDARD
    }
}

impl Serialize for XTransPattern {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_pattern_string())
    }
}

impl<'de> Deserialize<'de> for XTransPattern {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_pattern_str(&s).map_err(serde::de::Error::custom)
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

/// Validate that `pattern` is a supported 2x2 Bayer or 6x6 X-Trans CFA layout.
#[inline]
pub fn validate_cfa_pattern(pattern: CfaPattern) -> ImgResult<()> {
    match pattern {
        CfaPattern::Rggb
        | CfaPattern::Bggr
        | CfaPattern::Grbg
        | CfaPattern::Gbrg
        | CfaPattern::XTrans6x6 => Ok(()),
        CfaPattern::FourColor => Err(ImgError::unsupported(
            format!("unsupported CFA pattern {pattern:?}"),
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

/// Validated native 16-bit single-channel CFA mosaic raster (2×2 Bayer or 6×6 X-Trans).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawMosaicBuffer {
    pub spec: ImageSpec,
    pub samples: Vec<u16>,
    pub capabilities: DecodeCapabilities,
    xtrans_pattern: Option<XTransPattern>,
}

impl RawMosaicBuffer {
    /// Construct a validated [`RawMosaicBuffer`] from native `u16` CFA samples.
    ///
    /// When `pattern` is [`CfaPattern::XTrans6x6`], [`XTransPattern::STANDARD`] is attached;
    /// use [`Self::new_xtrans`] to supply an explicit 6×6 tile phase.
    pub fn new(
        width: u32,
        height: u32,
        pattern: CfaPattern,
        bit_depth: BitDepth,
        samples: Vec<u16>,
    ) -> ImgResult<Self> {
        validate_cfa_pattern(pattern)?;
        let xtrans_pattern = (pattern == CfaPattern::XTrans6x6).then_some(XTransPattern::STANDARD);
        Self::new_inner(width, height, pattern, xtrans_pattern, bit_depth, samples)
    }

    /// Construct a validated 6×6 X-Trans [`RawMosaicBuffer`] with an explicit [`XTransPattern`].
    pub fn new_xtrans(
        width: u32,
        height: u32,
        xtrans_pattern: XTransPattern,
        bit_depth: BitDepth,
        samples: Vec<u16>,
    ) -> ImgResult<Self> {
        xtrans_pattern.validate()?;
        Self::new_inner(
            width,
            height,
            CfaPattern::XTrans6x6,
            Some(xtrans_pattern),
            bit_depth,
            samples,
        )
    }

    fn new_inner(
        width: u32,
        height: u32,
        pattern: CfaPattern,
        xtrans_pattern: Option<XTransPattern>,
        bit_depth: BitDepth,
        samples: Vec<u16>,
    ) -> ImgResult<Self> {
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
            xtrans_pattern,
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
        validate_cfa_pattern(pattern)?;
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
        let (pairs, _) = data.as_chunks::<2>();
        for pair in pairs {
            samples.push(u16::from_ne_bytes(*pair));
        }
        let xtrans_pattern = (pattern == CfaPattern::XTrans6x6).then_some(XTransPattern::STANDARD);
        Ok(Self {
            spec,
            samples,
            capabilities,
            xtrans_pattern,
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

    /// Return the 6×6 [`XTransPattern`] when this mosaic uses [`CfaPattern::XTrans6x6`].
    #[inline]
    pub fn xtrans_pattern(&self) -> Option<XTransPattern> {
        match self.spec.format.layout {
            ChannelLayout::Cfa {
                pattern: CfaPattern::XTrans6x6,
            } => Some(self.xtrans_pattern.unwrap_or(XTransPattern::STANDARD)),
            _ => None,
        }
    }

    /// Attach an explicit 6×6 [`XTransPattern`] to an X-Trans mosaic buffer.
    pub fn with_xtrans_pattern(mut self, xtrans_pattern: XTransPattern) -> ImgResult<Self> {
        let pattern = self.pattern()?;
        if pattern != CfaPattern::XTrans6x6 {
            return Err(ImgError::unsupported(
                format!("X-Trans pattern requires CfaPattern::XTrans6x6, got {pattern:?}"),
                None,
            ));
        }
        xtrans_pattern.validate()?;
        self.xtrans_pattern = Some(xtrans_pattern);
        Ok(self)
    }

    /// Resolve the [`CfaChannel`] at sensor coordinate `(x, y)`.
    #[inline]
    pub fn channel_at(&self, x: u32, y: u32) -> ImgResult<CfaChannel> {
        let pattern = self.pattern()?;
        if pattern == CfaPattern::XTrans6x6 {
            let xp = self.xtrans_pattern.unwrap_or(XTransPattern::STANDARD);
            Ok(xp.channel_at(x, y))
        } else {
            bayer_channel_at(pattern, x, y)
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
    let mut samples = try_alloc_vec_cap::<u16>(px_count, budget)?;
    unpack_packed_rows(
        src,
        params.width as usize,
        params.height as usize,
        params.pack,
        row_stride,
        &mut samples,
    )?;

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
        xtrans_pattern: None,
    })
}

/// Unpack packed 12-bit/14-bit/16-bit 6×6 X-Trans CFA bytes into a validated
/// [`RawMosaicBuffer`], enforcing `budget` before allocation.
pub fn unpack_raw_xtrans(
    src: &[u8],
    width: u32,
    height: u32,
    xtrans_pattern: XTransPattern,
    pack: RawPackFormat,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    budget.validate()?;
    budget.check_bytes_read(src.len() as u64)?;
    budget.check_dimensions(width, height)?;
    xtrans_pattern.validate()?;

    let bit_depth = pack.bit_depth()?;
    let format = PixelFormat::new(
        ChannelLayout::Cfa {
            pattern: CfaPattern::XTrans6x6,
        },
        SampleType::U16,
        bit_depth,
        false,
    )?;
    let spec = ImageSpec::new(width, height, format)?;
    budget.check_spec(&spec)?;

    let min_row_bytes = pack.min_row_bytes(width)?;
    let required_src_bytes = u64::from(height)
        .checked_mul(min_row_bytes as u64)
        .ok_or_else(|| {
            ImgError::overflow(
                "raw_xtrans_src_bytes",
                Some(u64::from(height)),
                Some(min_row_bytes as u64),
            )
        })?;
    if (src.len() as u64) < required_src_bytes {
        return Err(ImgError::malformed_bounds(
            "truncated packed RAW X-Trans buffer",
            Some(src.len() as u64),
            required_src_bytes,
            src.len() as u64,
        ));
    }

    let px_count = usize::try_from(spec.pixel_count()?)
        .map_err(|_| ImgError::overflow("raw_xtrans_pixels", None, None))?;
    let mut samples = try_alloc_vec_cap::<u16>(px_count, budget)?;
    unpack_packed_rows(
        src,
        width as usize,
        height as usize,
        pack,
        min_row_bytes,
        &mut samples,
    )?;
    let mut mosaic =
        RawMosaicBuffer::new_xtrans(width, height, xtrans_pattern, bit_depth, samples)?;
    mosaic.capabilities.min_working_set_bytes = min_row_bytes as u64;
    Ok(mosaic)
}

#[inline]
pub(crate) fn try_alloc_vec_cap<T>(cap: usize, budget: &ResourceBudget) -> ImgResult<Vec<T>> {
    let mut v = Vec::new();
    if v.try_reserve_exact(cap).is_err() {
        let bytes = (cap as u64).saturating_mul(core::mem::size_of::<T>() as u64);
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            bytes,
        ));
    }
    Ok(v)
}

#[inline]
pub(crate) fn try_alloc_vec_filled<T: Copy>(
    len: usize,
    val: T,
    budget: &ResourceBudget,
) -> ImgResult<Vec<T>> {
    let mut v = try_alloc_vec_cap(len, budget)?;
    v.resize(len, val);
    Ok(v)
}

pub(crate) fn unpack_packed_rows(
    src: &[u8],
    width: usize,
    height: usize,
    pack: RawPackFormat,
    row_stride: usize,
    out: &mut Vec<u16>,
) -> ImgResult<()> {
    let w_u32 = u32::try_from(width)
        .map_err(|_| ImgError::overflow("raw_unpack_width", Some(width as u64), None))?;
    let min_row_bytes = pack.min_row_bytes(w_u32)?;
    if row_stride < min_row_bytes {
        return Err(ImgError::malformed_bounds(
            "RAW row_stride_bytes smaller than minimum packed row",
            None,
            min_row_bytes as u64,
            row_stride as u64,
        ));
    }
    let required = height
        .checked_mul(row_stride)
        .ok_or_else(|| ImgError::overflow("raw_unpack_required", None, None))?;
    if src.len() < required {
        return Err(ImgError::malformed_bounds(
            "truncated packed RAW row buffer",
            Some(src.len() as u64),
            required as u64,
            src.len() as u64,
        ));
    }
    let add = width
        .checked_mul(height)
        .ok_or_else(|| ImgError::overflow("raw_unpack_pixels", None, None))?;
    if out.try_reserve_exact(add).is_err() {
        let bytes = (out.len().saturating_add(add) as u64).saturating_mul(2);
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            (out.capacity() as u64).saturating_mul(2),
            bytes,
        ));
    }
    match pack {
        RawPackFormat::Unpacked16Le { bit_depth: bits } => {
            let mask = u16::MAX >> (16 - bits);
            for y in 0..height {
                let row_start = y * row_stride;
                let row = &src[row_start..row_start + min_row_bytes];
                let (pairs, _) = row.as_chunks::<2>();
                out.extend(pairs.iter().map(|p| u16::from_le_bytes(*p) & mask));
            }
        }
        RawPackFormat::Unpacked16Be { bit_depth: bits } => {
            let mask = u16::MAX >> (16 - bits);
            for y in 0..height {
                let row_start = y * row_stride;
                let row = &src[row_start..row_start + min_row_bytes];
                let (pairs, _) = row.as_chunks::<2>();
                out.extend(pairs.iter().map(|p| u16::from_be_bytes(*p) & mask));
            }
        }
        RawPackFormat::Packed12Be
        | RawPackFormat::Packed12Le
        | RawPackFormat::Packed14Be
        | RawPackFormat::Packed14Le => {
            let base = out.len();
            out.resize(base + add, 0);
            let dst_all = &mut out[base..];
            for y in 0..height {
                let row_start = y * row_stride;
                let row = &src[row_start..row_start + min_row_bytes];
                let dst = &mut dst_all[y * width..(y + 1) * width];
                match pack {
                    RawPackFormat::Packed12Be => unpack_row_12_be_into(row, dst)?,
                    RawPackFormat::Packed12Le => unpack_row_12_le_into(row, dst)?,
                    RawPackFormat::Packed14Be => unpack_row_14_be_into(row, dst)?,
                    RawPackFormat::Packed14Le => unpack_row_14_le_into(row, dst)?,
                    RawPackFormat::Unpacked16Le { .. } | RawPackFormat::Unpacked16Be { .. } => {}
                }
            }
        }
    }
    Ok(())
}

/// Unpack `height` rows of `width` packed/unpacked CFA samples directly into native-endian `u16`
/// bytes (`width * height * 2` bytes), enforcing `budget` before allocation.
pub fn unpack_packed_rows_to_ne_bytes(
    src: &[u8],
    width: u32,
    height: u32,
    pack: RawPackFormat,
    row_stride: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    budget.check_bytes_read(src.len() as u64)?;
    budget.check_dimensions(width, height)?;
    let min_row_bytes = pack.min_row_bytes(width)?;
    if row_stride < min_row_bytes {
        return Err(ImgError::malformed_bounds(
            "RAW row_stride_bytes smaller than minimum packed row",
            None,
            min_row_bytes as u64,
            row_stride as u64,
        ));
    }
    let required = u64::from(height)
        .checked_mul(row_stride as u64)
        .ok_or_else(|| {
            ImgError::overflow(
                "raw_src_bytes",
                Some(u64::from(height)),
                Some(row_stride as u64),
            )
        })?;
    if (src.len() as u64) < required {
        return Err(ImgError::malformed_bounds(
            "truncated packed RAW Bayer buffer",
            Some(src.len() as u64),
            required,
            src.len() as u64,
        ));
    }
    let out_bytes_u64 = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(2))
        .ok_or_else(|| ImgError::overflow("raw_unpack_bytes", None, None))?;
    budget.check_alloc_bytes(out_bytes_u64)?;
    let out_bytes = usize::try_from(out_bytes_u64)
        .map_err(|_| ImgError::overflow("raw_unpack_bytes_usize", Some(out_bytes_u64), None))?;
    let w = width as usize;
    let h = height as usize;

    match pack {
        RawPackFormat::Unpacked16Le { bit_depth: bits } => unpack_u16_rows_to_ne_bytes::<false>(
            src,
            min_row_bytes,
            h,
            row_stride,
            u16::MAX >> (16 - bits),
            out_bytes,
            budget,
        ),
        RawPackFormat::Unpacked16Be { bit_depth: bits } => unpack_u16_rows_to_ne_bytes::<true>(
            src,
            min_row_bytes,
            h,
            row_stride,
            u16::MAX >> (16 - bits),
            out_bytes,
            budget,
        ),
        RawPackFormat::Packed12Be
        | RawPackFormat::Packed12Le
        | RawPackFormat::Packed14Be
        | RawPackFormat::Packed14Le => {
            let mut out = try_alloc_vec_cap::<u8>(out_bytes, budget)?;
            // Stack-resident 256-sample tile (512 B) avoids both a zeroing pass and heap scratch.
            let mut tile_u16 = [0u16; 256];
            let mut tile_u8 = [0u8; 512];
            let bits = usize::from(pack.bit_depth()?.bits());
            let tile_src_bytes = (256 * bits) / 8;
            for y in 0..h {
                let row_start = y * row_stride;
                let row = &src[row_start..row_start + min_row_bytes];
                let mut x = 0usize;
                let mut src_off = 0usize;
                while x < w {
                    let count = (w - x).min(256);
                    let dst_u16 = &mut tile_u16[..count];
                    let slice = &row[src_off..];
                    match pack {
                        RawPackFormat::Packed12Be => unpack_row_12_be_into(slice, dst_u16)?,
                        RawPackFormat::Packed12Le => unpack_row_12_le_into(slice, dst_u16)?,
                        RawPackFormat::Packed14Be => unpack_row_14_be_into(slice, dst_u16)?,
                        RawPackFormat::Packed14Le => unpack_row_14_le_into(slice, dst_u16)?,
                        RawPackFormat::Unpacked16Le { .. } | RawPackFormat::Unpacked16Be { .. } => {
                        }
                    }
                    let dst_bytes = &mut tile_u8[..count * 2];
                    for (pair, &s) in dst_bytes
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(dst_u16.iter())
                    {
                        *pair = s.to_ne_bytes();
                    }
                    out.extend_from_slice(dst_bytes);
                    x += count;
                    src_off += tile_src_bytes;
                }
            }
            Ok(out)
        }
    }
}

fn unpack_u16_rows_to_ne_bytes<const SRC_BE: bool>(
    src: &[u8],
    min_row_bytes: usize,
    h: usize,
    row_stride: usize,
    mask: u16,
    out_bytes: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let mut out = try_alloc_vec_cap::<u8>(out_bytes, budget)?;
    if row_stride == min_row_bytes {
        out.extend_from_slice(&src[..out_bytes]);
    } else {
        for y in 0..h {
            let row_start = y * row_stride;
            out.extend_from_slice(&src[row_start..row_start + min_row_bytes]);
        }
    }
    let needs_swap = SRC_BE != cfg!(target_endian = "big");
    if !needs_swap && mask == u16::MAX {
        return Ok(out);
    }
    let mask64 = u64::from(mask) * 0x0001_0001_0001_0001;
    let (chunks8, rem) = out.as_chunks_mut::<8>();
    if !needs_swap {
        for c in chunks8 {
            let v = u64::from_ne_bytes(*c) & mask64;
            *c = v.to_ne_bytes();
        }
    } else {
        for c in chunks8 {
            let v = u64::from_ne_bytes(*c);
            let swapped = ((v & 0x00FF_00FF_00FF_00FF) << 8) | ((v >> 8) & 0x00FF_00FF_00FF_00FF);
            *c = (swapped & mask64).to_ne_bytes();
        }
    }
    for pair in rem.as_chunks_mut::<2>().0 {
        let v = if SRC_BE {
            u16::from_be_bytes(*pair)
        } else {
            u16::from_le_bytes(*pair)
        };
        *pair = (v & mask).to_ne_bytes();
    }
    Ok(out)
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

#[inline]
fn check_packed_row_len(row: &[u8], width: usize, bits: usize, msg: &'static str) -> ImgResult<()> {
    let needed = width
        .checked_mul(bits)
        .map(|b| b.div_ceil(8))
        .ok_or_else(|| ImgError::overflow("raw_row_bits", Some(width as u64), Some(bits as u64)))?;
    if row.len() < needed {
        return Err(ImgError::malformed(msg, None));
    }
    Ok(())
}

pub(crate) fn unpack_row_10_be_into(row: &[u8], dst: &mut [u16]) -> ImgResult<()> {
    check_packed_row_len(row, dst.len(), 10, "truncated 10-bit BE row")?;
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let bytes8 = dst8.len() * 10;
    let (src10, _) = row[..bytes8].as_chunks::<10>();
    for (b, out) in src10.iter().zip(dst8.iter_mut()) {
        let hi = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let lo = u64::from_be_bytes([b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9]]);
        *out = [
            (hi >> 54) as u16,
            ((hi >> 44) & 0x03FF) as u16,
            ((hi >> 34) & 0x03FF) as u16,
            ((hi >> 24) & 0x03FF) as u16,
            ((lo >> 30) & 0x03FF) as u16,
            ((lo >> 20) & 0x03FF) as u16,
            ((lo >> 10) & 0x03FF) as u16,
            (lo & 0x03FF) as u16,
        ];
    }
    if !dst_rem.is_empty() {
        unpack_row_nbits_be_into(&row[bytes8..], 10, dst_rem, "truncated 10-bit BE row")?;
    }
    Ok(())
}

pub(crate) fn unpack_row_12_be_into(row: &[u8], dst: &mut [u16]) -> ImgResult<()> {
    check_packed_row_len(row, dst.len(), 12, "truncated 12-bit BE row")?;
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let bytes8 = dst8.len() * 12;
    let (src12, _) = row[..bytes8].as_chunks::<12>();
    for (b, out) in src12.iter().zip(dst8.iter_mut()) {
        let hi = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let lo = u64::from_be_bytes([b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11]]);
        *out = [
            (hi >> 52) as u16,
            ((hi >> 40) & 0x0FFF) as u16,
            ((hi >> 28) & 0x0FFF) as u16,
            ((hi >> 16) & 0x0FFF) as u16,
            ((lo >> 36) & 0x0FFF) as u16,
            ((lo >> 24) & 0x0FFF) as u16,
            ((lo >> 12) & 0x0FFF) as u16,
            (lo & 0x0FFF) as u16,
        ];
    }
    let src_rem = &row[bytes8..];
    let (dst2, dst_tail) = dst_rem.as_chunks_mut::<2>();
    let bytes2 = dst2.len() * 3;
    let (src3, _) = src_rem[..bytes2].as_chunks::<3>();
    for (b, out) in src3.iter().zip(dst2.iter_mut()) {
        let b0 = u16::from(b[0]);
        let b1 = u16::from(b[1]);
        let b2 = u16::from(b[2]);
        *out = [(b0 << 4) | (b1 >> 4), ((b1 & 0x0F) << 8) | b2];
    }
    if let Some(last) = dst_tail.first_mut() {
        *last = (u16::from(src_rem[bytes2]) << 4) | (u16::from(src_rem[bytes2 + 1]) >> 4);
    }
    Ok(())
}

#[inline]
pub(crate) fn unpack_row_12_be_into_with_simd(
    row: &[u8],
    dst: &mut [u16],
    simd_enabled: bool,
) -> ImgResult<()> {
    #[cfg(feature = "simd")]
    if simd_enabled {
        check_packed_row_len(row, dst.len(), 12, "truncated 12-bit BE row")?;
        libimg_simd::bayer_unpack_12be_u16(row, dst);
        return Ok(());
    }
    let _ = simd_enabled;
    unpack_row_12_be_into(row, dst)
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

pub(crate) fn unpack_row_12_le_into(row: &[u8], dst: &mut [u16]) -> ImgResult<()> {
    check_packed_row_len(row, dst.len(), 12, "truncated 12-bit LE row")?;
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let bytes8 = dst8.len() * 12;
    let (src12, _) = row[..bytes8].as_chunks::<12>();
    for (b, out) in src12.iter().zip(dst8.iter_mut()) {
        let lo = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let hi = u64::from_le_bytes([b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11]]);
        *out = [
            (lo & 0x0FFF) as u16,
            ((lo >> 12) & 0x0FFF) as u16,
            ((lo >> 24) & 0x0FFF) as u16,
            ((lo >> 36) & 0x0FFF) as u16,
            ((hi >> 16) & 0x0FFF) as u16,
            ((hi >> 28) & 0x0FFF) as u16,
            ((hi >> 40) & 0x0FFF) as u16,
            (hi >> 52) as u16,
        ];
    }
    let src_rem = &row[bytes8..];
    let (dst2, dst_tail) = dst_rem.as_chunks_mut::<2>();
    let bytes2 = dst2.len() * 3;
    let (src3, _) = src_rem[..bytes2].as_chunks::<3>();
    for (b, out) in src3.iter().zip(dst2.iter_mut()) {
        let b0 = u16::from(b[0]);
        let b1 = u16::from(b[1]);
        let b2 = u16::from(b[2]);
        *out = [b0 | ((b1 & 0x0F) << 8), (b1 >> 4) | (b2 << 4)];
    }
    if let Some(last) = dst_tail.first_mut() {
        *last = u16::from(src_rem[bytes2]) | ((u16::from(src_rem[bytes2 + 1]) & 0x0F) << 8);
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

pub(crate) fn unpack_row_nbits_be_into(
    row: &[u8],
    bits: u8,
    dst: &mut [u16],
    msg: &'static str,
) -> ImgResult<()> {
    let mask = (1u32 << bits) - 1;
    let mut acc: u32 = 0;
    let mut bits_in_acc: u8 = 0;
    let mut idx = 0usize;
    for slot in dst {
        while bits_in_acc < bits {
            let byte = *row.get(idx).ok_or_else(|| ImgError::malformed(msg, None))?;
            idx += 1;
            acc = (acc << 8) | u32::from(byte);
            bits_in_acc += 8;
        }
        bits_in_acc -= bits;
        *slot = ((acc >> bits_in_acc) & mask) as u16;
        acc &= (1u32 << bits_in_acc) - 1;
    }
    Ok(())
}

pub(crate) fn unpack_row_14_be_into(row: &[u8], dst: &mut [u16]) -> ImgResult<()> {
    check_packed_row_len(row, dst.len(), 14, "truncated 14-bit BE row")?;
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let bytes8 = dst8.len() * 14;
    let (src14, _) = row[..bytes8].as_chunks::<14>();
    for (b, out) in src14.iter().zip(dst8.iter_mut()) {
        let hi = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let lo = u64::from_be_bytes([b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13]]);
        *out = [
            (hi >> 50) as u16,
            ((hi >> 36) & 0x3FFF) as u16,
            ((hi >> 22) & 0x3FFF) as u16,
            ((hi >> 8) & 0x3FFF) as u16,
            ((lo >> 42) & 0x3FFF) as u16,
            ((lo >> 28) & 0x3FFF) as u16,
            ((lo >> 14) & 0x3FFF) as u16,
            (lo & 0x3FFF) as u16,
        ];
    }
    if !dst_rem.is_empty() {
        unpack_row_nbits_be_into(&row[bytes8..], 14, dst_rem, "truncated 14-bit BE row")?;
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

pub(crate) fn unpack_row_14_le_into(row: &[u8], dst: &mut [u16]) -> ImgResult<()> {
    check_packed_row_len(row, dst.len(), 14, "truncated 14-bit LE row")?;
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let bytes8 = dst8.len() * 14;
    let (src14, _) = row[..bytes8].as_chunks::<14>();
    for (b, out) in src14.iter().zip(dst8.iter_mut()) {
        let lo = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let hi = u64::from_le_bytes([b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13]]);
        *out = [
            (lo & 0x3FFF) as u16,
            ((lo >> 14) & 0x3FFF) as u16,
            ((lo >> 28) & 0x3FFF) as u16,
            ((lo >> 42) & 0x3FFF) as u16,
            ((hi >> 8) & 0x3FFF) as u16,
            ((hi >> 22) & 0x3FFF) as u16,
            ((hi >> 36) & 0x3FFF) as u16,
            (hi >> 50) as u16,
        ];
    }
    let src_rem = &row[bytes8..];
    let mut acc: u32 = 0;
    let mut bits_in_acc: u8 = 0;
    let mut idx = 0usize;
    for slot in dst_rem {
        while bits_in_acc < 14 {
            let byte = *src_rem
                .get(idx)
                .ok_or_else(|| ImgError::malformed("truncated 14-bit LE row", None))?;
            idx += 1;
            acc |= u32::from(byte) << bits_in_acc;
            bits_in_acc += 8;
        }
        *slot = (acc & 0x3FFF) as u16;
        acc >>= 14;
        bits_in_acc -= 14;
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
