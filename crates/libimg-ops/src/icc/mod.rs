//! Clean-room, budget-checked ICC.1 v2/v4 and ITU-T H.273 (CICP) color management engine
//! (`#![forbid(unsafe_code)]`, zero third-party color or math dependencies).
//!
//! Supports RGB, Gray, and CMYK (source-only `CMYK -> RGB` via `A2B*` LUTs) ICC data color
//! spaces with XYZ and Lab PCS; other data color spaces (Lab, XYZ, YCbCr, N-color) fail closed
//! with [`ImgError::UnsupportedFeature`], while truncated, corrupt, or malformed profiles fail
//! closed with [`ImgError::MalformedContainer`].

mod curve;
mod math;
mod parse;
mod transform;

use std::sync::Arc;

use libimg_core::{
    AlphaMode, BudgetKind, ChannelLayout, Cicp, ColorInfo, ImageSpec, ImgError, ImgResult,
    Primaries, ResourceBudget, TransferFn,
};

use self::curve::{ParametricCurve, ToneCurve};
use self::math::{
    CHROM_ADOBE_RGB, CHROM_BT2020, CHROM_DISPLAY_P3, CHROM_PRO_PHOTO_RGB, CHROM_SRGB,
    Chromaticities, CicpPrimaries, CicpTransfer, D50_XYZ, MAT3_IDENTITY, adapt_rgb_to_d50,
    is_valid_cicp_matrix_coefficients, primaries_to_xyz, sanitize_unit,
};
use self::parse::{
    ParsedProfile, PcsSpace, encode_matrix_shaper_profile, fallback_curve_for_cicp,
    parse_icc_profile,
};
use self::transform::{CompiledKind, compile_transform};

/// Minimum ICC profile header size in bytes (ICC.1:2022 §7.2).
pub(super) const ICC_HEADER_LEN: usize = 128;
/// Hard ceiling on ICC tag table entry count (also bounded by `ResourceBudget::max_ifd_entries`).
pub(super) const MAX_ICC_TAGS: u32 = 2_048;
/// Maximum CLUT sample count permitted when parsing an untrusted ICC profile (4 MiB as `f32`).
pub(super) const MAX_ICC_CLUT_SAMPLES: u64 = 1_000_000;
/// Maximum TRC LUT entry count permitted when parsing an untrusted ICC profile.
pub(super) const MAX_ICC_TRC_ENTRIES: u64 = 40_000;
/// Pixels processed per bounded stack chunk allowance.
const ICC_CHUNK_PIXELS: usize = 512;
/// Conservative upper bound on symmetric matrix-shaper transform LUT + temporary scratch bytes.
const ICC_SYMMETRIC_MATRIX_SHAPER_BYTES: u64 = 768 * 1024;
/// Conservative upper bound on general matrix-shaper / multi-dimensional LUT transform scratch.
const ICC_GENERAL_TRANSFORM_BYTES: u64 = 2 * 1024 * 1024;
/// Stack-chunk scratch allowance accounted alongside compiled transform tables.
const ICC_CHUNK_SCRATCH_BYTES: u64 = (ICC_CHUNK_PIXELS * 3 * 4 * 2) as u64;

/// Cumulative live- and total-byte allocator guard backed by [`ResourceBudget`].
pub(super) struct LiveBudget<'a> {
    budget: &'a ResourceBudget,
    live: u64,
    total: u64,
}

impl<'a> LiveBudget<'a> {
    fn new(budget: &'a ResourceBudget) -> Self {
        Self {
            budget,
            live: 0,
            total: 0,
        }
    }

    fn charge(&mut self, bytes: u64) -> ImgResult<()> {
        let next_live = self
            .live
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow("icc_live_bytes", Some(self.live), Some(bytes)))?;
        self.budget.check_alloc_bytes(next_live)?;
        let next_total = self
            .total
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow("icc_total_bytes", Some(self.total), Some(bytes)))?;
        if next_total > self.budget.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                self.budget.max_total_bytes,
                next_total,
            ));
        }
        self.live = next_live;
        self.total = next_total;
        Ok(())
    }

    pub(super) fn release(&mut self, bytes: u64) {
        self.live = self.live.saturating_sub(bytes);
    }

    pub(super) fn alloc_vec<T>(&mut self, len: usize) -> ImgResult<Vec<T>> {
        let elem = size_of::<T>() as u64;
        let bytes = (len as u64)
            .checked_mul(elem)
            .ok_or_else(|| ImgError::overflow("icc_alloc_vec", Some(len as u64), Some(elem)))?;
        self.charge(bytes)?;
        let mut v = Vec::new();
        if v.try_reserve_exact(len).is_err() {
            self.release(bytes);
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.budget.max_live_bytes,
                self.live.saturating_add(bytes),
            ));
        }
        Ok(v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BuiltinProfile {
    Srgb,
    DisplayP3,
    AdobeRgb,
    ProPhotoRgb,
    Rec2020,
}

/// Supported ICC data color space for [`ColorProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProfileColorSpace {
    /// Three-channel RGB profile.
    Rgb,
    /// Single-channel monochrome/gray profile.
    Gray,
    /// Four-channel CMYK profile (supported as a source for `CMYK -> RGB` LUT transforms).
    Cmyk,
}

impl ProfileColorSpace {
    #[inline]
    pub(super) const fn channels(self) -> usize {
        match self {
            Self::Gray => 1,
            Self::Rgb => 3,
            Self::Cmyk => 4,
        }
    }
}

/// ICC.1:2022 §7.2.15 rendering intent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum RenderingIntent {
    /// Perceptual (`0`, prefers `A2B0`/`B2A0`).
    #[default]
    Perceptual = 0,
    /// Media-relative colorimetric (`1`, prefers `A2B1`/`B2A1`).
    RelativeColorimetric = 1,
    /// Saturation (`2`, prefers `A2B2`/`B2A2`).
    Saturation = 2,
    /// ICC-absolute colorimetric (`3`, prefers `A2B1`/`B2A1` with `wtpt` scaling).
    AbsoluteColorimetric = 3,
}

impl RenderingIntent {
    pub(super) const fn from_icc_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Perceptual),
            1 => Some(Self::RelativeColorimetric),
            2 => Some(Self::Saturation),
            3 => Some(Self::AbsoluteColorimetric),
            _ => None,
        }
    }
}

/// Multi-dimensional CLUT interpolation method for [`ColorTransform`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ClutInterpolation {
    /// 6-simplex tetrahedral interpolation in 3D (and linear-in-K over 3D CMY slices in 4D).
    #[default]
    Tetrahedral,
    /// 8-corner trilinear interpolation in 3D (and 16-corner quadrilinear in 4D).
    Trilinear,
}

/// Options controlling [`ColorTransform::new_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ColorTransformOptions {
    /// Rendering intent used for `A2B*`/`B2A*` selection and absolute colorimetric scaling.
    pub rendering_intent: RenderingIntent,
    /// Interpolation method used when evaluating 3D/4D CLUTs.
    pub interpolation: ClutInterpolation,
}

#[derive(Clone)]
enum ProfileOrigin {
    Builtin(BuiltinProfile),
    Icc(Arc<[u8]>),
    Parametric {
        primaries: Primaries,
        transfer: TransferFn,
        cicp: Option<Cicp>,
    },
}

/// Validated ICC v2/v4 or CICP color profile for deterministic RGB/Gray/CMYK color transforms.
#[derive(Clone)]
pub struct ColorProfile {
    origin: ProfileOrigin,
    space: ProfileColorSpace,
    inner: Arc<ParsedProfile>,
}

impl std::fmt::Debug for ColorProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut dbg = f.debug_struct("ColorProfile");
        dbg.field("space", &self.space);
        match &self.origin {
            ProfileOrigin::Builtin(b) => {
                dbg.field("builtin", b);
            }
            ProfileOrigin::Icc(bytes) => {
                dbg.field("icc_bytes", &bytes.len());
            }
            ProfileOrigin::Parametric {
                primaries,
                transfer,
                cicp,
            } => {
                dbg.field("primaries", primaries)
                    .field("transfer", transfer)
                    .field("cicp", cicp);
            }
        }
        dbg.finish()
    }
}

impl PartialEq for ColorProfile {
    fn eq(&self, other: &Self) -> bool {
        if self.space != other.space {
            return false;
        }
        match (&self.origin, &other.origin) {
            (ProfileOrigin::Builtin(a), ProfileOrigin::Builtin(b)) => a == b,
            (ProfileOrigin::Icc(a), ProfileOrigin::Icc(b)) => a.as_ref() == b.as_ref(),
            (
                ProfileOrigin::Parametric {
                    primaries: pa,
                    transfer: ta,
                    cicp: ca,
                },
                ProfileOrigin::Parametric {
                    primaries: pb,
                    transfer: tb,
                    cicp: cb,
                },
            ) => pa == pb && ta == tb && ca == cb,
            _ => false,
        }
    }
}

impl Eq for ColorProfile {}

impl ColorProfile {
    /// Standard sRGB (IEC 61966-2-1, D65, CICP `1/13/0/full`).
    pub fn srgb() -> Self {
        Self {
            origin: ProfileOrigin::Builtin(BuiltinProfile::Srgb),
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(build_builtin_rgb(
                &CHROM_SRGB,
                ToneCurve::Parametric(ParametricCurve::SRGB),
                Some(Cicp::SRGB),
                "sRGB IEC61966-2.1",
            )),
        }
    }

    /// Display P3 (D65, sRGB transfer, CICP `12/13/0/full`).
    pub fn display_p3() -> Self {
        Self {
            origin: ProfileOrigin::Builtin(BuiltinProfile::DisplayP3),
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(build_builtin_rgb(
                &CHROM_DISPLAY_P3,
                ToneCurve::Parametric(ParametricCurve::SRGB),
                Some(Cicp::DISPLAY_P3),
                "Display P3",
            )),
        }
    }

    /// Adobe RGB (1998, D65, gamma `563/256 = 2.19921875`).
    pub fn adobe_rgb() -> Self {
        Self {
            origin: ProfileOrigin::Builtin(BuiltinProfile::AdobeRgb),
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(build_builtin_rgb(
                &CHROM_ADOBE_RGB,
                ToneCurve::GammaU8Fixed8(563),
                None,
                "Adobe RGB (1998)",
            )),
        }
    }

    /// ProPhoto RGB (ROMM RGB, ISO 22028-2, D50, gamma 1.8).
    pub fn pro_photo_rgb() -> Self {
        Self {
            origin: ProfileOrigin::Builtin(BuiltinProfile::ProPhotoRgb),
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(build_builtin_rgb(
                &CHROM_PRO_PHOTO_RGB,
                ToneCurve::Parametric(ParametricCurve::Type0 { g: 1.8 }),
                None,
                "ProPhoto RGB",
            )),
        }
    }

    /// ITU-R BT.2020 / Rec.2020 (SDR, D65, CICP `9/14/0/full`).
    pub fn rec2020() -> Self {
        Self {
            origin: ProfileOrigin::Builtin(BuiltinProfile::Rec2020),
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(build_builtin_rgb(
                &CHROM_BT2020,
                ToneCurve::Parametric(ParametricCurve::BT2020),
                Some(Cicp {
                    color_primaries: 9,
                    transfer_characteristics: 14,
                    matrix_coefficients: 0,
                    full_range: true,
                }),
                "ITU-R BT.2020",
            )),
        }
    }

    /// Parse and validate a raw ICC v2/v4 profile under `budget`.
    ///
    /// Enforces `budget.check_metadata_bytes`, `budget.check_bytes_read`, and
    /// `budget.check_alloc_bytes` before parsing or cloning the profile bytes, caps tag/CLUT/TRC
    /// allocations, and rejects unsupported color spaces with [`ImgError::UnsupportedFeature`].
    pub fn from_icc(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<Self> {
        let len_u64 = bytes.len() as u64;
        budget.check_metadata_bytes(len_u64)?;
        budget.check_bytes_read(len_u64)?;
        budget.check_alloc_bytes(len_u64)?;

        let mut live = LiveBudget::new(budget);
        live.charge(len_u64)?;
        let parsed = parse_icc_profile(bytes, budget, &mut live)?;
        let space = parsed.color_space;
        Ok(Self {
            origin: ProfileOrigin::Icc(Arc::from(bytes)),
            space,
            inner: Arc::new(parsed),
        })
    }

    /// Resolve a [`ColorProfile`] from an image's [`ColorInfo`] under `budget`.
    ///
    /// Resolution order:
    /// 1. Embedded `color.icc_profile` (validated strictly via [`Self::from_icc`]).
    /// 2. Explicit `color.cicp` when primaries and transfer are specified (not `2`).
    /// 3. Explicit `(color.primaries, color.transfer)` when both are known.
    /// 4. Otherwise returns [`ImgError::UnsupportedFeature`].
    pub fn from_color_info(color: &ColorInfo, budget: &ResourceBudget) -> ImgResult<Self> {
        if let Some(ref icc) = color.icc_profile {
            return Self::from_icc(icc, budget);
        }
        if let Some(cicp) = color.cicp
            && cicp.color_primaries != 2
            && cicp.transfer_characteristics != 2
        {
            return Self::from_cicp(cicp);
        }
        Self::from_primaries_transfer(color.primaries, color.transfer)
    }

    /// Construct a [`ColorProfile`] from a CICP tuple (ITU-T H.273).
    pub fn from_cicp(cicp: Cicp) -> ImgResult<Self> {
        if cicp.color_primaries == 2 || cicp.transfer_characteristics == 2 {
            return Err(ImgError::unsupported(
                "CICP profile has unspecified primaries or transfer characteristics",
                None,
            ));
        }
        match (cicp.color_primaries, cicp.transfer_characteristics) {
            (1, 13) => return Ok(Self::srgb()),
            (12, 13) => return Ok(Self::display_p3()),
            (9, 14 | 15) => return Ok(Self::rec2020()),
            _ => {}
        }

        let cp = CicpPrimaries::from_code(cicp.color_primaries).ok_or_else(|| {
            ImgError::unsupported(
                format!(
                    "unsupported CICP color primaries code {}",
                    cicp.color_primaries
                ),
                None,
            )
        })?;
        let tc = CicpTransfer::from_code(cicp.transfer_characteristics).ok_or_else(|| {
            ImgError::unsupported(
                format!(
                    "unsupported CICP transfer characteristics code {}",
                    cicp.transfer_characteristics
                ),
                None,
            )
        })?;
        if !is_valid_cicp_matrix_coefficients(cicp.matrix_coefficients) {
            return Err(ImgError::unsupported(
                format!(
                    "unsupported CICP matrix coefficients code {}",
                    cicp.matrix_coefficients
                ),
                None,
            ));
        }
        let (native, white) = cp.to_xyz_and_white().ok_or_else(|| {
            ImgError::unsupported(
                format!(
                    "unsupported CICP colorimetry (primaries={}, transfer={})",
                    cicp.color_primaries, cicp.transfer_characteristics
                ),
                None,
            )
        })?;
        let (adapted, chad) = adapt_rgb_to_d50(&native, white).ok_or_else(|| {
            ImgError::malformed("failed to adapt CICP primaries to ICC D50", None)
        })?;
        let curve = fallback_curve_for_cicp(tc)?;
        let desc = match (cicp.color_primaries, cicp.transfer_characteristics) {
            (9, 16) => "ITU-R BT.2100 PQ",
            (9, 18) => "ITU-R BT.2100 HLG",
            _ => "CICP RGB",
        };
        let profile = make_rgb_parsed(adapted, chad, curve, Some(cicp), desc);
        Ok(Self {
            origin: ProfileOrigin::Parametric {
                primaries: cicp.to_primaries(),
                transfer: cicp.to_transfer_fn(),
                cicp: Some(cicp),
            },
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(profile),
        })
    }

    fn from_primaries_transfer(primaries: Primaries, transfer: TransferFn) -> ImgResult<Self> {
        match (primaries, transfer) {
            (Primaries::Srgb, TransferFn::Srgb) => return Ok(Self::srgb()),
            (Primaries::DisplayP3, TransferFn::Srgb) => return Ok(Self::display_p3()),
            (Primaries::Rec2020, TransferFn::Pq) => return Self::from_cicp(Cicp::REC2020_PQ),
            (Primaries::Rec2020, TransferFn::Hlg) => return Self::from_cicp(Cicp::REC2020_HLG),
            _ => {}
        }

        let (chrom, desc) = match primaries {
            Primaries::Srgb => (&CHROM_SRGB, "sRGB Parametric"),
            Primaries::DisplayP3 => (&CHROM_DISPLAY_P3, "Display P3 Parametric"),
            Primaries::Rec2020 => (&CHROM_BT2020, "BT.2020 Parametric"),
            Primaries::AdobeRgb => (&CHROM_ADOBE_RGB, "Adobe RGB Parametric"),
            Primaries::ProPhotoRgb => (&CHROM_PRO_PHOTO_RGB, "ProPhoto RGB Parametric"),
            other => {
                return Err(ImgError::unsupported(
                    format!("cannot derive color profile from primaries {other:?}"),
                    None,
                ));
            }
        };

        let curve = match transfer {
            TransferFn::Linear => ToneCurve::Identity,
            TransferFn::Srgb => ToneCurve::Parametric(ParametricCurve::SRGB),
            TransferFn::Gamma22 => ToneCurve::Parametric(ParametricCurve::Type0 { g: 2.2 }),
            TransferFn::Gamma24 => ToneCurve::Parametric(ParametricCurve::Type0 { g: 2.4 }),
            TransferFn::Pq | TransferFn::Hlg => {
                let cp = match primaries {
                    Primaries::Srgb => 1,
                    Primaries::Rec2020 => 9,
                    Primaries::DisplayP3 => 12,
                    _ => {
                        return Err(ImgError::unsupported(
                            format!(
                                "PQ/HLG transfer is not supported with {primaries:?} primaries"
                            ),
                            None,
                        ));
                    }
                };
                let tc = if transfer == TransferFn::Pq { 16 } else { 18 };
                return Self::from_cicp(Cicp {
                    color_primaries: cp,
                    transfer_characteristics: tc,
                    matrix_coefficients: 0,
                    full_range: true,
                });
            }
            other => {
                return Err(ImgError::unsupported(
                    format!("cannot derive color profile from transfer function {other:?}"),
                    None,
                ));
            }
        };

        let cicp = match (primaries, transfer) {
            (Primaries::Srgb, TransferFn::Linear) => Some(Cicp {
                color_primaries: 1,
                transfer_characteristics: 8,
                matrix_coefficients: 0,
                full_range: true,
            }),
            (Primaries::DisplayP3, TransferFn::Linear) => Some(Cicp {
                color_primaries: 12,
                transfer_characteristics: 8,
                matrix_coefficients: 0,
                full_range: true,
            }),
            (Primaries::Rec2020, TransferFn::Linear) => Some(Cicp {
                color_primaries: 9,
                transfer_characteristics: 8,
                matrix_coefficients: 0,
                full_range: true,
            }),
            _ => None,
        };

        // Leave embedded CICP unset on the inner profile so the explicit TRC is always honored.
        let inner = build_builtin_rgb(chrom, curve, None, desc);
        Ok(Self {
            origin: ProfileOrigin::Parametric {
                primaries,
                transfer,
                cicp,
            },
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(inner),
        })
    }

    /// Return the profile's data color space (RGB, Gray, or CMYK).
    #[inline]
    pub const fn color_space(&self) -> ProfileColorSpace {
        self.space
    }

    /// Return the rendering intent declared in the ICC profile header.
    #[inline]
    pub fn rendering_intent(&self) -> RenderingIntent {
        self.inner.rendering_intent
    }

    /// Return the original raw ICC bytes when constructed via [`Self::from_icc`].
    #[inline]
    pub fn raw_icc_bytes(&self) -> Option<&[u8]> {
        match &self.origin {
            ProfileOrigin::Icc(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// Serialize this profile to ICC bytes (returning the verbatim input bytes when parsed via
    /// [`Self::from_icc`]).
    pub fn to_icc_bytes(&self) -> ImgResult<Arc<[u8]>> {
        if let ProfileOrigin::Icc(ref bytes) = self.origin {
            return Ok(Arc::clone(bytes));
        }
        let encoded = encode_matrix_shaper_profile(&self.inner)?;
        Ok(Arc::from(encoded))
    }

    /// Build the output [`ColorInfo`] representing pixels converted into this profile while
    /// preserving `alpha`.
    ///
    /// Canonical [`Self::srgb`] sets `Primaries::Srgb`, `TransferFn::Srgb`,
    /// `cicp: Some(Cicp::SRGB)`, and `icc_profile: None`. Other profiles attach their ICC bytes
    /// (checked against `budget.max_metadata_bytes`) so downstream encoders preserve the target
    /// color space.
    pub fn to_color_info(&self, alpha: AlphaMode, budget: &ResourceBudget) -> ImgResult<ColorInfo> {
        match &self.origin {
            ProfileOrigin::Builtin(BuiltinProfile::Srgb) => Ok(ColorInfo {
                alpha,
                ..ColorInfo::srgb()
            }),
            ProfileOrigin::Builtin(BuiltinProfile::DisplayP3) => {
                let icc = self.to_icc_bytes()?;
                budget.check_metadata_bytes(icc.len() as u64)?;
                Ok(ColorInfo {
                    primaries: Primaries::DisplayP3,
                    transfer: TransferFn::Srgb,
                    alpha,
                    cicp: Some(Cicp::DISPLAY_P3),
                    icc_profile: Some(icc),
                })
            }
            ProfileOrigin::Builtin(BuiltinProfile::AdobeRgb) => {
                let icc = self.to_icc_bytes()?;
                budget.check_metadata_bytes(icc.len() as u64)?;
                Ok(ColorInfo {
                    primaries: Primaries::AdobeRgb,
                    transfer: TransferFn::Gamma22,
                    alpha,
                    cicp: None,
                    icc_profile: Some(icc),
                })
            }
            ProfileOrigin::Builtin(BuiltinProfile::ProPhotoRgb) => {
                let icc = self.to_icc_bytes()?;
                budget.check_metadata_bytes(icc.len() as u64)?;
                Ok(ColorInfo {
                    primaries: Primaries::ProPhotoRgb,
                    transfer: TransferFn::Unspecified,
                    alpha,
                    cicp: None,
                    icc_profile: Some(icc),
                })
            }
            ProfileOrigin::Builtin(BuiltinProfile::Rec2020) => {
                let icc = self.to_icc_bytes()?;
                budget.check_metadata_bytes(icc.len() as u64)?;
                let cicp = Cicp {
                    color_primaries: 9,
                    transfer_characteristics: 14,
                    matrix_coefficients: 0,
                    full_range: true,
                };
                Ok(ColorInfo {
                    primaries: Primaries::Rec2020,
                    transfer: cicp.to_transfer_fn(),
                    alpha,
                    cicp: Some(cicp),
                    icc_profile: Some(icc),
                })
            }
            ProfileOrigin::Icc(bytes) => {
                budget.check_metadata_bytes(bytes.len() as u64)?;
                Ok(ColorInfo {
                    primaries: Primaries::Unspecified,
                    transfer: TransferFn::Unspecified,
                    alpha,
                    cicp: None,
                    icc_profile: Some(Arc::clone(bytes)),
                })
            }
            ProfileOrigin::Parametric {
                primaries,
                transfer,
                cicp,
            } => {
                let icc = if cicp.is_some() {
                    None
                } else {
                    let bytes = self.to_icc_bytes()?;
                    budget.check_metadata_bytes(bytes.len() as u64)?;
                    Some(bytes)
                };
                Ok(ColorInfo {
                    primaries: *primaries,
                    transfer: *transfer,
                    alpha,
                    cicp: *cicp,
                    icc_profile: icc,
                })
            }
        }
    }

    /// Returns `true` when `self` and `other` represent the exact same color space (zero-op).
    pub fn is_equivalent_to(&self, other: &Self) -> bool {
        if self == other {
            return true;
        }
        if self.space != other.space {
            return false;
        }
        self.is_pure_matrix_shaper()
            && other.is_pure_matrix_shaper()
            && self.inner.effective_cicp_transfer() == other.inner.effective_cicp_transfer()
            && self.inner.pcs == other.inner.pcs
            && self.inner.red_colorant == other.inner.red_colorant
            && self.inner.green_colorant == other.inner.green_colorant
            && self.inner.blue_colorant == other.inner.blue_colorant
            && self.inner.red_trc == other.inner.red_trc
            && self.inner.green_trc == other.inner.green_trc
            && self.inner.blue_trc == other.inner.blue_trc
            && self.inner.gray_trc == other.inner.gray_trc
            && self.inner.illuminant == other.inner.illuminant
            && self.inner.media_white_point == other.inner.media_white_point
            && self.inner.chad == other.inner.chad
            && self.inner.major_version == other.inner.major_version
    }

    /// Returns `true` only when the profile takes the matrix-shaper path rather than routing
    /// a hybrid profile through `A2B`/`B2A` LUTs.
    fn is_pure_matrix_shaper(&self) -> bool {
        self.inner.is_matrix_shaper() && !self.inner.has_lut()
    }

    fn is_symmetric_matrix_shaper(&self) -> bool {
        self.space == ProfileColorSpace::Rgb
            && self.is_pure_matrix_shaper()
            && self.inner.red_trc == self.inner.green_trc
            && self.inner.green_trc == self.inner.blue_trc
    }
}

fn build_builtin_rgb(
    chrom: &Chromaticities,
    curve: ToneCurve,
    cicp: Option<Cicp>,
    description: &'static str,
) -> ParsedProfile {
    let (adapted, chad) = primaries_to_xyz(chrom)
        .and_then(|(native, white)| adapt_rgb_to_d50(&native, white))
        .unwrap_or((MAT3_IDENTITY, None));
    make_rgb_parsed(adapted, chad, curve, cicp, description)
}

fn make_rgb_parsed(
    adapted: [[f64; 3]; 3],
    chad: Option<[[f64; 3]; 3]>,
    curve: ToneCurve,
    cicp: Option<Cicp>,
    description: &'static str,
) -> ParsedProfile {
    let trc = Arc::new(curve);
    ParsedProfile {
        major_version: 4,
        color_space: ProfileColorSpace::Rgb,
        pcs: PcsSpace::Xyz,
        rendering_intent: RenderingIntent::Perceptual,
        illuminant: D50_XYZ,
        media_white_point: Some(D50_XYZ),
        chad,
        red_colorant: Some([adapted[0][0], adapted[1][0], adapted[2][0]]),
        green_colorant: Some([adapted[0][1], adapted[1][1], adapted[2][1]]),
        blue_colorant: Some([adapted[0][2], adapted[1][2], adapted[2][2]]),
        red_trc: Some(Arc::clone(&trc)),
        green_trc: Some(Arc::clone(&trc)),
        blue_trc: Some(trc),
        gray_trc: None,
        cicp,
        a_to_b: [None, None, None],
        b_to_a: [None, None, None],
        description,
    }
}

/// Typed ICC color-management operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColorOp {
    /// Convert pixels from the source image's ICC/CICP profile to canonical sRGB.
    ConvertToSrgb,
    /// Convert pixels from the source image's ICC/CICP profile to the supplied raw ICC profile.
    ConvertIcc(Arc<[u8]>),
    /// Convert pixels from the source image's ICC/CICP profile to a pre-validated [`ColorProfile`].
    ConvertProfile(ColorProfile),
}

impl ColorOp {
    /// Resolve and validate the destination [`ColorProfile`] against `budget`.
    pub fn resolve_destination(&self, budget: &ResourceBudget) -> ImgResult<ColorProfile> {
        match self {
            Self::ConvertToSrgb => Ok(ColorProfile::srgb()),
            Self::ConvertIcc(bytes) => ColorProfile::from_icc(bytes, budget),
            Self::ConvertProfile(profile) => {
                if let Some(raw) = profile.raw_icc_bytes() {
                    budget.check_metadata_bytes(raw.len() as u64)?;
                }
                Ok(profile.clone())
            }
        }
    }
}

/// Estimate the conservative transform LUT + chunk scratch memory in bytes.
///
/// Returns `0` for identity transforms (when `src.is_equivalent_to(dst)`).
pub fn estimate_color_transform_scratch_bytes(
    src: &ColorProfile,
    dst: &ColorProfile,
) -> ImgResult<u64> {
    if src.is_equivalent_to(dst) {
        return Ok(0);
    }
    let base = if src.is_symmetric_matrix_shaper() && dst.is_symmetric_matrix_shaper() {
        ICC_SYMMETRIC_MATRIX_SHAPER_BYTES
    } else {
        ICC_GENERAL_TRANSFORM_BYTES
    };
    let src_extra = if src.is_pure_matrix_shaper() {
        0
    } else {
        src.raw_icc_bytes().map_or(0, |b| b.len() as u64)
    };
    let dst_extra = if dst.is_pure_matrix_shaper() {
        0
    } else {
        dst.raw_icc_bytes().map_or(0, |b| b.len() as u64)
    };
    base.checked_add(ICC_CHUNK_SCRATCH_BYTES)
        .and_then(|v| v.checked_add(src_extra))
        .and_then(|v| v.checked_add(dst_extra))
        .ok_or_else(|| ImgError::overflow("icc_transform_scratch_bytes", None, None))
}

/// Compiled, reusable, thread-safe ICC color transform (`U8`, `U16`, and `F32`).
pub struct ColorTransform {
    src_space: ProfileColorSpace,
    dst: ColorProfile,
    options: ColorTransformOptions,
    kind: CompiledKind,
    scratch_bytes: u64,
}

impl std::fmt::Debug for ColorTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColorTransform")
            .field("src_space", &self.src_space)
            .field("dst", &self.dst)
            .field("options", &self.options)
            .field("is_identity", &self.is_identity())
            .field("scratch_bytes", &self.scratch_bytes)
            .finish()
    }
}

impl ColorTransform {
    /// Compute the output [`ImageSpec`] (channel layout + updated [`ColorInfo`]) for transforming
    /// `spec` from `src` to `dst`, without allocating any transform LUT tables.
    pub fn plan_output_spec(
        spec: &ImageSpec,
        src: &ColorProfile,
        dst: &ColorProfile,
        budget: &ResourceBudget,
    ) -> ImgResult<ImageSpec> {
        let is_identity = src.is_equivalent_to(dst);
        let out_layout = output_layout_for(spec.format.layout, src.space, dst.space, is_identity)?;
        let mut out = spec.clone();
        out.format.layout = out_layout;
        out.color = dst.to_color_info(spec.color.alpha, budget)?;
        Ok(out)
    }

    /// Compile a color transform from `src` to `dst` with default [`ColorTransformOptions`],
    /// validating `scratch_bytes` against `budget` before allocating any LUT tables.
    pub fn new(src: &ColorProfile, dst: &ColorProfile, budget: &ResourceBudget) -> ImgResult<Self> {
        Self::new_with_options(src, dst, ColorTransformOptions::default(), budget)
    }

    /// Compile a color transform from `src` to `dst` with explicit `options`, validating
    /// `scratch_bytes` against `budget` before allocating any LUT tables.
    pub fn new_with_options(
        src: &ColorProfile,
        dst: &ColorProfile,
        options: ColorTransformOptions,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let scratch_bytes = estimate_color_transform_scratch_bytes(src, dst)?;
        if src.is_equivalent_to(dst) {
            return Ok(Self {
                src_space: src.space,
                dst: dst.clone(),
                options,
                kind: CompiledKind::Identity,
                scratch_bytes: 0,
            });
        }
        match (src.space, dst.space) {
            (ProfileColorSpace::Rgb, ProfileColorSpace::Rgb)
            | (ProfileColorSpace::Gray, ProfileColorSpace::Rgb)
            | (ProfileColorSpace::Gray, ProfileColorSpace::Gray)
            | (ProfileColorSpace::Cmyk, ProfileColorSpace::Rgb) => {}
            (ProfileColorSpace::Rgb, ProfileColorSpace::Gray) => {
                return Err(ImgError::unsupported(
                    "RGB-to-Gray ICC color transform is not supported",
                    None,
                ));
            }
            (s, d) => {
                return Err(ImgError::unsupported(
                    format!("{s:?}-to-{d:?} ICC color transform is not supported"),
                    None,
                ));
            }
        }
        budget.check_alloc_bytes(scratch_bytes)?;

        let mut live = LiveBudget::new(budget);
        let kind = compile_transform(&src.inner, &dst.inner, options, &mut live)?;
        Ok(Self {
            src_space: src.space,
            dst: dst.clone(),
            options,
            kind,
            scratch_bytes,
        })
    }

    /// Returns `true` when this transform is a zero-allocation identity no-op.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        matches!(self.kind, CompiledKind::Identity)
    }

    /// Return the estimated transform LUT + chunk scratch byte footprint.
    #[inline]
    pub const fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }

    /// Return the destination [`ColorProfile`].
    #[inline]
    pub fn destination(&self) -> &ColorProfile {
        &self.dst
    }

    /// Return the [`ColorTransformOptions`] used to compile this transform.
    #[inline]
    pub const fn options(&self) -> ColorTransformOptions {
        self.options
    }

    /// Transform interleaved `[R, G, B, A]` `f32` pixels in place.
    ///
    /// Alpha (`px[3]`) is always preserved bit-for-bit:
    /// - [`AlphaMode::Straight`] / [`AlphaMode::Opaque`]: RGB (or `px[0]` for Gray sources) is
    ///   transformed directly.
    /// - [`AlphaMode::Premultiplied`]: color channels are unpremultiplied before the transform
    ///   (yielding `0.0` when `alpha <= 0.0`, dividing directly to avoid subnormal `1.0 / a`
    ///   overflow) and re-premultiplied afterward.
    ///
    /// Non-finite color inputs are sanitized (`NaN -> 0.0`, clamped to `[0.0, 1.0]`).
    /// For `CMYK -> RGB` transforms, use [`Self::apply_f32`], [`Self::apply_u16`], or
    /// [`Self::apply_u8`] with [`ChannelLayout::Cmyk`].
    pub fn apply_rgba_f32_in_place(
        &self,
        pixels: &mut [[f32; 4]],
        alpha_mode: AlphaMode,
    ) -> ImgResult<()> {
        let premul = alpha_mode == AlphaMode::Premultiplied;
        match &self.kind {
            CompiledKind::Identity => {
                if self.src_space == ProfileColorSpace::Cmyk {
                    return Err(ImgError::unsupported(
                        "use apply_f32/apply_u16/apply_u8 with ChannelLayout::Cmyk for CMYK profiles",
                        None,
                    ));
                }
                Ok(())
            }
            CompiledKind::MatrixShaperRgb(ms) => {
                if !premul {
                    ms.apply_rgba_f32_in_place(pixels);
                } else {
                    for px in pixels.iter_mut() {
                        let (r, g, b) = unpremul_rgb(*px, true);
                        let [r, g, b] = ms.eval(r, g, b);
                        let (r, g, b) = repremul_rgb(r, g, b, px[3], true);
                        px[0] = r;
                        px[1] = g;
                        px[2] = b;
                    }
                }
                Ok(())
            }
            CompiledKind::GrayShaperToRgb(gs) => {
                for px in pixels.iter_mut() {
                    let (g, _, _) = unpremul_rgb(*px, premul);
                    let [r, g, b] = gs.eval(g);
                    let (r, g, b) = repremul_rgb(r, g, b, px[3], premul);
                    px[0] = r;
                    px[1] = g;
                    px[2] = b;
                }
                Ok(())
            }
            CompiledKind::GrayShaperToGray(gg) => {
                for px in pixels.iter_mut() {
                    let (g, _, _) = unpremul_rgb(*px, premul);
                    let out = gg.eval(g);
                    let (out, _, _) = repremul_rgb(out, out, out, px[3], premul);
                    px[0] = out;
                    px[1] = out;
                    px[2] = out;
                }
                Ok(())
            }
            CompiledKind::PipelineRgbToRgb(pipe) => {
                for px in pixels.iter_mut() {
                    let (r, g, b) = unpremul_rgb(*px, premul);
                    let out =
                        pipe.eval([sanitize_unit(r), sanitize_unit(g), sanitize_unit(b), 0.0]);
                    let (r, g, b) = repremul_rgb(out[0], out[1], out[2], px[3], premul);
                    px[0] = r;
                    px[1] = g;
                    px[2] = b;
                }
                Ok(())
            }
            CompiledKind::PipelineGrayToRgb(pipe) => {
                for px in pixels.iter_mut() {
                    let (g, _, _) = unpremul_rgb(*px, premul);
                    let out = pipe.eval([sanitize_unit(g), 0.0, 0.0, 0.0]);
                    let (r, g, b) = repremul_rgb(out[0], out[1], out[2], px[3], premul);
                    px[0] = r;
                    px[1] = g;
                    px[2] = b;
                }
                Ok(())
            }
            CompiledKind::PipelineGrayToGray(pipe) => {
                for px in pixels.iter_mut() {
                    let (g, _, _) = unpremul_rgb(*px, premul);
                    let out = pipe.eval([sanitize_unit(g), 0.0, 0.0, 0.0])[0];
                    let (out, _, _) = repremul_rgb(out, out, out, px[3], premul);
                    px[0] = out;
                    px[1] = out;
                    px[2] = out;
                }
                Ok(())
            }
            CompiledKind::PipelineCmykToRgb(_) => Err(ImgError::unsupported(
                "use apply_f32/apply_u16/apply_u8 with ChannelLayout::Cmyk for CMYK->RGB transforms",
                None,
            )),
        }
    }

    /// Transform interleaved `f32` samples from `src_layout` to `dst_layout`.
    ///
    /// Supports `Gray`, `GrayAlpha`, `Rgb`, `Rgba`, `Bgr`, `Bgra`, and `Cmyk` (for `CMYK -> RGB`
    /// or `CMYK` identity). Preserves source alpha bit-for-bit when both layouts have alpha, and
    /// writes `1.0` when `dst_layout` adds an alpha channel.
    pub fn apply_f32(
        &self,
        src: &[f32],
        src_layout: ChannelLayout,
        dst: &mut [f32],
        dst_layout: ChannelLayout,
        alpha_mode: AlphaMode,
    ) -> ImgResult<()> {
        let (px_count, sc, dc) =
            self.validate_slice_layouts(src.len(), src_layout, dst.len(), dst_layout)?;
        if self.is_identity() && src_layout == dst_layout {
            dst.copy_from_slice(src);
            return Ok(());
        }
        let premul = alpha_mode == AlphaMode::Premultiplied && src_layout.has_alpha();
        if !premul {
            match (&self.kind, src_layout, dst_layout) {
                (CompiledKind::MatrixShaperRgb(ms), ChannelLayout::Rgb, ChannelLayout::Rgb) => {
                    ms.apply_rgb_f32(src.as_chunks::<3>().0, dst.as_chunks_mut::<3>().0);
                    return Ok(());
                }
                (CompiledKind::MatrixShaperRgb(ms), ChannelLayout::Rgba, ChannelLayout::Rgba) => {
                    ms.apply_rgba_f32(src.as_chunks::<4>().0, dst.as_chunks_mut::<4>().0);
                    return Ok(());
                }
                (CompiledKind::PipelineRgbToRgb(pipe), ChannelLayout::Rgb, ChannelLayout::Rgb) => {
                    pipe.apply_rgb_f32(src.as_chunks::<3>().0, dst.as_chunks_mut::<3>().0);
                    return Ok(());
                }
                (
                    CompiledKind::PipelineCmykToRgb(pipe),
                    ChannelLayout::Cmyk,
                    ChannelLayout::Rgb,
                ) => {
                    pipe.apply_cmyk_f32(src.as_chunks::<4>().0, dst.as_chunks_mut::<3>().0);
                    return Ok(());
                }
                _ => {}
            }
        }

        for i in 0..px_count {
            let sp = &src[i * sc..(i + 1) * sc];
            let dp = &mut dst[i * dc..(i + 1) * dc];
            let (color, alpha) = unpack_f32(sp, src_layout);
            let out = self.eval_pixel_f32(color, alpha, premul, dst_layout.has_alpha());
            pack_f32(dp, dst_layout, out, alpha);
        }
        Ok(())
    }

    /// Transform interleaved `u8` samples from `src_layout` to `dst_layout`.
    ///
    /// Preserves source alpha byte-exact when both layouts carry alpha, and writes `255` when
    /// `dst_layout` adds an alpha channel.
    pub fn apply_u8(
        &self,
        src: &[u8],
        src_layout: ChannelLayout,
        dst: &mut [u8],
        dst_layout: ChannelLayout,
        alpha_mode: AlphaMode,
    ) -> ImgResult<()> {
        let (px_count, sc, dc) =
            self.validate_slice_layouts(src.len(), src_layout, dst.len(), dst_layout)?;
        if self.is_identity() && src_layout == dst_layout {
            dst.copy_from_slice(src);
            return Ok(());
        }
        let premul = alpha_mode == AlphaMode::Premultiplied && src_layout.has_alpha();
        if let CompiledKind::MatrixShaperRgb(ms) = &self.kind
            && !premul
        {
            match (src_layout, dst_layout) {
                (ChannelLayout::Rgb, ChannelLayout::Rgb) => {
                    ms.apply_rgb_u8(src.as_chunks::<3>().0, dst.as_chunks_mut::<3>().0);
                    return Ok(());
                }
                (ChannelLayout::Rgba, ChannelLayout::Rgba) => {
                    ms.apply_rgba_u8(src.as_chunks::<4>().0, dst.as_chunks_mut::<4>().0);
                    return Ok(());
                }
                _ => {
                    for i in 0..px_count {
                        let sp = &src[i * sc..(i + 1) * sc];
                        let dp = &mut dst[i * dc..(i + 1) * dc];
                        let (r, g, b) = match src_layout {
                            ChannelLayout::Gray | ChannelLayout::GrayAlpha => (sp[0], sp[0], sp[0]),
                            ChannelLayout::Bgr | ChannelLayout::Bgra => (sp[2], sp[1], sp[0]),
                            _ => (sp[0], sp[1], sp[2]),
                        };
                        let [or, og, ob] = ms.eval_u8(r, g, b);
                        let alpha = extract_alpha_raw(sp, src_layout, 255u8);
                        match dst_layout {
                            ChannelLayout::Rgb => {
                                dp[0] = or;
                                dp[1] = og;
                                dp[2] = ob;
                            }
                            ChannelLayout::Rgba => {
                                dp[0] = or;
                                dp[1] = og;
                                dp[2] = ob;
                                dp[3] = alpha;
                            }
                            ChannelLayout::Bgr => {
                                dp[0] = ob;
                                dp[1] = og;
                                dp[2] = or;
                            }
                            ChannelLayout::Bgra => {
                                dp[0] = ob;
                                dp[1] = og;
                                dp[2] = or;
                                dp[3] = alpha;
                            }
                            _ => {}
                        }
                    }
                    return Ok(());
                }
            }
        }

        const INV_255: f32 = 1.0 / 255.0;
        for i in 0..px_count {
            let sp = &src[i * sc..(i + 1) * sc];
            let dp = &mut dst[i * dc..(i + 1) * dc];
            let mut sf = [0.0f32; 4];
            for (slot, &v) in sf.iter_mut().zip(sp) {
                *slot = f32::from(v) * INV_255;
            }
            let raw_alpha = extract_alpha_raw(sp, src_layout, 255u8);
            let (color, alpha_f) = unpack_f32(&sf[..sc], src_layout);
            let out = self.eval_pixel_f32(color, alpha_f, premul, dst_layout.has_alpha());
            pack_quantized(dp, dst_layout, out, raw_alpha, f32_to_u8);
        }
        Ok(())
    }

    /// Transform interleaved `u16` samples from `src_layout` to `dst_layout`.
    ///
    /// Preserves source alpha word-exact when both layouts carry alpha, and writes `65535` when
    /// `dst_layout` adds an alpha channel.
    pub fn apply_u16(
        &self,
        src: &[u16],
        src_layout: ChannelLayout,
        dst: &mut [u16],
        dst_layout: ChannelLayout,
        alpha_mode: AlphaMode,
    ) -> ImgResult<()> {
        let (px_count, sc, dc) =
            self.validate_slice_layouts(src.len(), src_layout, dst.len(), dst_layout)?;
        if self.is_identity() && src_layout == dst_layout {
            dst.copy_from_slice(src);
            return Ok(());
        }
        let premul = alpha_mode == AlphaMode::Premultiplied && src_layout.has_alpha();
        const INV_65535: f32 = 1.0 / 65535.0;
        for i in 0..px_count {
            let sp = &src[i * sc..(i + 1) * sc];
            let dp = &mut dst[i * dc..(i + 1) * dc];
            let mut sf = [0.0f32; 4];
            for (slot, &v) in sf.iter_mut().zip(sp) {
                *slot = f32::from(v) * INV_65535;
            }
            let raw_alpha = extract_alpha_raw(sp, src_layout, 65535u16);
            let (color, alpha_f) = unpack_f32(&sf[..sc], src_layout);
            let out = self.eval_pixel_f32(color, alpha_f, premul, dst_layout.has_alpha());
            pack_quantized(dp, dst_layout, out, raw_alpha, f32_to_u16);
        }
        Ok(())
    }

    fn validate_slice_layouts(
        &self,
        src_len: usize,
        src_layout: ChannelLayout,
        dst_len: usize,
        dst_layout: ChannelLayout,
    ) -> ImgResult<(usize, usize, usize)> {
        let expected_dst = output_layout_for(
            src_layout,
            self.src_space,
            self.dst.space,
            self.is_identity(),
        )?;
        let dst_ok = dst_layout == expected_dst
            || (is_rgb_layout(expected_dst) && is_rgb_layout(dst_layout))
            || (is_gray_layout(expected_dst) && is_gray_layout(dst_layout));
        if !dst_ok {
            return Err(ImgError::unsupported(
                format!(
                    "incompatible ICC destination layout {dst_layout:?} for source {src_layout:?} ({:?}->{:?})",
                    self.src_space, self.dst.space
                ),
                None,
            ));
        }
        let sc = usize::from(src_layout.channel_count());
        let dc = usize::from(dst_layout.channel_count());
        if !src_len.is_multiple_of(sc) {
            return Err(ImgError::malformed(
                format!(
                    "ICC source sample length {src_len} is not a multiple of {sc} ({src_layout:?})"
                ),
                None,
            ));
        }
        let px_count = src_len / sc;
        let expected_dst_len = px_count.checked_mul(dc).ok_or_else(|| {
            ImgError::overflow("icc_dst_sample_len", Some(px_count as u64), Some(dc as u64))
        })?;
        if dst_len != expected_dst_len {
            return Err(ImgError::malformed_bounds(
                "ICC destination sample length mismatch",
                None,
                expected_dst_len as u64,
                dst_len as u64,
            ));
        }
        Ok((px_count, sc, dc))
    }

    #[inline]
    fn eval_pixel_f32(
        &self,
        color: [f32; 4],
        alpha: f32,
        premul: bool,
        dst_has_alpha: bool,
    ) -> [f32; 4] {
        let repremul = premul && dst_has_alpha;
        match &self.kind {
            CompiledKind::Identity => {
                if premul && !dst_has_alpha {
                    let (r, g, b) = unpremul_rgb([color[0], color[1], color[2], alpha], true);
                    [sanitize_unit(r), sanitize_unit(g), sanitize_unit(b), 0.0]
                } else {
                    color
                }
            }
            CompiledKind::MatrixShaperRgb(ms) => {
                let (r, g, b) = unpremul_rgb([color[0], color[1], color[2], alpha], premul);
                let [r, g, b] = ms.eval(r, g, b);
                let (r, g, b) = repremul_rgb(r, g, b, alpha, repremul);
                [r, g, b, 0.0]
            }
            CompiledKind::GrayShaperToRgb(gs) => {
                let (g, _, _) = unpremul_rgb([color[0], color[0], color[0], alpha], premul);
                let [r, g, b] = gs.eval(g);
                let (r, g, b) = repremul_rgb(r, g, b, alpha, repremul);
                [r, g, b, 0.0]
            }
            CompiledKind::GrayShaperToGray(gg) => {
                let (g, _, _) = unpremul_rgb([color[0], color[0], color[0], alpha], premul);
                let out = gg.eval(g);
                let (out, _, _) = repremul_rgb(out, out, out, alpha, repremul);
                [out, out, out, 0.0]
            }
            CompiledKind::PipelineRgbToRgb(pipe) => {
                let (r, g, b) = unpremul_rgb([color[0], color[1], color[2], alpha], premul);
                let out = pipe.eval([sanitize_unit(r), sanitize_unit(g), sanitize_unit(b), 0.0]);
                let (r, g, b) = repremul_rgb(out[0], out[1], out[2], alpha, repremul);
                [r, g, b, 0.0]
            }
            CompiledKind::PipelineGrayToRgb(pipe) => {
                let (g, _, _) = unpremul_rgb([color[0], color[0], color[0], alpha], premul);
                let out = pipe.eval([sanitize_unit(g), 0.0, 0.0, 0.0]);
                let (r, g, b) = repremul_rgb(out[0], out[1], out[2], alpha, repremul);
                [r, g, b, 0.0]
            }
            CompiledKind::PipelineGrayToGray(pipe) => {
                let (g, _, _) = unpremul_rgb([color[0], color[0], color[0], alpha], premul);
                let out = pipe.eval([sanitize_unit(g), 0.0, 0.0, 0.0])[0];
                let (out, _, _) = repremul_rgb(out, out, out, alpha, repremul);
                [out, out, out, 0.0]
            }
            CompiledKind::PipelineCmykToRgb(pipe) => {
                let out = pipe.eval([
                    sanitize_unit(color[0]),
                    sanitize_unit(color[1]),
                    sanitize_unit(color[2]),
                    sanitize_unit(color[3]),
                ]);
                [out[0], out[1], out[2], 0.0]
            }
        }
    }
}

/// Apply a [`ColorOp`] in place to an `[R, G, B, A]` `f32` pixel slice and return the updated
/// [`ImageSpec`], checking `pixels` byte footprint + transform LUT scratch against `budget`
/// before compiling the transform.
pub fn apply_color_op_rgba_f32(
    spec: &ImageSpec,
    pixels: &mut [[f32; 4]],
    op: &ColorOp,
    budget: &ResourceBudget,
) -> ImgResult<ImageSpec> {
    let expected_pixels = spec.pixel_count()?;
    if pixels.len() as u64 != expected_pixels {
        return Err(ImgError::malformed_bounds(
            "ICC transform RGBA f32 pixel count mismatch",
            None,
            expected_pixels,
            pixels.len() as u64,
        ));
    }
    let src = ColorProfile::from_color_info(&spec.color, budget)?;
    let dst = op.resolve_destination(budget)?;
    let out_spec = ColorTransform::plan_output_spec(spec, &src, &dst, budget)?;
    if src.space == ProfileColorSpace::Cmyk {
        return Err(ImgError::unsupported(
            "use ColorTransform::apply_f32/apply_u16/apply_u8 with ChannelLayout::Cmyk for CMYK profiles",
            None,
        ));
    }
    budget.check_spec(&out_spec)?;

    let scratch = estimate_color_transform_scratch_bytes(&src, &dst)?;
    let f32_bytes = expected_pixels
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("icc_rgba_f32_bytes", Some(expected_pixels), Some(16)))?;
    let peak = f32_bytes
        .checked_add(scratch)
        .ok_or_else(|| ImgError::overflow("icc_peak_live_bytes", Some(f32_bytes), Some(scratch)))?;
    budget.check_alloc_bytes(peak)?;

    let transform = ColorTransform::new(&src, &dst, budget)?;
    let alpha_mode = if spec.format.layout.has_alpha() {
        spec.color.alpha
    } else {
        AlphaMode::Opaque
    };
    transform.apply_rgba_f32_in_place(pixels, alpha_mode)?;
    Ok(out_spec)
}

fn output_layout_for(
    layout: ChannelLayout,
    src_space: ProfileColorSpace,
    dst_space: ProfileColorSpace,
    is_identity: bool,
) -> ImgResult<ChannelLayout> {
    match (layout, src_space, dst_space) {
        (
            ChannelLayout::Rgb | ChannelLayout::Rgba | ChannelLayout::Bgr | ChannelLayout::Bgra,
            ProfileColorSpace::Rgb,
            ProfileColorSpace::Rgb,
        ) => Ok(layout),
        (
            ChannelLayout::Gray | ChannelLayout::GrayAlpha,
            ProfileColorSpace::Gray,
            ProfileColorSpace::Gray,
        ) => Ok(layout),
        (ChannelLayout::Gray, ProfileColorSpace::Gray, ProfileColorSpace::Rgb) => {
            Ok(ChannelLayout::Rgb)
        }
        (ChannelLayout::GrayAlpha, ProfileColorSpace::Gray, ProfileColorSpace::Rgb) => {
            Ok(ChannelLayout::Rgba)
        }
        (ChannelLayout::Gray, ProfileColorSpace::Rgb, ProfileColorSpace::Rgb) => {
            Ok(if is_identity {
                ChannelLayout::Gray
            } else {
                ChannelLayout::Rgb
            })
        }
        (ChannelLayout::GrayAlpha, ProfileColorSpace::Rgb, ProfileColorSpace::Rgb) => {
            Ok(if is_identity {
                ChannelLayout::GrayAlpha
            } else {
                ChannelLayout::Rgba
            })
        }
        (ChannelLayout::Cmyk, ProfileColorSpace::Cmyk, ProfileColorSpace::Rgb) => {
            Ok(ChannelLayout::Rgb)
        }
        (ChannelLayout::Cmyk, ProfileColorSpace::Cmyk, ProfileColorSpace::Cmyk) if is_identity => {
            Ok(ChannelLayout::Cmyk)
        }
        (
            ChannelLayout::Rgb | ChannelLayout::Rgba | ChannelLayout::Bgr | ChannelLayout::Bgra,
            ProfileColorSpace::Gray,
            _,
        ) => Err(ImgError::unsupported(
            "cannot apply a Gray ICC source profile to an RGB/RGBA image",
            None,
        )),
        (_, ProfileColorSpace::Cmyk, _) if layout != ChannelLayout::Cmyk => {
            Err(ImgError::unsupported(
                format!("cannot apply a CMYK ICC source profile to channel layout {layout:?}"),
                None,
            ))
        }
        (_, ProfileColorSpace::Rgb, ProfileColorSpace::Gray) => Err(ImgError::unsupported(
            "RGB-to-Gray ICC color transform is not supported",
            None,
        )),
        (other, _, _) => Err(ImgError::unsupported(
            format!("ICC color transform is not supported for channel layout {other:?}"),
            None,
        )),
    }
}

#[inline]
const fn is_rgb_layout(layout: ChannelLayout) -> bool {
    matches!(
        layout,
        ChannelLayout::Rgb | ChannelLayout::Rgba | ChannelLayout::Bgr | ChannelLayout::Bgra
    )
}

#[inline]
const fn is_gray_layout(layout: ChannelLayout) -> bool {
    matches!(layout, ChannelLayout::Gray | ChannelLayout::GrayAlpha)
}

#[inline]
fn unpack_f32(sp: &[f32], layout: ChannelLayout) -> ([f32; 4], f32) {
    match layout {
        ChannelLayout::Gray => ([sp[0], sp[0], sp[0], 0.0], 1.0),
        ChannelLayout::GrayAlpha => ([sp[0], sp[0], sp[0], 0.0], sp[1]),
        ChannelLayout::Rgb => ([sp[0], sp[1], sp[2], 0.0], 1.0),
        ChannelLayout::Rgba => ([sp[0], sp[1], sp[2], 0.0], sp[3]),
        ChannelLayout::Bgr => ([sp[2], sp[1], sp[0], 0.0], 1.0),
        ChannelLayout::Bgra => ([sp[2], sp[1], sp[0], 0.0], sp[3]),
        ChannelLayout::Cmyk => ([sp[0], sp[1], sp[2], sp[3]], 1.0),
        _ => ([0.0; 4], 1.0),
    }
}

#[inline]
fn pack_f32(dp: &mut [f32], layout: ChannelLayout, c: [f32; 4], alpha: f32) {
    match layout {
        ChannelLayout::Gray => dp[0] = c[0],
        ChannelLayout::GrayAlpha => {
            dp[0] = c[0];
            dp[1] = alpha;
        }
        ChannelLayout::Rgb => {
            dp[0] = c[0];
            dp[1] = c[1];
            dp[2] = c[2];
        }
        ChannelLayout::Rgba => {
            dp[0] = c[0];
            dp[1] = c[1];
            dp[2] = c[2];
            dp[3] = alpha;
        }
        ChannelLayout::Bgr => {
            dp[0] = c[2];
            dp[1] = c[1];
            dp[2] = c[0];
        }
        ChannelLayout::Bgra => {
            dp[0] = c[2];
            dp[1] = c[1];
            dp[2] = c[0];
            dp[3] = alpha;
        }
        ChannelLayout::Cmyk => {
            dp[0] = c[0];
            dp[1] = c[1];
            dp[2] = c[2];
            dp[3] = c[3];
        }
        _ => {}
    }
}

#[inline]
fn extract_alpha_raw<T: Copy>(sp: &[T], layout: ChannelLayout, opaque: T) -> T {
    match layout {
        ChannelLayout::GrayAlpha => sp[1],
        ChannelLayout::Rgba | ChannelLayout::Bgra => sp[3],
        _ => opaque,
    }
}

#[inline]
fn pack_quantized<T: Copy>(
    dp: &mut [T],
    layout: ChannelLayout,
    c: [f32; 4],
    alpha: T,
    q: impl Fn(f32) -> T,
) {
    match layout {
        ChannelLayout::Gray => dp[0] = q(c[0]),
        ChannelLayout::GrayAlpha => {
            dp[0] = q(c[0]);
            dp[1] = alpha;
        }
        ChannelLayout::Rgb => {
            dp[0] = q(c[0]);
            dp[1] = q(c[1]);
            dp[2] = q(c[2]);
        }
        ChannelLayout::Rgba => {
            dp[0] = q(c[0]);
            dp[1] = q(c[1]);
            dp[2] = q(c[2]);
            dp[3] = alpha;
        }
        ChannelLayout::Bgr => {
            dp[0] = q(c[2]);
            dp[1] = q(c[1]);
            dp[2] = q(c[0]);
        }
        ChannelLayout::Bgra => {
            dp[0] = q(c[2]);
            dp[1] = q(c[1]);
            dp[2] = q(c[0]);
            dp[3] = alpha;
        }
        ChannelLayout::Cmyk => {
            dp[0] = q(c[0]);
            dp[1] = q(c[1]);
            dp[2] = q(c[2]);
            dp[3] = q(c[3]);
        }
        _ => {}
    }
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (sanitize_unit(v) * 255.0).round() as u8
}

#[inline]
fn f32_to_u16(v: f32) -> u16 {
    (sanitize_unit(v) * 65535.0).round() as u16
}

#[inline]
fn unpremul_rgb(px: [f32; 4], premul: bool) -> (f32, f32, f32) {
    if !premul {
        return (px[0], px[1], px[2]);
    }
    let a = sanitize_unit(px[3]);
    if a > 0.0 {
        (px[0] / a, px[1] / a, px[2] / a)
    } else {
        (0.0, 0.0, 0.0)
    }
}

#[inline]
fn repremul_rgb(r: f32, g: f32, b: f32, alpha: f32, premul: bool) -> (f32, f32, f32) {
    if !premul {
        return (r, g, b);
    }
    let a = sanitize_unit(alpha);
    if a == 0.0 {
        (0.0, 0.0, 0.0)
    } else {
        (r * a, g * a, b * a)
    }
}

// Appended at EOF so `wasm32` line numbers in `minimal`/`web_default` remain
// byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
mod softproof;
#[cfg(not(target_arch = "wasm32"))]
pub use softproof::{
    DEFAULT_GAMUT_DELTA_E_THRESHOLD, MAX_OUTPUT_PPI, MAX_VIEWING_DISTANCE_IN, MIN_OUTPUT_PPI,
    MIN_VIEWING_DISTANCE_IN, OutputSharpenOptions, PrintMedia, SharpenAmount, SoftProofOptions,
    SoftProofReport, SoftProofTransform, sharpen_for_output_rgba_f32,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use transform::tetra_weights_3d;
#[cfg(not(target_arch = "wasm32"))]
mod inspect;
#[cfg(not(target_arch = "wasm32"))]
pub use inspect::{IccSummary, inspect_icc_profile};
#[cfg(not(target_arch = "wasm32"))]
pub use softproof::{
    MAX_SOFTPROOF_PROGRAM_BYTES, SOFTPROOF_PROGRAM_VERSION, SOFTPROOF_STAGE_NONE, SoftProofProgram,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod color_math {
    use super::math;

    pub(crate) const D50_XYZ: [f64; 3] = math::D50_XYZ;

    #[inline]
    pub(crate) fn mul_mat3_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
        math::mul_mat3_vec(m, v)
    }

    #[inline]
    pub(crate) fn invert_mat3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
        math::invert_mat3(m)
    }

    #[inline]
    pub(crate) fn mat3_to_f32(m: &[[f64; 3]; 3]) -> [[f32; 3]; 3] {
        math::mat3_to_f32(m)
    }

    #[inline]
    pub(crate) fn mul_mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        math::mul_mat3(a, b)
    }

    #[inline]
    pub(crate) fn is_mat3_finite(m: &[[f64; 3]; 3]) -> bool {
        math::is_mat3_finite(m)
    }
}
