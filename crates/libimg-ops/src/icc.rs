//! Budget-checked, zero-`unsafe` ICC v2/v4 and CICP color management backed by `moxcms`.
//!
//! Only RGB and Gray ICC data color spaces are supported for image conversion; CMYK, Lab,
//! XYZ, and N-color profiles fail closed with [`ImgError::UnsupportedFeature`], while
//! truncated, corrupt, or malformed profiles fail closed with [`ImgError::MalformedContainer`].

use std::sync::Arc;

use libimg_core::{
    AlphaMode, ChannelLayout, Cicp, ColorInfo, ImageSpec, ImgError, ImgResult, Primaries,
    ResourceBudget, TransferFn,
};
use moxcms::{
    BarycentricWeightScale, CicpColorPrimaries, CicpProfile, CmsError, DataColorSpace, Layout,
    MatrixCoefficients, ParsingOptions, ToneReprCurve, TransferCharacteristics,
    TransformF32Executor, TransformOptions,
};

/// Minimum ICC profile header size in bytes (ICC.1 §7.2).
const ICC_HEADER_LEN: usize = 128;
/// Maximum CLUT sample count permitted when parsing an untrusted ICC profile (4 MiB as `f32`).
const MAX_ICC_CLUT_SAMPLES: u64 = 1_000_000;
/// Maximum TRC LUT entry count permitted when parsing an untrusted ICC profile.
const MAX_ICC_TRC_ENTRIES: u64 = 40_000;
/// Pixels processed per bounded stack chunk during `f32` ICC transformation.
const ICC_CHUNK_PIXELS: usize = 512;
/// Conservative upper bound on `moxcms` `f32` symmetric matrix-shaper LUT allocation
/// (2 × 65,536 `f32` tables + temporary curve build buffer).
const ICC_SYMMETRIC_MATRIX_SHAPER_BYTES: u64 = 768 * 1024;
/// Conservative upper bound on `moxcms` `f32` general matrix-shaper / 3D LUT allocation
/// (6 × 65,536 `f32` tables + temporary curve/barycentric buffers).
const ICC_GENERAL_TRANSFORM_BYTES: u64 = 2 * 1024 * 1024;
/// Stack-chunk scratch allowance accounted alongside `moxcms` transform tables.
const ICC_CHUNK_SCRATCH_BYTES: u64 = (ICC_CHUNK_PIXELS * 3 * 4 * 2) as u64;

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

/// Validated ICC v2/v4 or CICP color profile for deterministic RGB/Gray color transforms.
#[derive(Clone)]
pub struct ColorProfile {
    origin: ProfileOrigin,
    space: ProfileColorSpace,
    inner: Arc<moxcms::ColorProfile>,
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
            inner: Arc::new(moxcms::ColorProfile::new_srgb()),
        }
    }

    /// Display P3 (D65, sRGB transfer, CICP `12/13/0/full`).
    pub fn display_p3() -> Self {
        Self {
            origin: ProfileOrigin::Builtin(BuiltinProfile::DisplayP3),
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(moxcms::ColorProfile::new_display_p3()),
        }
    }

    /// Adobe RGB (1998, D65, gamma ~2.19921875).
    pub fn adobe_rgb() -> Self {
        Self {
            origin: ProfileOrigin::Builtin(BuiltinProfile::AdobeRgb),
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(moxcms::ColorProfile::new_adobe_rgb()),
        }
    }

    /// ProPhoto RGB (ROMM RGB, D50, gamma 1.8).
    pub fn pro_photo_rgb() -> Self {
        Self {
            origin: ProfileOrigin::Builtin(BuiltinProfile::ProPhotoRgb),
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(moxcms::ColorProfile::new_pro_photo_rgb()),
        }
    }

    /// ITU-R BT.2020 / Rec.2020 (SDR, D65).
    pub fn rec2020() -> Self {
        Self {
            origin: ProfileOrigin::Builtin(BuiltinProfile::Rec2020),
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(moxcms::ColorProfile::new_bt2020()),
        }
    }

    /// Parse and validate a raw ICC v2/v4 profile under `budget`.
    ///
    /// Enforces `budget.check_metadata_bytes` and `budget.check_alloc_bytes` before parsing or
    /// cloning the profile bytes, caps CLUT/TRC allocations, and rejects non-RGB/Gray color
    /// spaces with [`ImgError::UnsupportedFeature`].
    pub fn from_icc(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<Self> {
        let len_u64 = bytes.len() as u64;
        budget.check_metadata_bytes(len_u64)?;
        budget.check_alloc_bytes(len_u64)?;
        validate_icc_header(bytes)?;

        let cap_bytes = budget.max_metadata_bytes.min(budget.max_live_bytes);
        // `moxcms` checks `slice.len() >= options.max_profile_size`, so add 1 after our
        // inclusive `check_metadata_bytes` check above.
        let max_profile_size = usize::try_from(budget.max_metadata_bytes)
            .unwrap_or(usize::MAX)
            .saturating_add(1);
        let max_allowed_clut_size = usize::try_from((cap_bytes / 4).min(MAX_ICC_CLUT_SAMPLES))
            .unwrap_or(MAX_ICC_CLUT_SAMPLES as usize);
        let max_allowed_trc_size = usize::try_from((cap_bytes / 2).min(MAX_ICC_TRC_ENTRIES))
            .unwrap_or(MAX_ICC_TRC_ENTRIES as usize);

        let parsed = moxcms::ColorProfile::new_from_slice_with_options(
            bytes,
            ParsingOptions {
                max_profile_size,
                max_allowed_clut_size,
                max_allowed_trc_size,
            },
        )
        .map_err(|err| map_cms_error(err, "ICC profile parse"))?;

        let space = classify_color_space(parsed.color_space)?;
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
            (9, 16) => {
                return Ok(Self {
                    origin: ProfileOrigin::Parametric {
                        primaries: Primaries::Rec2020,
                        transfer: TransferFn::Pq,
                        cicp: Some(cicp),
                    },
                    space: ProfileColorSpace::Rgb,
                    inner: Arc::new(moxcms::ColorProfile::new_bt2020_pq()),
                });
            }
            (9, 18) => {
                return Ok(Self {
                    origin: ProfileOrigin::Parametric {
                        primaries: Primaries::Rec2020,
                        transfer: TransferFn::Hlg,
                        cicp: Some(cicp),
                    },
                    space: ProfileColorSpace::Rgb,
                    inner: Arc::new(moxcms::ColorProfile::new_bt2020_hlg()),
                });
            }
            _ => {}
        }

        let cp = CicpColorPrimaries::try_from(cicp.color_primaries).map_err(|_| {
            ImgError::unsupported(
                format!(
                    "unsupported CICP color primaries code {}",
                    cicp.color_primaries
                ),
                None,
            )
        })?;
        let tc =
            TransferCharacteristics::try_from(cicp.transfer_characteristics).map_err(|_| {
                ImgError::unsupported(
                    format!(
                        "unsupported CICP transfer characteristics code {}",
                        cicp.transfer_characteristics
                    ),
                    None,
                )
            })?;
        let mc = MatrixCoefficients::try_from(cicp.matrix_coefficients).map_err(|_| {
            ImgError::unsupported(
                format!(
                    "unsupported CICP matrix coefficients code {}",
                    cicp.matrix_coefficients
                ),
                None,
            )
        })?;
        let profile = moxcms::ColorProfile::new_from_cicp(CicpProfile {
            color_primaries: cp,
            transfer_characteristics: tc,
            matrix_coefficients: mc,
            full_range: cicp.full_range,
        });
        // `moxcms::ColorProfile::new_from_cicp` silently returns an empty `basic_rgb_profile()`
        // (with `red_trc: None`) for reserved/unspecified/unsupported CICP codes.
        if !profile.is_matrix_shaper() {
            return Err(ImgError::unsupported(
                format!(
                    "unsupported CICP colorimetry (primaries={}, transfer={})",
                    cicp.color_primaries, cicp.transfer_characteristics
                ),
                None,
            ));
        }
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

        let mut base = match primaries {
            Primaries::Srgb => moxcms::ColorProfile::new_srgb(),
            Primaries::DisplayP3 => moxcms::ColorProfile::new_display_p3(),
            Primaries::Rec2020 => moxcms::ColorProfile::new_bt2020(),
            Primaries::AdobeRgb => moxcms::ColorProfile::new_adobe_rgb(),
            Primaries::ProPhotoRgb => moxcms::ColorProfile::new_pro_photo_rgb(),
            other => {
                return Err(ImgError::unsupported(
                    format!("cannot derive color profile from primaries {other:?}"),
                    None,
                ));
            }
        };
        // Clear any built-in CICP tag so `allow_use_cicp_transfer` honors the explicit TRC below.
        base.cicp = None;

        let curve = match transfer {
            TransferFn::Linear => ToneReprCurve::Lut(Vec::new()),
            TransferFn::Srgb => ToneReprCurve::Parametric(vec![
                2.4,
                1.0 / 1.055,
                0.055 / 1.055,
                1.0 / 12.92,
                0.04045,
            ]),
            TransferFn::Gamma22 => ToneReprCurve::Parametric(vec![2.2]),
            TransferFn::Gamma24 => ToneReprCurve::Parametric(vec![2.4]),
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
        base.red_trc = Some(curve.clone());
        base.green_trc = Some(curve.clone());
        base.blue_trc = Some(curve);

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

        Ok(Self {
            origin: ProfileOrigin::Parametric {
                primaries,
                transfer,
                cicp,
            },
            space: ProfileColorSpace::Rgb,
            inner: Arc::new(base),
        })
    }

    /// Return the profile's data color space (RGB or Gray).
    #[inline]
    pub const fn color_space(&self) -> ProfileColorSpace {
        self.space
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
        let encoded = self
            .inner
            .encode()
            .map_err(|err| map_cms_error(err, "ICC profile encode"))?;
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
            && self.effective_cicp_transfer() == other.effective_cicp_transfer()
            && self.inner.pcs == other.inner.pcs
            && self.inner.red_colorant == other.inner.red_colorant
            && self.inner.green_colorant == other.inner.green_colorant
            && self.inner.blue_colorant == other.inner.blue_colorant
            && self.inner.red_trc == other.inner.red_trc
            && self.inner.green_trc == other.inner.green_trc
            && self.inner.blue_trc == other.inner.blue_trc
            && self.inner.gray_trc == other.inner.gray_trc
            && self.inner.white_point == other.inner.white_point
            && self.inner.media_white_point == other.inner.media_white_point
    }

    fn has_lut(&self) -> bool {
        self.inner.lut_a_to_b_perceptual.is_some()
            || self.inner.lut_a_to_b_colorimetric.is_some()
            || self.inner.lut_a_to_b_saturation.is_some()
            || self.inner.lut_b_to_a_perceptual.is_some()
            || self.inner.lut_b_to_a_colorimetric.is_some()
            || self.inner.lut_b_to_a_saturation.is_some()
    }

    /// Returns `true` only when `moxcms` will take the matrix-shaper path rather than routing a
    /// hybrid profile through `A2B`/`B2A` LUTs.
    fn is_pure_matrix_shaper(&self) -> bool {
        self.inner.is_matrix_shaper() && !self.has_lut()
    }

    /// Effective CICP transfer characteristic overriding TRC tags under `moxcms`'s default
    /// `allow_use_cicp_transfer = true` (mirrors `pub(crate)` `has_transfer_curve`).
    fn effective_cicp_transfer(&self) -> Option<TransferCharacteristics> {
        self.inner
            .cicp
            .map(|c| c.transfer_characteristics)
            .filter(|&tc| {
                tc != TransferCharacteristics::Reserved
                    && tc != TransferCharacteristics::Unspecified
            })
    }

    fn is_symmetric_matrix_shaper(&self) -> bool {
        self.space == ProfileColorSpace::Rgb
            && self.is_pure_matrix_shaper()
            && self.inner.red_trc == self.inner.green_trc
            && self.inner.green_trc == self.inner.blue_trc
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

/// Estimate the conservative `moxcms` transform LUT + chunk scratch memory in bytes.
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

enum TransformKind {
    Identity,
    RgbToRgb(Arc<TransformF32Executor>),
    GrayToRgb(Arc<TransformF32Executor>),
    GrayToGray(Arc<TransformF32Executor>),
}

/// Compiled, reusable, thread-safe `f32` ICC color transform.
pub struct ColorTransform {
    src_space: ProfileColorSpace,
    dst: ColorProfile,
    kind: TransformKind,
    scratch_bytes: u64,
}

impl std::fmt::Debug for ColorTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColorTransform")
            .field("src_space", &self.src_space)
            .field("dst", &self.dst)
            .field("is_identity", &self.is_identity())
            .field("scratch_bytes", &self.scratch_bytes)
            .finish()
    }
}

impl ColorTransform {
    /// Compute the output [`ImageSpec`] (channel layout + updated [`ColorInfo`]) for transforming
    /// `spec` from `src` to `dst`, without allocating any `moxcms` LUT tables.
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

    /// Compile a color transform from `src` to `dst`, validating `scratch_bytes` against `budget`
    /// before allocating any `moxcms` LUT tables.
    pub fn new(src: &ColorProfile, dst: &ColorProfile, budget: &ResourceBudget) -> ImgResult<Self> {
        let scratch_bytes = estimate_color_transform_scratch_bytes(src, dst)?;
        if src.is_equivalent_to(dst) {
            return Ok(Self {
                src_space: src.space,
                dst: dst.clone(),
                kind: TransformKind::Identity,
                scratch_bytes: 0,
            });
        }
        if matches!(
            (src.space, dst.space),
            (ProfileColorSpace::Rgb, ProfileColorSpace::Gray)
        ) {
            return Err(ImgError::unsupported(
                "RGB-to-Gray ICC color transform is not supported",
                None,
            ));
        }
        budget.check_alloc_bytes(scratch_bytes)?;

        let options = TransformOptions {
            barycentric_weight_scale: BarycentricWeightScale::Low,
            ..TransformOptions::default()
        };
        let kind = match (src.space, dst.space) {
            (ProfileColorSpace::Rgb, ProfileColorSpace::Rgb) => {
                let exec = src
                    .inner
                    .create_transform_f32(Layout::Rgb, &dst.inner, Layout::Rgb, options)
                    .map_err(|err| map_cms_error(err, "ICC RGB->RGB transform"))?;
                TransformKind::RgbToRgb(exec)
            }
            (ProfileColorSpace::Gray, ProfileColorSpace::Rgb) => {
                let exec = src
                    .inner
                    .create_transform_f32(Layout::Gray, &dst.inner, Layout::Rgb, options)
                    .map_err(|err| map_cms_error(err, "ICC Gray->RGB transform"))?;
                TransformKind::GrayToRgb(exec)
            }
            (ProfileColorSpace::Gray, ProfileColorSpace::Gray) => {
                let exec = src
                    .inner
                    .create_transform_f32(Layout::Gray, &dst.inner, Layout::Gray, options)
                    .map_err(|err| map_cms_error(err, "ICC Gray->Gray transform"))?;
                TransformKind::GrayToGray(exec)
            }
            (ProfileColorSpace::Rgb, ProfileColorSpace::Gray) => unreachable!("checked above"),
        };
        Ok(Self {
            src_space: src.space,
            dst: dst.clone(),
            kind,
            scratch_bytes,
        })
    }

    /// Returns `true` when this transform is a zero-allocation identity no-op.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        matches!(self.kind, TransformKind::Identity)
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

    /// Transform interleaved `[R, G, B, A]` `f32` pixels in place using bounded stack chunks.
    ///
    /// Alpha (`px[3]`) is always preserved bit-for-bit:
    /// - [`AlphaMode::Straight`] / [`AlphaMode::Opaque`]: RGB (or `px[0]` for Gray sources) is
    ///   transformed directly.
    /// - [`AlphaMode::Premultiplied`]: color channels are unpremultiplied before the transform
    ///   (yielding `0.0` when `alpha <= 0.0`) and re-premultiplied afterward.
    ///
    /// Non-finite color inputs are sanitized (`NaN -> 0.0`, clamped to `[0.0, 1.0]`) before
    /// entering the `moxcms` LUT.
    pub fn apply_rgba_f32_in_place(
        &self,
        pixels: &mut [[f32; 4]],
        alpha_mode: AlphaMode,
    ) -> ImgResult<()> {
        let premul = alpha_mode == AlphaMode::Premultiplied;
        match &self.kind {
            TransformKind::Identity => Ok(()),
            TransformKind::RgbToRgb(exec) => {
                let mut src_buf = [0.0f32; ICC_CHUNK_PIXELS * 3];
                let mut dst_buf = [0.0f32; ICC_CHUNK_PIXELS * 3];
                for chunk in pixels.chunks_mut(ICC_CHUNK_PIXELS) {
                    let count = chunk.len();
                    for (i, px) in chunk.iter().enumerate() {
                        let (r, g, b) = unpremul_rgb(*px, premul);
                        src_buf[i * 3] = sanitize_unit(r);
                        src_buf[i * 3 + 1] = sanitize_unit(g);
                        src_buf[i * 3 + 2] = sanitize_unit(b);
                    }
                    exec.transform(&src_buf[..count * 3], &mut dst_buf[..count * 3])
                        .map_err(|err| map_cms_error(err, "ICC RGB->RGB apply"))?;
                    for (i, px) in chunk.iter_mut().enumerate() {
                        let r = sanitize_unit(dst_buf[i * 3]);
                        let g = sanitize_unit(dst_buf[i * 3 + 1]);
                        let b = sanitize_unit(dst_buf[i * 3 + 2]);
                        let (r, g, b) = repremul_rgb(r, g, b, px[3], premul);
                        px[0] = r;
                        px[1] = g;
                        px[2] = b;
                    }
                }
                Ok(())
            }
            TransformKind::GrayToRgb(exec) => {
                let mut src_buf = [0.0f32; ICC_CHUNK_PIXELS];
                let mut dst_buf = [0.0f32; ICC_CHUNK_PIXELS * 3];
                for chunk in pixels.chunks_mut(ICC_CHUNK_PIXELS) {
                    let count = chunk.len();
                    for (i, px) in chunk.iter().enumerate() {
                        let (g, _, _) = unpremul_rgb(*px, premul);
                        src_buf[i] = sanitize_unit(g);
                    }
                    exec.transform(&src_buf[..count], &mut dst_buf[..count * 3])
                        .map_err(|err| map_cms_error(err, "ICC Gray->RGB apply"))?;
                    for (i, px) in chunk.iter_mut().enumerate() {
                        let r = sanitize_unit(dst_buf[i * 3]);
                        let g = sanitize_unit(dst_buf[i * 3 + 1]);
                        let b = sanitize_unit(dst_buf[i * 3 + 2]);
                        let (r, g, b) = repremul_rgb(r, g, b, px[3], premul);
                        px[0] = r;
                        px[1] = g;
                        px[2] = b;
                    }
                }
                Ok(())
            }
            TransformKind::GrayToGray(exec) => {
                let mut src_buf = [0.0f32; ICC_CHUNK_PIXELS];
                let mut dst_buf = [0.0f32; ICC_CHUNK_PIXELS];
                for chunk in pixels.chunks_mut(ICC_CHUNK_PIXELS) {
                    let count = chunk.len();
                    for (i, px) in chunk.iter().enumerate() {
                        let (g, _, _) = unpremul_rgb(*px, premul);
                        src_buf[i] = sanitize_unit(g);
                    }
                    exec.transform(&src_buf[..count], &mut dst_buf[..count])
                        .map_err(|err| map_cms_error(err, "ICC Gray->Gray apply"))?;
                    for (i, px) in chunk.iter_mut().enumerate() {
                        let g = sanitize_unit(dst_buf[i]);
                        let (g, _, _) = repremul_rgb(g, g, g, px[3], premul);
                        px[0] = g;
                        px[1] = g;
                        px[2] = g;
                    }
                }
                Ok(())
            }
        }
    }
}

/// Apply a [`ColorOp`] in place to an `[R, G, B, A]` `f32` pixel slice and return the updated
/// [`ImageSpec`], checking `pixels` byte footprint + `moxcms` LUT scratch against `budget`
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
        (
            ChannelLayout::Rgb | ChannelLayout::Rgba | ChannelLayout::Bgr | ChannelLayout::Bgra,
            ProfileColorSpace::Gray,
            _,
        ) => Err(ImgError::unsupported(
            "cannot apply a Gray ICC source profile to an RGB/RGBA image",
            None,
        )),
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

fn validate_icc_header(bytes: &[u8]) -> ImgResult<()> {
    if bytes.len() < ICC_HEADER_LEN {
        return Err(ImgError::malformed(
            format!(
                "ICC profile truncated: {} bytes (minimum {ICC_HEADER_LEN})",
                bytes.len()
            ),
            Some(0),
        ));
    }
    if &bytes[36..40] != b"acsp" {
        return Err(ImgError::malformed(
            "ICC profile missing 'acsp' signature at offset 36",
            Some(36),
        ));
    }
    let declared_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if declared_size < ICC_HEADER_LEN || declared_size > bytes.len() {
        return Err(ImgError::malformed(
            format!(
                "ICC profile declared size {declared_size} does not fit buffer length {}",
                bytes.len()
            ),
            Some(0),
        ));
    }
    Ok(())
}

fn classify_color_space(space: DataColorSpace) -> ImgResult<ProfileColorSpace> {
    match space {
        DataColorSpace::Rgb => Ok(ProfileColorSpace::Rgb),
        DataColorSpace::Gray => Ok(ProfileColorSpace::Gray),
        other => Err(ImgError::unsupported(
            format!("unsupported ICC data color space {other:?} (only RGB and Gray are supported)"),
            None,
        )),
    }
}

fn map_cms_error(err: CmsError, ctx: &str) -> ImgError {
    match err {
        CmsError::UnsupportedColorPrimaries(_)
        | CmsError::UnsupportedTrc(_)
        | CmsError::UnsupportedProfileConnection
        | CmsError::UnsupportedLutRenderingIntent(_)
        | CmsError::UnsupportedChannelConfiguration => {
            ImgError::unsupported(format!("{ctx}: {err}"), None)
        }
        CmsError::OverflowingError => ImgError::overflow("moxcms_icc", None, None),
        other => ImgError::malformed(format!("{ctx}: {other}"), None),
    }
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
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
