use std::sync::OnceLock;

use libimg_core::{ImageSpec, ImgError, ImgResult, Orientation, ResourceBudget};
use libimg_raw::{CameraProfile, CameraRawMetadata, CameraRegistry, DevelopParams};

use crate::{ContainerKind, DecodedImage, preflight};

fn builtin_camera_registry() -> ImgResult<&'static CameraRegistry> {
    static REGISTRY: OnceLock<CameraRegistry> = OnceLock::new();
    if let Some(reg) = REGISTRY.get() {
        return Ok(reg);
    }
    let reg = CameraRegistry::with_builtin_defaults()?;
    Ok(REGISTRY.get_or_init(|| reg))
}

/// Decode and develop a vendor camera RAW container (`CR2`, `CR3`, `NEF`, `ARW`, `ORF`, `RW2`, `RAF`)
/// into linear sRGB RGBA `f32` pixels under `budget`, resolving missing calibration tags from
/// the built-in clean-room [`CameraRegistry`].
pub fn decode_camera_raw(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let registry = builtin_camera_registry()?;
    decode_camera_raw_with_registry(src, registry, budget)
}

pub(crate) fn decode_camera_raw_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    let registry = builtin_camera_registry()?;
    decode_camera_raw_with_resolver_preflighted(src, budget, report, simd_enabled, |meta| {
        registry.lookup_for_raw(meta)
    })
}

/// Decode and develop a vendor camera RAW container using `registry` to fill missing
/// `ColorMatrix1`, `AsShotNeutral`, and matching-bit-depth black/white level tags.
pub fn decode_camera_raw_with_registry(
    src: &[u8],
    registry: &CameraRegistry,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    decode_camera_raw_with_resolver(src, budget, |meta| registry.lookup_for_raw(meta))
}

/// Decode and develop a vendor camera RAW container using an explicit fallback
/// [`CameraProfile`] when `fallback` is `Some`, or the built-in clean-room [`CameraRegistry`]
/// when `fallback` is `None`.
pub fn decode_camera_raw_with_profile(
    src: &[u8],
    fallback: Option<&CameraProfile>,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    match fallback {
        Some(profile) => decode_camera_raw_with_resolver(src, budget, |_| Some(profile)),
        None => decode_camera_raw(src, budget),
    }
}

fn decode_camera_raw_with_resolver<'a>(
    src: &[u8],
    budget: &ResourceBudget,
    resolve: impl FnOnce(&CameraRawMetadata) -> Option<&'a CameraProfile>,
) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_camera_raw_with_resolver_preflighted(src, budget, &report, false, resolve)
}

fn decode_camera_raw_with_resolver_preflighted<'a>(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
    simd_enabled: bool,
    resolve: impl FnOnce(&CameraRawMetadata) -> Option<&'a CameraProfile>,
) -> ImgResult<DecodedImage> {
    if !matches!(report.container, ContainerKind::Raw | ContainerKind::Tiff) {
        return Err(ImgError::malformed(
            format!(
                "expected camera RAW or TIFF-based RAW container, got {:?}",
                report.container
            ),
            Some(0),
        ));
    }
    let raw = libimg_raw::decode_camera_raw_with_simd(src, budget, simd_enabled)?;
    let fallback = resolve(&raw.metadata);
    let params = DevelopParams::from_camera_raw_metadata(&raw.metadata, fallback)?;
    let (mut spec, caps, mut data) =
        libimg_raw::develop_raw_default_with_simd(&raw.mosaic, &params, budget, simd_enabled)?;
    libimg_raw::apply_default_raw_tone_curve_rgba_f32_bytes(&raw.metadata, &mut data);
    attach_raw_exif(src, report.container, &raw.metadata, &mut spec, budget)?;
    DecodedImage::new(spec, caps, data)
}

/// Decode a vendor camera RAW container and develop it using explicit [`DevelopParams`]
/// under `budget`.
pub fn develop_camera_raw(
    src: &[u8],
    params: &DevelopParams,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    if !matches!(report.container, ContainerKind::Raw | ContainerKind::Tiff) {
        return Err(ImgError::malformed(
            format!(
                "expected camera RAW or TIFF-based RAW container, got {:?}",
                report.container
            ),
            Some(0),
        ));
    }
    let raw = libimg_raw::decode_camera_raw(src, budget)?;
    let (mut spec, caps, data) = libimg_raw::develop_raw(&raw.mosaic, params, budget)?;
    attach_raw_exif(src, report.container, &raw.metadata, &mut spec, budget)?;
    DecodedImage::new(spec, caps, data)
}

fn attach_raw_exif(
    src: &[u8],
    container: ContainerKind,
    meta: &CameraRawMetadata,
    spec: &mut ImageSpec,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if container == ContainerKind::Tiff {
        let prior_meta = spec
            .color
            .icc_profile
            .as_ref()
            .map_or(0u64, |b| b.len() as u64);
        let (orientation, exif) =
            crate::exif::extract_tiff_exif_and_orientation(src, 0, prior_meta, budget)?;
        spec.orientation =
            orientation.or_else(|| meta.orientation.and_then(Orientation::from_exif));
        spec.exif = exif;
    } else {
        spec.orientation = meta.orientation.and_then(Orientation::from_exif);
    }
    Ok(())
}
