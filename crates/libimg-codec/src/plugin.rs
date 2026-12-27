//! Runtime executable [`CodecPlugin`] trait and host-side [`ResourceBudget`] output validators.
//!
//! `libimg-core` keeps [`libimg_core::CodecRegistry`] strictly metadata-only so lightweight
//! builds (including `wasm32` `minimal`) do not pull runtime plugin execution into the core
//! schema crate. Executable plugins implement [`CodecPlugin`] here and are registered on a
//! host execution context (such as `libimg::ImgContext`), which validates every returned
//! [`PreflightReport`] and [`DecodedImage`] against the active [`ResourceBudget`] before
//! returning it to callers.

use libimg_core::{ImgError, ImgResult, ResourceBudget};

use crate::{CodecCapabilities, DecodedImage, PreflightReport};

/// Runtime-registered, thread-safe image codec plugin.
///
/// Implementations are treated as untrusted with respect to [`ResourceBudget`] enforcement:
/// hosts validate returned [`PreflightReport`] values with [`validate_plugin_preflight`] and
/// returned [`DecodedImage`] values with [`validate_plugin_image`] (plus decompression-ratio
/// and encoded-output allocation checks) before handing outputs back to callers.
pub trait CodecPlugin: Send + Sync {
    /// Capability flags advertised by this plugin, unified with built-in
    /// [`crate::CodecDescriptor::capabilities`].
    ///
    /// Defaults to [`CodecCapabilities::DECODE`] for backwards compatibility with
    /// decode-only plugin implementations.
    fn capabilities(&self) -> CodecCapabilities {
        CodecCapabilities::DECODE
    }

    /// Fast, side-effect-free header/container probe returning `true` when this plugin can
    /// inspect or decode `head`.
    ///
    /// `head` may be either a complete container or a leading header window of at most
    /// [`crate::PREFLIGHT_HEADER_WINDOW`] bytes.
    fn probe(&self, head: &[u8]) -> bool;

    /// Inspect `src` without allocating full pixel buffers and return a [`PreflightReport`]
    /// bounded by `budget`.
    ///
    /// `src` may be either a complete container or a leading header window of at most
    /// [`crate::PREFLIGHT_HEADER_WINDOW`] bytes when probing or streaming a non-slice source.
    /// Implementations should return `width: None, height: None` when dimensions lie past a
    /// truncated prefix rather than failing solely on missing trailing pixel bytes.
    fn preflight(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<PreflightReport>;

    /// Decode a complete encoded container `src` into a [`DecodedImage`] under `budget`.
    fn decode(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage>;

    /// Encode `image` into this plugin's container format under `budget`.
    ///
    /// Decode-only plugins may rely on the default implementation, which returns
    /// [`ImgError::UnsupportedFeature`].
    fn encode(&self, image: &DecodedImage, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
        let _ = (image, budget);
        Err(ImgError::unsupported(
            "codec plugin does not support encoding",
            None,
        ))
    }
}

/// Validate a plugin-produced [`PreflightReport`] against `budget` on the host side.
///
/// Enforces:
/// - `budget.validate()`;
/// - `width` and `height` are either both `Some` (non-zero and within `max_width`,
///   `max_height`, `max_pixels`, and `max_live_bytes`/`max_total_bytes` at the 1-byte-per-pixel
///   lower bound) or both `None`;
/// - non-zero `frames <= max_frames` and non-zero `progressive_scans <= max_scans`;
/// - `metadata_bytes <= max_metadata_bytes` and within `max_live_bytes`/`max_total_bytes`;
/// - `estimated_live_bytes` within `max_live_bytes`/`max_total_bytes`.
pub fn validate_plugin_preflight(
    report: &PreflightReport,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    match (report.width, report.height) {
        (Some(width), Some(height)) => {
            let pixels = budget.check_dimensions(width, height)?;
            // Every valid `ImageSpec` occupies at least 1 byte per pixel (`Gray` `U8`), so
            // reject reports that under-claim `estimated_live_bytes` for an oversized raster.
            budget.check_alloc_bytes(pixels)?;
        }
        (None, None) => {}
        (Some(_), None) | (None, Some(_)) => {
            return Err(ImgError::malformed(
                "plugin preflight must report both width and height or neither",
                None,
            ));
        }
    }
    if report.frames > 0 {
        budget.check_frames(report.frames)?;
    }
    if report.progressive_scans > 0 {
        budget.check_scans(report.progressive_scans)?;
    }
    if report.metadata_bytes > 0 {
        budget.check_metadata_bytes(report.metadata_bytes)?;
        budget.check_alloc_bytes(report.metadata_bytes)?;
    }
    if report.estimated_live_bytes > 0 {
        budget.check_alloc_bytes(report.estimated_live_bytes)?;
    }
    Ok(())
}

/// Validate a plugin-produced (or plugin-bound) [`DecodedImage`] against `budget` on the host.
///
/// Enforces [`ResourceBudget::check_spec`], exact `image.data.len() == spec.buffer_bytes()`,
/// non-zero capability `tile_grid` bounds against `max_tile_count`, [`crate::GainMap`]
/// consistency/dimensions/metadata bounds, and combined pixel + metadata + gain-map bytes
/// against `max_live_bytes` and `max_total_bytes`.
pub fn validate_plugin_image(image: &DecodedImage, budget: &ResourceBudget) -> ImgResult<()> {
    budget.validate()?;
    budget.check_spec(&image.spec)?;
    let expected = image.spec.buffer_bytes()?;
    if image.data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "plugin decoded pixel buffer byte length mismatch",
            None,
            expected as u64,
            image.data.len() as u64,
        ));
    }
    if let Some((cols, rows)) = image.capabilities.tile_grid {
        if cols == 0 || rows == 0 {
            return Err(ImgError::malformed(
                "plugin capability tile_grid dimensions must be non-zero",
                None,
            ));
        }
        let tiles = u64::from(cols)
            .checked_mul(u64::from(rows))
            .ok_or_else(|| {
                ImgError::overflow(
                    "plugin_capability_tile_count",
                    Some(u64::from(cols)),
                    Some(u64::from(rows)),
                )
            })?;
        budget.check_tile_count(tiles)?;
    }

    let icc_bytes = image
        .spec
        .color
        .icc_profile
        .as_ref()
        .map_or(0u64, |b| b.len() as u64);
    let exif_bytes = image.spec.exif.as_ref().map_or(0u64, |b| b.len() as u64);
    let mut meta_bytes = icc_bytes.checked_add(exif_bytes).ok_or_else(|| {
        ImgError::overflow("plugin_metadata_bytes", Some(icc_bytes), Some(exif_bytes))
    })?;
    let mut gain_map_image_bytes = 0u64;

    if let Some(ref gm) = image.gain_map {
        if !image.spec.has_gain_map {
            return Err(ImgError::malformed(
                "plugin attached gain_map payload with spec.has_gain_map set to false",
                None,
            ));
        }
        match (gm.width, gm.height) {
            (Some(w), Some(h)) => {
                budget.check_dimensions(w, h)?;
            }
            (None, None) => {}
            (Some(_), None) | (None, Some(_)) => {
                return Err(ImgError::malformed(
                    "plugin gain_map must report both width and height or neither",
                    None,
                ));
            }
        }
        let gm_meta = gm.metadata_bytes();
        meta_bytes = meta_bytes.checked_add(gm_meta).ok_or_else(|| {
            ImgError::overflow("plugin_gain_map_metadata", Some(meta_bytes), Some(gm_meta))
        })?;
        if meta_bytes > 0 {
            budget.check_metadata_bytes(meta_bytes)?;
        }
        gain_map_image_bytes = gm.image_data.len() as u64;
    }

    let total_live = (expected as u64)
        .checked_add(meta_bytes)
        .and_then(|sum| sum.checked_add(gain_map_image_bytes))
        .ok_or_else(|| {
            ImgError::overflow(
                "plugin_total_live_bytes",
                Some(expected as u64),
                Some(meta_bytes.saturating_add(gain_map_image_bytes)),
            )
        })?;
    budget.check_alloc_bytes(total_live)?;
    Ok(())
}
