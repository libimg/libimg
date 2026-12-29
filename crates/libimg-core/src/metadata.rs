//! Typed export metadata redaction policy and bounded XMP scrubbing helpers.
//!
//! Gated to `not(target_arch = "wasm32")` so `minimal` and `web_default` WASM
//! bundles remain byte-identical (`+0 B`).

use serde::{Deserialize, Serialize};

use crate::budget::ResourceBudget;
use crate::error::ImgResult;
use crate::xmp::scrub_xmp_packet;

/// Policy controlling how EXIF, XMP, orientation, ICC, and CICP metadata are
/// preserved, redacted, or stripped during image export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetadataPolicy {
    /// Preserve all EXIF, XMP, orientation, ICC, and CICP metadata unchanged.
    #[default]
    KeepAll,
    /// Selective redaction preset for web/public publishing.
    ///
    /// Preserves display `Orientation` (`0x0112`) and repacks EXIF from only
    /// surviving tags so stripped GPS, serial, `MakerNote`, or thumbnail bytes
    /// never remain in orphaned slack space.
    WebSafe {
        /// Remove EXIF `GPSInfoIFD` (`0x8825`) and XMP GPS / IPTC location tags.
        strip_gps: bool,
        /// Remove camera/lens/body serial numbers, owner names, unique image
        /// IDs, `MakerNote`, and related device identifiers from EXIF and XMP.
        strip_serial: bool,
        /// Remove private/vendor/app XMP namespaces (using a fail-closed public
        /// allowlist), XML comments, non-empty `rdf:about`, unused `xmlns:*`
        /// declarations, and private EXIF notes (`MakerNote`, `UserComment`,
        /// `ImageHistory`, vendor tags `>= 0xC000`).
        strip_private_xmp: bool,
        /// Keep copyright and creator/attribution tags (`Copyright`, `Artist`,
        /// `dc:rights`, `dc:creator`, `xmpRights:*`, `photoshop:Credit/Source`,
        /// `plus:` copyright fields); strip them when `false`.
        keep_copyright: bool,
        /// Keep embedded `icc_profile` and `cicp` color signaling; clear both
        /// when `false`.
        keep_icc_cicp: bool,
    },
    /// Strip all EXIF, XMP, and `Orientation` metadata while preserving ICC,
    /// CICP, and colorimetry (plus HDR gain-map signaling tags when scrubbing a
    /// gain-map XMP packet via [`scrub_xmp_preserving_gain_map`]).
    ///
    /// Callers with non-identity coded orientation should orient pixels upright
    /// before applying `StripAllExceptColor` so no `Orientation` EXIF tag is
    /// needed.
    StripAllExceptColor,
}

impl MetadataPolicy {
    /// Standard web-safe preset: strips GPS, serials, and private XMP while
    /// keeping copyright/creator attribution and ICC/CICP color metadata.
    #[inline]
    pub const fn web_safe() -> Self {
        Self::WebSafe {
            strip_gps: true,
            strip_serial: true,
            strip_private_xmp: true,
            keep_copyright: true,
            keep_icc_cicp: true,
        }
    }

    /// Return `true` when GPS/location metadata should be stripped.
    #[inline]
    pub const fn strips_gps(self) -> bool {
        match self {
            Self::KeepAll => false,
            Self::WebSafe { strip_gps, .. } => strip_gps,
            Self::StripAllExceptColor => true,
        }
    }

    /// Return `true` when camera/lens serial and owner identifiers should be stripped.
    #[inline]
    pub const fn strips_serial(self) -> bool {
        match self {
            Self::KeepAll => false,
            Self::WebSafe { strip_serial, .. } => strip_serial,
            Self::StripAllExceptColor => true,
        }
    }

    /// Return `true` when private/vendor XMP and private EXIF notes should be stripped.
    #[inline]
    pub const fn strips_private_xmp(self) -> bool {
        match self {
            Self::KeepAll => false,
            Self::WebSafe {
                strip_private_xmp, ..
            } => strip_private_xmp,
            Self::StripAllExceptColor => true,
        }
    }

    /// Return `true` when copyright and creator attribution should be preserved.
    #[inline]
    pub const fn keeps_copyright(self) -> bool {
        match self {
            Self::KeepAll => true,
            Self::WebSafe { keep_copyright, .. } => keep_copyright,
            Self::StripAllExceptColor => false,
        }
    }

    /// Return `true` when embedded ICC profiles and CICP descriptors should be preserved.
    #[inline]
    pub const fn keeps_icc_cicp(self) -> bool {
        match self {
            Self::KeepAll | Self::StripAllExceptColor => true,
            Self::WebSafe { keep_icc_cicp, .. } => keep_icc_cicp,
        }
    }
}

/// Redact a UTF-8 XMP XML packet according to `policy` under `budget`.
///
/// Returns `Ok(None)` when `xmp` is empty, `policy` is
/// [`MetadataPolicy::StripAllExceptColor`], or zero properties survive
/// redaction. Fails closed on malformed, non-UTF-8, DTD/XXE, or oversized XMP
/// packets under [`MetadataPolicy::WebSafe`] so unparsed private data can never
/// leak through.
pub fn scrub_xmp(
    xmp: &[u8],
    policy: MetadataPolicy,
    budget: &ResourceBudget,
) -> ImgResult<Option<Vec<u8>>> {
    scrub_xmp_packet(xmp, policy, false, budget)
}

/// Same as [`scrub_xmp`], but also retains Adobe `hdrgm:` and UltraHDR
/// `Container:` / `Item:` gain-map signaling properties (including under
/// [`MetadataPolicy::StripAllExceptColor`]) so HDR gain-map rendering remains
/// intact while GPS, serials, and private XMP are scrubbed.
pub fn scrub_xmp_preserving_gain_map(
    xmp: &[u8],
    policy: MetadataPolicy,
    budget: &ResourceBudget,
) -> ImgResult<Option<Vec<u8>>> {
    scrub_xmp_packet(xmp, policy, true, budget)
}
