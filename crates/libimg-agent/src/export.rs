//! Single-decode multi-branch `srcset` export DAG types, validation,
//! color-managed fan-out execution, and deterministic JSON/NDJSON manifests.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use libimg_codec::{
    AvifEncodeOptions, CodecFormat, DecodedImage, GainMap, GainMapComputeOptions,
    GainMapImageFormat, GainMapParams, JpegEncodeOptions, UltraHdrMetadataMode,
    apply_metadata_policy, compute_gain_map, decode_gain_map_image, encode_gain_map_avif,
    encode_gain_map_jpeg, encode_gain_map_jxl, encode_slice_with_policy, reconstruct_hdr,
    resolve_gain_map_params,
};
use libimg_core::{
    AlphaMode, BudgetKind, ChannelLayout, Cicp, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    MetadataPolicy, Orientation, PixelFormat, Primaries, ResourceBudget, SampleType, TransferFn,
};
use libimg_hal::CpuBackend;
use libimg_ops::color::{linear_to_srgb_channel, srgb_to_linear_channel};
use libimg_ops::icc::{ColorProfile, ColorTransform, inspect_icc_profile};
use libimg_ops::tonemap::{ToneMapCurve, ToneMapParams, apply_tone_map_rgba_f32};
use libimg_ops::{BorderMode, SpatialOp};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::config::AgentContext;
use crate::error::{AgentError, AgentResult};
use crate::probe::ProbeCicp;
use crate::runner::{adapt_for_encode, check_wall_timeout, resolve_output_format, sha256_bytes};

/// Canonical schema version for [`ExportManifest`].
pub const EXPORT_MANIFEST_SCHEMA_VERSION: &str = "libimg.manifest@v1";
/// Hard upper bound on total expanded export branches in a single `libimg.dag@v1`.
pub const MAX_EXPORT_BRANCHES: usize = 256;
/// Maximum filename stem length accepted in [`DagSrcsetSpec::stem`].
const MAX_STEM_BYTES: usize = 200;

/// Target color space / dynamic-range rendition for an export branch.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ExportColorSpace {
    /// Keep the tapped node's color space unchanged (no gamut conversion).
    Source,
    /// Standard sRGB (IEC 61966-2-1, CICP `1/13/0/1`).
    #[default]
    Srgb,
    /// Display P3 (SMPTE EG 432-1, sRGB transfer, CICP `12/13/0/1`).
    DisplayP3,
    /// ISO/TS 21496-1 UltraHDR gain map with an sRGB SDR base (`jpeg`, `avif`, `jxl` only).
    UltraHdr,
    /// ISO/TS 21496-1 UltraHDR gain map with a Display P3 SDR base (`jpeg`, `avif`, `jxl` only).
    UltraHdrP3,
}

impl ExportColorSpace {
    /// Canonical lowercase slug used in manifests and generated `srcset` filenames.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Srgb => "srgb",
            Self::DisplayP3 => "display-p3",
            Self::UltraHdr => "ultrahdr",
            Self::UltraHdrP3 => "ultrahdr-p3",
        }
    }

    /// Returns `true` when this rendition attaches an ISO/TS 21496-1 HDR gain map.
    #[inline]
    pub const fn is_ultra_hdr(self) -> bool {
        matches!(self, Self::UltraHdr | Self::UltraHdrP3)
    }

    /// Parse a CLI color-space token (case-insensitive, accepts hyphens or underscores).
    pub fn from_cli_str(raw: &str) -> AgentResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "source" => Ok(Self::Source),
            "srgb" => Ok(Self::Srgb),
            "display-p3" | "display_p3" | "displayp3" | "p3" => Ok(Self::DisplayP3),
            "ultrahdr" | "ultra-hdr" | "ultra_hdr" => Ok(Self::UltraHdr),
            "ultrahdr-p3" | "ultra-hdr-p3" | "ultra_hdr_p3" | "ultrahdrp3" => Ok(Self::UltraHdrP3),
            other => Err(AgentError::invalid_input(
                format!("unknown export color space `{other}`"),
                Some("Use one of: source, srgb, display-p3, ultrahdr, ultrahdr-p3.".to_owned()),
            )),
        }
    }
}

/// JSON-Schema-derivable export metadata redaction policy mirroring
/// [`libimg_core::MetadataPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DagMetadataPolicy {
    /// Preserve all EXIF, XMP, orientation, ICC, and CICP metadata unchanged.
    KeepAll,
    /// Standard web-safe preset (`MetadataPolicy::web_safe()`): strip GPS,
    /// serials, and private XMP while preserving copyright and ICC/CICP.
    #[default]
    WebSafe,
    /// Strip all EXIF, XMP, and orientation while keeping ICC/CICP (and HDR
    /// gain-map signaling when exporting UltraHDR).
    StripAllExceptColor,
    /// Fine-grained [`MetadataPolicy::WebSafe`] configuration.
    Custom {
        strip_gps: bool,
        strip_serial: bool,
        strip_private_xmp: bool,
        keep_copyright: bool,
        keep_icc_cicp: bool,
    },
}

impl DagMetadataPolicy {
    /// Convert into the core [`MetadataPolicy`].
    #[inline]
    pub const fn into_core(self) -> MetadataPolicy {
        match self {
            Self::KeepAll => MetadataPolicy::KeepAll,
            Self::WebSafe => MetadataPolicy::web_safe(),
            Self::StripAllExceptColor => MetadataPolicy::StripAllExceptColor,
            Self::Custom {
                strip_gps,
                strip_serial,
                strip_private_xmp,
                keep_copyright,
                keep_icc_cicp,
            } => MetadataPolicy::WebSafe {
                strip_gps,
                strip_serial,
                strip_private_xmp,
                keep_copyright,
                keep_icc_cicp,
            },
        }
    }

    /// Canonical label recorded in [`ExportManifestEntry::metadata_policy`].
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KeepAll => "keep_all",
            Self::WebSafe => "web_safe",
            Self::StripAllExceptColor => "strip_all_except_color",
            Self::Custom { .. } => "custom",
        }
    }

    /// Parse a CLI metadata-policy preset name.
    pub fn from_cli_str(raw: &str) -> AgentResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "keep-all" | "keep_all" => Ok(Self::KeepAll),
            "web-safe" | "web_safe" => Ok(Self::WebSafe),
            "strip-all-except-color" | "strip_all_except_color" | "strip" => {
                Ok(Self::StripAllExceptColor)
            }
            other => Err(AgentError::invalid_input(
                format!("unknown metadata policy `{other}`"),
                Some("Use one of: keep-all, web-safe, strip-all-except-color.".to_owned()),
            )),
        }
    }
}

/// Explicit output branch in `DagDocument::sinks` (`libimg.dag@v1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DagExportSink {
    /// Optional branch identifier (auto-generated when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Source node ID or `"source"` (defaults to the sole terminal node, or `"source"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// Optional destination file path (omitted for in-memory manifest-only encoding).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Output codec format (inferred from `path` extension if omitted; defaults to `png`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Optional responsive target width in pixels (aspect ratio preserved).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Target color space / dynamic range (defaults to `source`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_space: Option<ExportColorSpace>,
    /// Metadata redaction policy (defaults to `web_safe`).
    ///
    /// Note: source EXIF and `Orientation` are carried through uncomposed
    /// (matching single-sink `run_dag_path`); when a DAG applies geometric
    /// `flip`/`rotate90` ops to an oriented source, use `strip_all_except_color`
    /// to avoid double-rotation in orientation-aware viewers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata_policy: Option<DagMetadataPolicy>,
    /// Override ICC profile embedding (defaults to `true` for Display P3, `false` for sRGB).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_icc: Option<bool>,
    /// Allow resizing above the tapped node's width when `width` exceeds it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_upscale: bool,
    /// Compute a 3-channel RGB ISO/TS 21496-1 gain map (instead of the default
    /// single-channel luminance gain map) when synthesizing an UltraHDR output
    /// from linear HDR or a cross-gamut reconstructed HDR source. Ignored on
    /// non-UltraHDR branches and same-gamut gain-map passthrough.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub multichannel_gain_map: bool,
}

/// Declarative responsive `srcset` pyramid fan-out in `DagDocument::srcset`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DagSrcsetSpec {
    /// Source node ID or `"source"` (defaults to the sole terminal node, or `"source"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// Optional directory where `{stem}-{width}w-{color_space}.{ext}` files are written.
    /// When `None`, branches are encoded in memory and reported with `path: None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_dir: Option<String>,
    /// Optional safe filename stem (defaults to the input file stem, or `"image"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stem: Option<String>,
    /// Target responsive widths in pixels (e.g. `[640, 1280, 2048, 3840]`).
    pub widths: Vec<u32>,
    /// Target codec formats (e.g. `["jxl", "avif", "webp", "jpeg"]`).
    pub formats: Vec<String>,
    /// Target color spaces (defaults to `["srgb"]` when empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub color_spaces: Vec<ExportColorSpace>,
    /// Metadata redaction policy applied to every generated branch (defaults to `web_safe`).
    ///
    /// Note: source EXIF and `Orientation` are carried through uncomposed;
    /// prefer `strip_all_except_color` after `flip`/`rotate90` DAG ops on
    /// oriented sources to avoid double-rotation in viewers.
    #[serde(default)]
    pub metadata_policy: DagMetadataPolicy,
    /// Override ICC profile embedding (defaults to `true` for Display P3, `false` for sRGB).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_icc: Option<bool>,
    /// Allow upscaling above the tapped node's width. When `false` (default),
    /// widths exceeding the source width are clamped to the source width and
    /// deduplicated.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_upscale: bool,
    /// Compute a 3-channel RGB ISO/TS 21496-1 gain map (instead of the default
    /// single-channel luminance gain map) when synthesizing UltraHDR branches
    /// from linear HDR or a cross-gamut reconstructed HDR source. Ignored on
    /// non-UltraHDR branches and same-gamut gain-map passthrough.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub multichannel_gain_map: bool,
}

/// Zero-pixel planned export branch emitted inside [`crate::DryRunPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PlannedExportOutput {
    pub id: String,
    pub from: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub format: String,
    pub width: u32,
    pub height: u32,
    pub color_space: String,
    pub metadata_policy: String,
}

/// Single deterministic encoded artifact entry inside [`ExportManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExportManifestEntry {
    pub id: String,
    pub from: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub format: String,
    pub mime_type: String,
    pub width: u32,
    pub height: u32,
    pub bytes: usize,
    pub sha256: String,
    pub color_space: String,
    pub has_gain_map: bool,
    pub metadata_policy: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cicp: Option<ProbeCicp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icc_bytes: Option<usize>,
}

/// Deterministic output manifest produced by a single-decode multi-branch export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExportManifest {
    pub schema_version: String,
    pub content_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_path: Option<String>,
    pub input_width: u32,
    pub input_height: u32,
    /// Number of full source-image decodes performed (always `1`).
    pub decode_count: u32,
    /// Sum of encoded `bytes` across all [`Self::outputs`].
    pub total_bytes: u64,
    /// Encoded outputs sorted deterministically by `(width, color_space, format, path, id)`.
    pub outputs: Vec<ExportManifestEntry>,
}

impl ExportManifest {
    /// Write one compact JSON object per output entry (NDJSON, zero ANSI).
    pub fn write_ndjson<W: Write>(&self, writer: &mut W) -> AgentResult<()> {
        for entry in &self.outputs {
            let line = serde_json::to_string(entry).map_err(|e| {
                AgentError::internal(format!("failed to serialize manifest entry: {e}"))
            })?;
            writer
                .write_all(line.as_bytes())
                .and_then(|()| writer.write_all(b"\n"))
                .map_err(|e| {
                    AgentError::io(format!("failed to write NDJSON manifest: {e}"), false)
                })?;
        }
        writer
            .flush()
            .map_err(|e| AgentError::io(format!("failed to flush NDJSON manifest: {e}"), false))
    }

    /// Render the manifest entries as an NDJSON string.
    pub fn to_ndjson(&self) -> AgentResult<String> {
        let mut buf = Vec::new();
        self.write_ndjson(&mut buf)?;
        String::from_utf8(buf)
            .map_err(|e| AgentError::internal(format!("NDJSON manifest not UTF-8: {e}")))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ValidatedExportBranch {
    pub id: String,
    pub from: String,
    pub explicit_path: Option<PathBuf>,
    pub srcset_out_dir: Option<PathBuf>,
    pub srcset_stem: Option<String>,
    pub from_srcset: bool,
    pub format: CodecFormat,
    pub target_width: Option<u32>,
    pub color_space: ExportColorSpace,
    pub metadata_policy: DagMetadataPolicy,
    pub embed_icc: Option<bool>,
    pub allow_upscale: bool,
    pub multichannel_gain_map: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedExportBranch {
    pub id: String,
    pub from: String,
    pub path: Option<PathBuf>,
    pub name: Option<String>,
    pub format: CodecFormat,
    pub width: u32,
    pub height: u32,
    pub color_space: ExportColorSpace,
    pub metadata_policy: DagMetadataPolicy,
    pub embed_icc: Option<bool>,
    pub multichannel_gain_map: bool,
}

fn validate_stem(stem: &str) -> AgentResult<()> {
    if stem.is_empty() || stem.len() > MAX_STEM_BYTES {
        return Err(AgentError::schema_invalid(
            format!("srcset.stem length must be in 1..={MAX_STEM_BYTES}"),
            None,
            None,
        ));
    }
    if stem == "."
        || stem == ".."
        || stem.contains(['/', '\\', '\0', ':'])
        || stem.chars().any(char::is_control)
    {
        return Err(AgentError::schema_invalid(
            format!(
                "srcset.stem `{stem}` must be a plain filename without path separators or control chars"
            ),
            None,
            Some("Provide a bare filename stem such as `hero` or `IMG_0001`.".to_owned()),
        ));
    }
    Ok(())
}

fn default_ext_for(fmt: CodecFormat) -> &'static str {
    match fmt {
        CodecFormat::Jpeg => "jpg",
        other => other.id(),
    }
}

fn supports_ultra_hdr(fmt: CodecFormat) -> bool {
    matches!(
        fmt,
        CodecFormat::Jpeg | CodecFormat::Avif | CodecFormat::Jxl
    )
}

fn check_format_and_color(fmt: CodecFormat, cs: ExportColorSpace) -> AgentResult<()> {
    if !fmt.as_descriptor().can_encode() {
        return Err(AgentError::unsupported(
            format!("output format `{}` does not support encoding", fmt.id()),
            Some(
                "Choose an encodable format such as jpeg, webp, avif, jxl, png, or tiff."
                    .to_owned(),
            ),
        ));
    }
    if cs.is_ultra_hdr() && !supports_ultra_hdr(fmt) {
        return Err(AgentError::unsupported(
            format!(
                "color space `{}` requires ISO 21496-1 gain-map support (jpeg, avif, or jxl); `{}` is not supported",
                cs.as_str(),
                fmt.id()
            ),
            Some(
                "Use jpeg, avif, or jxl for UltraHDR branches (or separate SDR WebP branches in `sinks`)."
                    .to_owned(),
            ),
        ));
    }
    Ok(())
}

fn resolve_from_id(
    explicit: Option<&str>,
    id_to_idx: &BTreeMap<String, usize>,
    default_terminal: Option<&str>,
    has_nodes: bool,
) -> AgentResult<String> {
    if let Some(id) = explicit {
        if id == "source" || id_to_idx.contains_key(id) {
            return Ok(id.to_owned());
        }
        return Err(AgentError::schema_invalid(
            format!("export branch references unknown node `{id}`"),
            Some(id.to_owned()),
            Some("Set `from` to `source` or an existing DAG node ID.".to_owned()),
        ));
    }
    if !has_nodes {
        return Ok("source".to_owned());
    }
    default_terminal.map(str::to_owned).ok_or_else(|| {
        AgentError::schema_invalid(
            "export branch must specify `from` when the DAG has multiple terminal nodes",
            None,
            Some("Set `from` on each entry in `sinks` / `srcset`.".to_owned()),
        )
    })
}

/// Validate and expand `DagDocument::sinks` and `DagDocument::srcset` against
/// the DAG node graph, returning validated branches (before clamping widths to
/// concrete input dimensions).
pub(crate) fn validate_export_specs(
    sinks: &[DagExportSink],
    srcset: Option<&DagSrcsetSpec>,
    id_to_idx: &BTreeMap<String, usize>,
    default_terminal: Option<&str>,
    has_nodes: bool,
) -> AgentResult<Vec<ValidatedExportBranch>> {
    if sinks.is_empty() && srcset.is_none() {
        return Ok(Vec::new());
    }
    if sinks.len() > MAX_EXPORT_BRANCHES {
        return Err(AgentError::budget_exceeded(
            BudgetKind::Frames,
            MAX_EXPORT_BRANCHES as u64,
            sinks.len() as u64,
            None,
            format!(
                "export branch count {} exceeds MAX_EXPORT_BRANCHES ({MAX_EXPORT_BRANCHES})",
                sinks.len()
            ),
        ));
    }

    let mut out = Vec::new();
    let mut seen_ids = BTreeSet::new();

    for (idx, sink) in sinks.iter().enumerate() {
        let from = resolve_from_id(sink.from.as_deref(), id_to_idx, default_terminal, has_nodes)?;
        if sink.width == Some(0) {
            return Err(AgentError::schema_invalid(
                format!("sinks[{idx}].width must be > 0"),
                None,
                None,
            ));
        }
        let path_buf = sink.path.as_deref().map(PathBuf::from);
        if sink.path.as_deref().is_some_and(|p| p.trim().is_empty()) {
            return Err(AgentError::schema_invalid(
                format!("sinks[{idx}].path must not be empty"),
                None,
                None,
            ));
        }
        let fmt = resolve_output_format(
            None,
            sink.format.as_deref(),
            path_buf.as_deref(),
            CodecFormat::Png,
        )?;
        let cs = sink.color_space.unwrap_or(ExportColorSpace::Source);
        check_format_and_color(fmt, cs)?;
        let id = match sink.id.as_deref() {
            Some(raw) => {
                let t = raw.trim();
                if t.is_empty() {
                    return Err(AgentError::schema_invalid(
                        format!("sinks[{idx}].id must not be empty"),
                        None,
                        None,
                    ));
                }
                t.to_owned()
            }
            None => format!("sink-{idx}"),
        };
        if !seen_ids.insert(id.clone()) {
            return Err(AgentError::schema_invalid(
                format!("duplicate export sink id `{id}`"),
                None,
                None,
            ));
        }
        out.push(ValidatedExportBranch {
            id,
            from,
            explicit_path: path_buf,
            srcset_out_dir: None,
            srcset_stem: None,
            from_srcset: false,
            format: fmt,
            target_width: sink.width,
            color_space: cs,
            metadata_policy: sink.metadata_policy.unwrap_or(DagMetadataPolicy::WebSafe),
            embed_icc: sink.embed_icc,
            allow_upscale: sink.allow_upscale,
            multichannel_gain_map: sink.multichannel_gain_map,
        });
    }

    if let Some(ss) = srcset {
        let from = resolve_from_id(ss.from.as_deref(), id_to_idx, default_terminal, has_nodes)?;
        if let Some(ref stem) = ss.stem {
            validate_stem(stem)?;
        }
        if ss.out_dir.as_deref().is_some_and(|d| d.trim().is_empty()) {
            return Err(AgentError::schema_invalid(
                "srcset.out_dir must not be empty",
                None,
                None,
            ));
        }
        if ss.widths.is_empty() {
            return Err(AgentError::schema_invalid(
                "srcset.widths must contain at least one positive width",
                None,
                Some("Example: `widths: [640, 1280, 2048, 3840]`.".to_owned()),
            ));
        }
        if ss.formats.is_empty() {
            return Err(AgentError::schema_invalid(
                "srcset.formats must contain at least one output format",
                None,
                Some("Example: `formats: [\"jxl\", \"avif\", \"webp\", \"jpeg\"]`.".to_owned()),
            ));
        }
        let mut widths = BTreeSet::new();
        for &w in &ss.widths {
            if w == 0 {
                return Err(AgentError::schema_invalid(
                    "srcset.widths entries must be > 0",
                    None,
                    None,
                ));
            }
            widths.insert(w);
        }
        let mut formats: BTreeMap<&'static str, CodecFormat> = BTreeMap::new();
        for raw in &ss.formats {
            let fmt = resolve_output_format(Some(raw.trim()), None, None, CodecFormat::Png)?;
            formats.insert(fmt.id(), fmt);
        }
        let mut color_spaces = BTreeSet::new();
        if ss.color_spaces.is_empty() {
            color_spaces.insert(ExportColorSpace::Srgb);
        } else {
            color_spaces.extend(ss.color_spaces.iter().copied());
        }

        let combo = (widths.len() as u64)
            .saturating_mul(formats.len() as u64)
            .saturating_mul(color_spaces.len() as u64)
            .saturating_add(out.len() as u64);
        if combo > MAX_EXPORT_BRANCHES as u64 {
            return Err(AgentError::budget_exceeded(
                BudgetKind::Frames,
                MAX_EXPORT_BRANCHES as u64,
                combo,
                None,
                format!(
                    "expanded export branch count {combo} exceeds MAX_EXPORT_BRANCHES ({MAX_EXPORT_BRANCHES})"
                ),
            ));
        }

        for &cs in &color_spaces {
            for &fmt in formats.values() {
                check_format_and_color(fmt, cs)?;
            }
        }

        let out_dir = ss.out_dir.as_deref().map(PathBuf::from);
        for &w in &widths {
            for &cs in &color_spaces {
                for &fmt in formats.values() {
                    let id = format!("srcset-{w}w-{}-{}", cs.as_str(), fmt.id());
                    out.push(ValidatedExportBranch {
                        id,
                        from: from.clone(),
                        explicit_path: None,
                        srcset_out_dir: out_dir.clone(),
                        srcset_stem: ss.stem.clone(),
                        from_srcset: true,
                        format: fmt,
                        target_width: Some(w),
                        color_space: cs,
                        metadata_policy: ss.metadata_policy,
                        embed_icc: ss.embed_icc,
                        allow_upscale: ss.allow_upscale,
                        multichannel_gain_map: ss.multichannel_gain_map,
                    });
                }
            }
        }
    }

    Ok(out)
}

/// Compute aspect-preserving `(dst_w, dst_h)` for a responsive export branch.
pub(crate) fn resolve_branch_dims(
    src_w: u32,
    src_h: u32,
    target_width: Option<u32>,
    allow_upscale: bool,
) -> AgentResult<(u32, u32)> {
    let Some(tw) = target_width else {
        return Ok((src_w, src_h));
    };
    if src_w == 0 || src_h == 0 || tw == 0 {
        return Err(AgentError::schema_invalid(
            "export branch dimensions must be > 0",
            None,
            None,
        ));
    }
    let dst_w = if allow_upscale { tw } else { tw.min(src_w) };
    if dst_w == src_w {
        return Ok((src_w, src_h));
    }
    let num = u128::from(src_h) * u128::from(dst_w) + u128::from(src_w) / 2;
    let dst_h_u128 = (num / u128::from(src_w)).max(1);
    let dst_h = u32::try_from(dst_h_u128).map_err(|_| {
        AgentError::from(ImgError::overflow(
            "export_branch_height",
            Some(u64::from(src_h)),
            Some(u64::from(dst_w)),
        ))
    })?;
    Ok((dst_w, dst_h))
}

fn derive_stem(explicit: Option<&str>, input_path: Option<&Path>) -> String {
    if let Some(s) = explicit {
        return s.to_owned();
    }
    if let Some(raw) = input_path
        .and_then(Path::file_stem)
        .and_then(|s| s.to_str())
        && validate_stem(raw).is_ok()
    {
        return raw.to_owned();
    }
    "image".to_owned()
}

pub(crate) fn lexical_normalize_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut parts: Vec<Component<'_>> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match parts.last() {
                Some(Component::Normal(_)) => {
                    parts.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => parts.push(comp),
            },
            other => parts.push(other),
        }
    }
    let mut out = PathBuf::new();
    for part in parts {
        out.push(part.as_os_str());
    }
    out
}

/// Resolve concrete `(width, height)`, deduplicate clamped `srcset` rungs, and
/// reject duplicate destination paths before any file is written.
pub(crate) fn resolve_export_branches(
    branches: &[ValidatedExportBranch],
    node_dims: &BTreeMap<String, (u32, u32)>,
    input_path: Option<&Path>,
    primary_sink_path: Option<&Path>,
) -> AgentResult<Vec<ResolvedExportBranch>> {
    let mut resolved = Vec::with_capacity(branches.len());
    let mut seen_srcset: BTreeSet<(String, u32, ExportColorSpace, &'static str)> = BTreeSet::new();
    let mut seen_ids: BTreeSet<String> = BTreeSet::new();
    let mut seen_paths: BTreeSet<PathBuf> = BTreeSet::new();
    if let Some(p) = primary_sink_path {
        seen_paths.insert(lexical_normalize_path(p));
    }

    for b in branches {
        let &(sw, sh) = node_dims.get(&b.from).ok_or_else(|| {
            AgentError::internal(format!("missing dimensions for export source `{}`", b.from))
        })?;
        let (dw, dh) = resolve_branch_dims(sw, sh, b.target_width, b.allow_upscale)?;
        if b.from_srcset && !seen_srcset.insert((b.from.clone(), dw, b.color_space, b.format.id()))
        {
            continue;
        }
        let (id, path, name) = if b.from_srcset {
            let stem = derive_stem(b.srcset_stem.as_deref(), input_path);
            let fname = format!(
                "{stem}-{dw}w-{}.{}",
                b.color_space.as_str(),
                default_ext_for(b.format)
            );
            let p = b.srcset_out_dir.as_ref().map(|d| d.join(&fname));
            let id = format!("srcset-{dw}w-{}-{}", b.color_space.as_str(), b.format.id());
            (id, p, Some(fname))
        } else {
            let name = b
                .explicit_path
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned());
            (b.id.clone(), b.explicit_path.clone(), name)
        };

        if !seen_ids.insert(id.clone()) {
            return Err(AgentError::schema_invalid(
                format!("duplicate export branch id `{id}`"),
                None,
                Some("Assign a unique `id` to explicit `sinks` that does not collide with `srcset-*`.".to_owned()),
            ));
        }

        if let Some(ref p) = path
            && !seen_paths.insert(lexical_normalize_path(p))
        {
            return Err(AgentError::schema_invalid(
                format!("duplicate export output path `{}`", p.display()),
                None,
                Some("Assign a unique destination path to every export branch.".to_owned()),
            ));
        }

        resolved.push(ResolvedExportBranch {
            id,
            from: b.from.clone(),
            path,
            name,
            format: b.format,
            width: dw,
            height: dh,
            color_space: b.color_space,
            metadata_policy: b.metadata_policy,
            embed_icc: b.embed_icc,
            multichannel_gain_map: b.multichannel_gain_map,
        });
    }

    resolved.sort_by(|a, b| {
        (
            a.width,
            a.color_space.as_str(),
            a.format.id(),
            a.path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            &a.id,
        )
            .cmp(&(
                b.width,
                b.color_space.as_str(),
                b.format.id(),
                b.path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                &b.id,
            ))
    });
    Ok(resolved)
}

/// Source metadata carried across a single-decode export fan-out.
pub(crate) struct SourceExportMeta {
    pub exif: Option<Arc<[u8]>>,
    pub orientation: Option<Orientation>,
    pub gain_map: Option<GainMap>,
}

pub(crate) struct ExportRunInput<'a> {
    pub content_hash: &'a str,
    pub input_path: Option<&'a Path>,
    pub input_width: u32,
    pub input_height: u32,
    pub branches: &'a [ResolvedExportBranch],
    pub images: &'a BTreeMap<String, DecodedImage>,
    pub source_meta: &'a SourceExportMeta,
    pub started: Instant,
}

fn invert_3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            c00 * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            c01 * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            c02 * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

fn d65_rgb_to_xyz(prim: Primaries) -> Option<[[f64; 3]; 3]> {
    // Standard CIE 1931 xy chromaticities (ITU-R BT.709, SMPTE EG 432-1, ITU-R BT.2020).
    let (rx, ry, gx, gy, bx, by) = match prim {
        Primaries::Srgb | Primaries::Unspecified => (0.64, 0.33, 0.30, 0.60, 0.15, 0.06),
        Primaries::DisplayP3 => (0.68, 0.32, 0.265, 0.69, 0.15, 0.06),
        Primaries::Rec2020 => (0.708, 0.292, 0.170, 0.797, 0.131, 0.046),
        _ => return None,
    };
    let (wx, wy) = (0.3127, 0.3290);
    let m = [
        [rx / ry, gx / gy, bx / by],
        [1.0, 1.0, 1.0],
        [
            (1.0 - rx - ry) / ry,
            (1.0 - gx - gy) / gy,
            (1.0 - bx - by) / by,
        ],
    ];
    let inv = invert_3x3(m)?;
    let w = [wx / wy, 1.0, (1.0 - wx - wy) / wy];
    let s = [
        inv[0][0] * w[0] + inv[0][1] * w[1] + inv[0][2] * w[2],
        inv[1][0] * w[0] + inv[1][1] * w[1] + inv[1][2] * w[2],
        inv[2][0] * w[0] + inv[2][1] * w[1] + inv[2][2] * w[2],
    ];
    Some([
        [m[0][0] * s[0], m[0][1] * s[1], m[0][2] * s[2]],
        [m[1][0] * s[0], m[1][1] * s[1], m[1][2] * s[2]],
        [m[2][0] * s[0], m[2][1] * s[1], m[2][2] * s[2]],
    ])
}

fn convert_linear_hdr_primaries(
    pixels: &mut [[f32; 4]],
    src: Primaries,
    dst: Primaries,
) -> AgentResult<()> {
    let eff_src = if src == Primaries::Unspecified {
        Primaries::Srgb
    } else {
        src
    };
    if eff_src == dst {
        return Ok(());
    }
    let (Some(s2x), Some(d2x)) = (d65_rgb_to_xyz(eff_src), d65_rgb_to_xyz(dst)) else {
        return Err(AgentError::unsupported(
            format!("unsupported linear HDR gamut conversion from {eff_src:?} to {dst:?}"),
            Some(
                "Use sRGB, Display P3, or Rec.2020 linear HDR inputs for UltraHDR export."
                    .to_owned(),
            ),
        ));
    };
    let Some(x2d) = invert_3x3(d2x) else {
        return Err(AgentError::internal(
            "singular destination primaries matrix",
        ));
    };
    let mut mat = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            mat[r][c] =
                (x2d[r][0] * s2x[0][c] + x2d[r][1] * s2x[1][c] + x2d[r][2] * s2x[2][c]) as f32;
        }
    }
    for px in pixels {
        let (r, g, b) = (px[0], px[1], px[2]);
        let nr = mat[0][0] * r + mat[0][1] * g + mat[0][2] * b;
        let ng = mat[1][0] * r + mat[1][1] * g + mat[1][2] * b;
        let nb = mat[2][0] * r + mat[2][1] * g + mat[2][2] * b;
        px[0] = if nr.is_finite() { nr.max(0.0) } else { 0.0 };
        px[1] = if ng.is_finite() { ng.max(0.0) } else { 0.0 };
        px[2] = if nb.is_finite() { nb.max(0.0) } else { 0.0 };
    }
    Ok(())
}

fn resize_rgba_f32(
    src_w: u32,
    src_h: u32,
    src: &[[f32; 4]],
    dst_w: u32,
    dst_h: u32,
    use_lanczos: bool,
    budget: &ResourceBudget,
) -> AgentResult<Vec<[f32; 4]>> {
    if (src_w, src_h) == (dst_w, dst_h) {
        return Ok(src.to_vec());
    }
    let dst_px = budget
        .check_dimensions(dst_w, dst_h)
        .map_err(AgentError::from)?;
    let src_bytes = (src.len() as u64).saturating_mul(16);
    let dst_bytes = dst_px.saturating_mul(16);
    let sp = if use_lanczos {
        SpatialOp::Lanczos3Resize {
            dst_width: dst_w,
            dst_height: dst_h,
            border: BorderMode::Clamp,
        }
    } else {
        SpatialOp::BilinearResize {
            dst_width: dst_w,
            dst_height: dst_h,
            border: BorderMode::Clamp,
        }
    };
    let scratch = CpuBackend::new_safe()
        .spatial_op_scratch_bytes(src_w, src_h, &sp, 1)
        .map_err(AgentError::from)?;
    budget
        .check_alloc_bytes(src_bytes.saturating_add(dst_bytes).saturating_add(scratch))
        .map_err(AgentError::from)?;
    let (_rw, _rh, mut out) = sp
        .apply_rgba_f32(src_w, src_h, src)
        .map_err(AgentError::from)?;
    for px in &mut out {
        for c in &mut px[..3] {
            *c = if c.is_finite() { c.max(0.0) } else { 0.0 };
        }
        px[3] = if px[3].is_finite() {
            px[3].clamp(0.0, 1.0)
        } else {
            1.0
        };
    }
    Ok(out)
}

fn target_sdr_color_info(
    prim: Primaries,
    alpha: AlphaMode,
    embed_icc: Option<bool>,
    budget: &ResourceBudget,
) -> AgentResult<(ColorProfile, ColorInfo)> {
    let (prof, default_embed) = match prim {
        Primaries::DisplayP3 => (ColorProfile::display_p3(), true),
        _ => (ColorProfile::srgb(), false),
    };
    let mut info = prof
        .to_color_info(alpha, budget)
        .map_err(AgentError::from)?;
    let want_icc = embed_icc.unwrap_or(default_embed);
    if want_icc && info.icc_profile.is_none() {
        let icc = prof.to_icc_bytes().map_err(AgentError::from)?;
        budget
            .check_metadata_bytes(icc.len() as u64)
            .map_err(AgentError::from)?;
        info.icc_profile = Some(icc);
    } else if !want_icc {
        info.icc_profile = None;
    }
    Ok((prof, info))
}

fn build_resized_rgba(
    img: &DecodedImage,
    dst_w: u32,
    dst_h: u32,
    budget: &ResourceBudget,
) -> AgentResult<Vec<[f32; 4]>> {
    let src_px = u64::from(img.spec.width).saturating_mul(u64::from(img.spec.height));
    budget
        .check_alloc_bytes(src_px.saturating_mul(16))
        .map_err(AgentError::from)?;
    let mut rgba = img.to_rgba_f32().map_err(AgentError::from)?;
    if (img.spec.width, img.spec.height) == (dst_w, dst_h) {
        return Ok(rgba);
    }
    let linearize_srgb = img.spec.color.transfer == TransferFn::Srgb;
    if linearize_srgb {
        for px in &mut rgba {
            px[0] = srgb_to_linear_channel(px[0]);
            px[1] = srgb_to_linear_channel(px[1]);
            px[2] = srgb_to_linear_channel(px[2]);
        }
    }
    let mut resized = resize_rgba_f32(
        img.spec.width,
        img.spec.height,
        &rgba,
        dst_w,
        dst_h,
        true,
        budget,
    )?;
    drop(rgba);
    if linearize_srgb {
        for px in &mut resized {
            px[0] = linear_to_srgb_channel(px[0].clamp(0.0, 1.0));
            px[1] = linear_to_srgb_channel(px[1].clamp(0.0, 1.0));
            px[2] = linear_to_srgb_channel(px[2].clamp(0.0, 1.0));
        }
    }
    Ok(resized)
}

fn encode_gain_map_for_format(
    gm_img: &DecodedImage,
    params: &GainMapParams,
    fmt: CodecFormat,
    budget: &ResourceBudget,
) -> AgentResult<GainMap> {
    match fmt {
        CodecFormat::Jpeg => encode_gain_map_jpeg(
            gm_img,
            params,
            JpegEncodeOptions::default(),
            UltraHdrMetadataMode::Iso21496AndXmp,
            budget,
        )
        .map_err(AgentError::from),
        CodecFormat::Avif => {
            encode_gain_map_avif(gm_img, params, AvifEncodeOptions::default(), true, budget)
                .map_err(AgentError::from)
        }
        CodecFormat::Jxl => encode_gain_map_jxl(gm_img, params, budget).map_err(AgentError::from),
        other => Err(AgentError::unsupported(
            format!(
                "format `{}` does not support UltraHDR gain maps",
                other.id()
            ),
            None,
        )),
    }
}

fn gain_map_matches_format(gm: &GainMap, fmt: CodecFormat) -> bool {
    matches!(
        (gm.image_format, fmt),
        (GainMapImageFormat::Jpeg, CodecFormat::Jpeg)
            | (GainMapImageFormat::Av1, CodecFormat::Avif)
            | (GainMapImageFormat::Jxl, CodecFormat::Jxl)
    )
}

fn resize_gain_map_image(
    gm_img: &DecodedImage,
    src_dims: (u32, u32),
    dst_dims: (u32, u32),
    budget: &ResourceBudget,
) -> AgentResult<DecodedImage> {
    if src_dims == dst_dims {
        return Ok(gm_img.clone());
    }
    let gw = u32::try_from(
        ((u128::from(gm_img.spec.width) * u128::from(dst_dims.0) + u128::from(src_dims.0) / 2)
            / u128::from(src_dims.0))
        .max(1),
    )
    .map_err(|_| AgentError::from(ImgError::overflow("gain_map_resize_width", None, None)))?;
    let gh = u32::try_from(
        ((u128::from(gm_img.spec.height) * u128::from(dst_dims.1) + u128::from(src_dims.1) / 2)
            / u128::from(src_dims.1))
        .max(1),
    )
    .map_err(|_| AgentError::from(ImgError::overflow("gain_map_resize_height", None, None)))?;
    if (gw, gh) == (gm_img.spec.width, gm_img.spec.height) {
        return Ok(gm_img.clone());
    }
    let rgba = gm_img.to_rgba_f32().map_err(AgentError::from)?;
    let resized = resize_rgba_f32(
        gm_img.spec.width,
        gm_img.spec.height,
        &rgba,
        gw,
        gh,
        false,
        budget,
    )?;
    let pf = if gm_img.spec.format.layout == ChannelLayout::Gray {
        PixelFormat::GRAY8
    } else {
        PixelFormat::RGB8
    };
    let mut spec = ImageSpec::new(gw, gh, pf).map_err(AgentError::from)?;
    spec.color = ColorInfo {
        alpha: AlphaMode::Opaque,
        ..ColorInfo::srgb()
    };
    DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), &resized)
        .map_err(AgentError::from)
}

fn build_ultrahdr_from_linear(
    hdr_src: &DecodedImage,
    branch: &ResolvedExportBranch,
    target_prim: Primaries,
    multichannel: bool,
    budget: &ResourceBudget,
) -> AgentResult<(DecodedImage, GainMap)> {
    let (hdr_prim, _) =
        resolve_ultrahdr_color(&hdr_src.spec, TransferFn::Linear, &branch.id, budget)?;
    let mut hdr_rgba = build_resized_rgba(hdr_src, branch.width, branch.height, budget)?;
    convert_linear_hdr_primaries(&mut hdr_rgba, hdr_prim, target_prim)?;

    budget
        .check_alloc_bytes((hdr_rgba.len() as u64).saturating_mul(32))
        .map_err(AgentError::from)?;
    let mut sdr_rgba = hdr_rgba.clone();
    apply_tone_map_rgba_f32(
        branch.width,
        branch.height,
        &mut sdr_rgba,
        ToneMapParams {
            curve: ToneMapCurve::Reinhard,
            ..ToneMapParams::default()
        },
    )
    .map_err(AgentError::from)?;
    for px in &mut sdr_rgba {
        px[0] = linear_to_srgb_channel(px[0].clamp(0.0, 1.0));
        px[1] = linear_to_srgb_channel(px[1].clamp(0.0, 1.0));
        px[2] = linear_to_srgb_channel(px[2].clamp(0.0, 1.0));
        px[3] = 1.0;
    }

    let (_, sdr_color) =
        target_sdr_color_info(target_prim, AlphaMode::Opaque, branch.embed_icc, budget)?;
    let mut sdr_spec =
        ImageSpec::new(branch.width, branch.height, PixelFormat::RGB8).map_err(AgentError::from)?;
    sdr_spec.color = sdr_color;
    let sdr_img = DecodedImage::from_rgba_f32(sdr_spec, DecodeCapabilities::default(), &sdr_rgba)
        .map_err(AgentError::from)?;
    drop(sdr_rgba);

    let mut hdr_spec = ImageSpec::new(branch.width, branch.height, PixelFormat::RGBA_F32)
        .map_err(AgentError::from)?;
    hdr_spec.color = ColorInfo {
        primaries: target_prim,
        transfer: TransferFn::Linear,
        alpha: AlphaMode::Opaque,
        cicp: Some(Cicp {
            color_primaries: if target_prim == Primaries::DisplayP3 {
                12
            } else {
                1
            },
            transfer_characteristics: 8,
            matrix_coefficients: 0,
            full_range: true,
        }),
        icc_profile: None,
    };
    let hdr_img = DecodedImage::from_rgba_f32(hdr_spec, DecodeCapabilities::default(), &hdr_rgba)
        .map_err(AgentError::from)?;
    drop(hdr_rgba);

    let gm_opts = GainMapComputeOptions {
        multichannel,
        ..GainMapComputeOptions::default()
    };
    let computed =
        compute_gain_map(&sdr_img, &hdr_img, &gm_opts, budget).map_err(AgentError::from)?;
    drop(hdr_img);
    let gm = encode_gain_map_for_format(&computed.image, &computed.params, branch.format, budget)?;
    Ok((sdr_img, gm))
}

fn primaries_label(prim: Primaries) -> String {
    match prim {
        Primaries::Srgb => "srgb".to_owned(),
        Primaries::DisplayP3 => "display-p3".to_owned(),
        Primaries::Rec2020 => "rec2020".to_owned(),
        Primaries::AdobeRgb => "adobe-rgb".to_owned(),
        Primaries::ProPhotoRgb => "prophoto-rgb".to_owned(),
        Primaries::Xyz => "xyz".to_owned(),
        Primaries::Unspecified => "unspecified".to_owned(),
        Primaries::Custom(code) => format!("custom-{code}"),
    }
}

fn color_space_label(cs: ExportColorSpace, spec: &ImageSpec, budget: &ResourceBudget) -> String {
    match cs {
        ExportColorSpace::Source => {
            if let Some(ref icc) = spec.color.icc_profile
                && let Ok(summary) = inspect_icc_profile(icc, budget)
            {
                return summary
                    .primaries
                    .map_or_else(|| "icc-custom".to_owned(), primaries_label);
            }
            primaries_label(spec.color.primaries)
        }
        other => other.as_str().to_owned(),
    }
}

/// Resolve the effective `(primaries, transfer)` for an UltraHDR export input,
/// checking any embedded `icc_profile` first (since decoders such as JPEG
/// attach `icc_profile` while leaving `ColorInfo::primaries` at `Srgb`) and
/// failing closed on unrecognized primaries or unexpected ICC transfer curves.
fn resolve_ultrahdr_color(
    spec: &ImageSpec,
    expected_icc_transfer: TransferFn,
    branch_id: &str,
    budget: &ResourceBudget,
) -> AgentResult<(Primaries, TransferFn)> {
    if let Some(ref icc) = spec.color.icc_profile {
        let summary = inspect_icc_profile(icc, budget).map_err(AgentError::from)?;
        let Some(prim @ (Primaries::Srgb | Primaries::DisplayP3 | Primaries::Rec2020)) =
            summary.primaries
        else {
            return Err(AgentError::unsupported(
                format!(
                    "UltraHDR export branch `{branch_id}` has an embedded ICC profile with unsupported or unrecognized primaries ({:?})",
                    summary.primaries
                ),
                Some(
                    "Use an sRGB, Display P3, or Rec.2020 ICC profile for UltraHDR export."
                        .to_owned(),
                ),
            ));
        };
        if summary.transfer != Some(expected_icc_transfer) {
            return Err(AgentError::unsupported(
                format!(
                    "UltraHDR export branch `{branch_id}` requires an embedded ICC profile with {expected_icc_transfer:?} transfer, got {:?}",
                    summary.transfer
                ),
                Some("Convert the source to an sRGB-transfer SDR base (or linear HDR) before UltraHDR export.".to_owned()),
            ));
        }
        return Ok((prim, expected_icc_transfer));
    }
    let prim = if spec.color.primaries == Primaries::Unspecified {
        Primaries::Srgb
    } else {
        spec.color.primaries
    };
    Ok((prim, spec.color.transfer))
}

fn check_ultrahdr_branch_eligibility(
    branch: &ResolvedExportBranch,
    src_img: &DecodedImage,
    has_source_gain_map: bool,
    budget: &ResourceBudget,
) -> AgentResult<()> {
    if branch.from == "source" && has_source_gain_map {
        let (prim, _) =
            resolve_ultrahdr_color(&src_img.spec, TransferFn::Srgb, &branch.id, budget)?;
        if d65_rgb_to_xyz(prim).is_none() {
            return Err(AgentError::unsupported(
                format!(
                    "unsupported UltraHDR source primaries {prim:?} for branch `{}`",
                    branch.id
                ),
                Some("Use sRGB, Display P3, or Rec.2020 inputs for UltraHDR export.".to_owned()),
            ));
        }
        return Ok(());
    }
    if matches!(
        src_img.spec.format.sample_type,
        SampleType::F16 | SampleType::F32
    ) && src_img.spec.color.transfer == TransferFn::Linear
    {
        let (prim, _) =
            resolve_ultrahdr_color(&src_img.spec, TransferFn::Linear, &branch.id, budget)?;
        if d65_rgb_to_xyz(prim).is_none() {
            return Err(AgentError::unsupported(
                format!(
                    "unsupported linear HDR primaries {prim:?} for UltraHDR branch `{}`",
                    branch.id
                ),
                Some(
                    "Use sRGB, Display P3, or Rec.2020 linear HDR inputs for UltraHDR export."
                        .to_owned(),
                ),
            ));
        }
        return Ok(());
    }
    Err(AgentError::unsupported(
        format!(
            "UltraHDR export branch `{}` requires a linear HDR (F16/F32) input or an existing gain map on `source`",
            branch.id
        ),
        Some(
            "Supply an OpenEXR/HDR linear input, an UltraHDR JPEG/AVIF/JXL source (with `from: \"source\"`), or choose `srgb`/`display-p3`."
                .to_owned(),
        ),
    ))
}

/// Execute all resolved export branches from already-decoded DAG node outputs,
/// reusing one cached resized buffer at a time (bounded peak RAM) and returning
/// `(manifest, first_output_spec)`.
pub(crate) fn execute_export_branches(
    input: ExportRunInput<'_>,
    ctx: &AgentContext,
) -> AgentResult<(ExportManifest, ImageSpec)> {
    let budget = ctx.budget();
    if input.branches.is_empty() {
        return Err(AgentError::internal("execute_export_branches called empty"));
    }

    // Pre-validate dimensions and UltraHDR eligibility across every branch
    // before encoding/writing so a rejected later branch leaves no partial
    // SDR artifacts on disk.
    for branch in input.branches {
        let src_img = input.images.get(&branch.from).ok_or_else(|| {
            AgentError::internal(format!("missing DAG output image for `{}`", branch.from))
        })?;
        budget
            .check_dimensions(branch.width, branch.height)
            .map_err(AgentError::from)?;
        if branch.color_space.is_ultra_hdr() {
            check_ultrahdr_branch_eligibility(
                branch,
                src_img,
                input.source_meta.gain_map.is_some(),
                budget,
            )?;
        }
    }

    // Destination parent directories are created lazily right before writing
    // each encoded artifact so rejected branches leave no empty directories.
    let mut created_dirs: BTreeSet<PathBuf> = BTreeSet::new();

    // Single-slot cache keyed by (from, width, height) so consecutive branches
    // sharing a responsive width reuse the resize without retaining all widths.
    type ResizeCacheEntry = ((String, u32, u32), Vec<[f32; 4]>);
    let mut cached_resize: Option<ResizeCacheEntry> = None;
    let mut cached_gm: Option<(DecodedImage, GainMapParams)> = None;
    let mut cached_reconstructed_hdr: Option<DecodedImage> = None;

    let mut outputs = Vec::with_capacity(input.branches.len());
    let mut total_bytes = 0u64;
    let mut first_spec: Option<ImageSpec> = None;

    for branch in input.branches {
        check_wall_timeout(input.started, budget)?;
        let src_img = input.images.get(&branch.from).ok_or_else(|| {
            AgentError::internal(format!("missing DAG output image for `{}`", branch.from))
        })?;
        budget
            .check_dimensions(branch.width, branch.height)
            .map_err(AgentError::from)?;

        let (mut ready, branch_gm) = if branch.color_space.is_ultra_hdr() {
            let target_prim = if branch.color_space == ExportColorSpace::UltraHdrP3 {
                Primaries::DisplayP3
            } else {
                Primaries::Srgb
            };
            if branch.from == "source"
                && let Some(ref src_gm) = input.source_meta.gain_map
            {
                let params = match cached_gm.as_ref() {
                    Some((_, p)) => *p,
                    None => resolve_gain_map_params(src_gm, budget).map_err(AgentError::from)?,
                };
                let (src_prim, src_transfer) =
                    resolve_ultrahdr_color(&src_img.spec, TransferFn::Srgb, &branch.id, budget)?;
                if src_prim == target_prim
                    && params.use_base_color_space
                    && matches!(src_transfer, TransferFn::Srgb | TransferFn::Unspecified)
                {
                    let key = (branch.from.clone(), branch.width, branch.height);
                    if cached_resize.as_ref().is_none_or(|(k, _)| *k != key) {
                        drop(cached_resize.take());
                        let rgba =
                            build_resized_rgba(src_img, branch.width, branch.height, budget)?;
                        cached_resize = Some((key, rgba));
                    }
                    let rgba = match cached_resize.as_ref() {
                        Some((_, v)) => v.as_slice(),
                        None => return Err(AgentError::internal("resize cache missing")),
                    };
                    let (_, color) = target_sdr_color_info(
                        target_prim,
                        AlphaMode::Opaque,
                        branch.embed_icc,
                        budget,
                    )?;
                    let mut spec = ImageSpec::new(branch.width, branch.height, PixelFormat::RGB8)
                        .map_err(AgentError::from)?;
                    spec.color = color;
                    let base =
                        DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), rgba)
                            .map_err(AgentError::from)?;
                    let gm = if (branch.width, branch.height)
                        == (src_img.spec.width, src_img.spec.height)
                        && gain_map_matches_format(src_gm, branch.format)
                    {
                        src_gm.clone()
                    } else {
                        if cached_gm.is_none() {
                            let dec =
                                decode_gain_map_image(src_gm, budget).map_err(AgentError::from)?;
                            cached_gm = Some((dec, params));
                        }
                        let (gm_img, gm_params) = match cached_gm.as_ref() {
                            Some(pair) => pair,
                            None => return Err(AgentError::internal("gain map cache missing")),
                        };
                        let scaled_gm = resize_gain_map_image(
                            gm_img,
                            (src_img.spec.width, src_img.spec.height),
                            (branch.width, branch.height),
                            budget,
                        )?;
                        encode_gain_map_for_format(&scaled_gm, gm_params, branch.format, budget)?
                    };
                    (base, Some(gm))
                } else {
                    if cached_reconstructed_hdr.is_none() {
                        let mut rec = if src_img.spec.color.icc_profile.is_some()
                            && !matches!(
                                src_img.spec.color.transfer,
                                TransferFn::Srgb | TransferFn::Unspecified
                            ) {
                            let mut patched = src_img.clone();
                            patched.spec.color.transfer = src_transfer;
                            reconstruct_hdr(&patched, params.alternate_hdr_headroom, budget)
                        } else {
                            reconstruct_hdr(src_img, params.alternate_hdr_headroom, budget)
                        }
                        .map_err(AgentError::from)?;
                        // `reconstruct_hdr` copies `base.spec.color.primaries`
                        // without consulting `icc_profile`; propagate the
                        // ICC-resolved primaries for accurate gamut conversion.
                        rec.spec.color.primaries = src_prim;
                        rec.spec.color.icc_profile = None;
                        cached_reconstructed_hdr = Some(rec);
                    }
                    let hdr = match cached_reconstructed_hdr.as_ref() {
                        Some(h) => h,
                        None => return Err(AgentError::internal("HDR cache missing")),
                    };
                    let (base, gm) = build_ultrahdr_from_linear(
                        hdr,
                        branch,
                        target_prim,
                        branch.multichannel_gain_map,
                        budget,
                    )?;
                    (base, Some(gm))
                }
            } else if matches!(
                src_img.spec.format.sample_type,
                SampleType::F16 | SampleType::F32
            ) && src_img.spec.color.transfer == TransferFn::Linear
            {
                let (base, gm) = build_ultrahdr_from_linear(
                    src_img,
                    branch,
                    target_prim,
                    branch.multichannel_gain_map,
                    budget,
                )?;
                (base, Some(gm))
            } else {
                return Err(AgentError::unsupported(
                    format!(
                        "UltraHDR export branch `{}` requires a linear HDR (F16/F32) input or an existing gain map on `source`",
                        branch.id
                    ),
                    Some(
                        "Supply an OpenEXR/HDR linear input, an UltraHDR JPEG/AVIF/JXL source (with `from: \"source\"`), or choose `srgb`/`display-p3`."
                            .to_owned(),
                    ),
                ));
            }
        } else if branch.color_space == ExportColorSpace::Source
            && (branch.width, branch.height) == (src_img.spec.width, src_img.spec.height)
        {
            let mut img = adapt_for_encode(src_img, branch.format, budget)?;
            if branch.embed_icc == Some(false) {
                img.spec.color.icc_profile = None;
            }
            (img, None)
        } else {
            let key = (branch.from.clone(), branch.width, branch.height);
            if cached_resize.as_ref().is_none_or(|(k, _)| *k != key) {
                drop(cached_resize.take());
                let rgba = build_resized_rgba(src_img, branch.width, branch.height, budget)?;
                cached_resize = Some((key, rgba));
            }
            let base_rgba = match cached_resize.as_ref() {
                Some((_, v)) => v.as_slice(),
                None => return Err(AgentError::internal("resize cache missing")),
            };

            let has_alpha = src_img.spec.format.layout.has_alpha();
            let alpha_mode = if has_alpha {
                src_img.spec.color.alpha
            } else {
                AlphaMode::Opaque
            };
            let (pixels_owned, target_color) = match branch.color_space {
                ExportColorSpace::Source => {
                    let mut c = src_img.spec.color.clone();
                    if branch.embed_icc == Some(false) {
                        c.icc_profile = None;
                    }
                    (None, c)
                }
                ExportColorSpace::Srgb | ExportColorSpace::DisplayP3 => {
                    let target_prim = if branch.color_space == ExportColorSpace::DisplayP3 {
                        Primaries::DisplayP3
                    } else {
                        Primaries::Srgb
                    };
                    let (dst_prof, dst_color) =
                        target_sdr_color_info(target_prim, alpha_mode, branch.embed_icc, budget)?;
                    let src_prof = ColorProfile::from_color_info(&src_img.spec.color, budget)
                        .map_err(AgentError::from)?;
                    if src_prof.is_equivalent_to(&dst_prof) {
                        (None, dst_color)
                    } else {
                        let xform = ColorTransform::new(&src_prof, &dst_prof, budget)
                            .map_err(AgentError::from)?;
                        budget
                            .check_alloc_bytes((base_rgba.len() as u64).saturating_mul(32))
                            .map_err(AgentError::from)?;
                        let mut buf = base_rgba.to_vec();
                        if src_img.spec.color.transfer == TransferFn::Linear
                            && matches!(
                                src_img.spec.format.sample_type,
                                SampleType::F16 | SampleType::F32
                            )
                            && buf.iter().any(|p| p[0] > 1.0 || p[1] > 1.0 || p[2] > 1.0)
                        {
                            apply_tone_map_rgba_f32(
                                branch.width,
                                branch.height,
                                &mut buf,
                                ToneMapParams {
                                    curve: ToneMapCurve::Reinhard,
                                    ..ToneMapParams::default()
                                },
                            )
                            .map_err(AgentError::from)?;
                        }
                        xform
                            .apply_rgba_f32_in_place(&mut buf, alpha_mode)
                            .map_err(AgentError::from)?;
                        (Some(buf), dst_color)
                    }
                }
                ExportColorSpace::UltraHdr | ExportColorSpace::UltraHdrP3 => {
                    return Err(AgentError::internal("handled in UltraHDR branch"));
                }
            };

            let px_ref = pixels_owned.as_deref().unwrap_or(base_rgba);
            let enc_policy = branch.format.as_descriptor().encode_policy;
            let preferred = if branch.color_space == ExportColorSpace::Source {
                src_img.spec.format
            } else if has_alpha {
                PixelFormat::RGBA8
            } else {
                PixelFormat::RGB8
            };
            let target_pf = if enc_policy.accepts(preferred) {
                preferred
            } else {
                enc_policy.fallback_format(preferred)
            };
            let mut spec =
                ImageSpec::new(branch.width, branch.height, target_pf).map_err(AgentError::from)?;
            spec.color = ColorInfo {
                alpha: if target_pf.layout.has_alpha() && has_alpha {
                    alpha_mode
                } else {
                    AlphaMode::Opaque
                },
                ..target_color
            };
            let img = DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), px_ref)
                .map_err(AgentError::from)?;
            (img, None)
        };

        // Carry source EXIF and orientation so `encode_slice_with_policy`
        // preserves or redacts them uniformly per `MetadataPolicy`.
        ready.spec.exif = input.source_meta.exif.clone();
        ready.spec.orientation = input.source_meta.orientation;
        ready.spec.has_gain_map = branch_gm.is_some();

        let core_policy = branch.metadata_policy.into_core();
        let encoded = encode_slice_with_policy(
            &ready.spec,
            &ready.data,
            branch_gm.as_ref(),
            None,
            branch.format,
            core_policy,
            budget,
        )
        .map_err(AgentError::from)?;

        let sha256 = sha256_bytes(&encoded);
        let bytes = encoded.len();
        total_bytes = total_bytes.saturating_add(bytes as u64);

        if let Some(ref out_p) = branch.path {
            if let Some(parent) = out_p.parent()
                && !parent.as_os_str().is_empty()
                && created_dirs.insert(parent.to_path_buf())
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    AgentError::io(
                        format!(
                            "failed to create export directory `{}`: {e}",
                            parent.display()
                        ),
                        false,
                    )
                })?;
            }
            std::fs::write(out_p, &encoded).map_err(|e| {
                AgentError::io(format!("failed to write `{}`: {e}", out_p.display()), false)
            })?;
        }

        let keeps_color = core_policy.keeps_icc_cicp();
        let cicp = if keeps_color {
            ready.spec.color.cicp.map(ProbeCicp::from)
        } else {
            None
        };
        let icc_bytes = if keeps_color {
            ready.spec.color.icc_profile.as_ref().map(|b| b.len())
        } else {
            None
        };
        let cs_label = color_space_label(branch.color_space, &src_img.spec, budget);

        if first_spec.is_none() {
            first_spec = Some(
                apply_metadata_policy(&ready.spec, core_policy, budget)
                    .map_err(AgentError::from)?,
            );
        }

        outputs.push(ExportManifestEntry {
            id: branch.id.clone(),
            from: branch.from.clone(),
            path: branch.path.as_ref().map(|p| p.display().to_string()),
            name: branch.name.clone(),
            format: branch.format.id().to_owned(),
            mime_type: branch.format.as_descriptor().mime_type.to_owned(),
            width: branch.width,
            height: branch.height,
            bytes,
            sha256,
            color_space: cs_label,
            has_gain_map: branch_gm.is_some(),
            metadata_policy: branch.metadata_policy.as_str().to_owned(),
            cicp,
            icc_bytes,
        });
    }

    let spec0 = first_spec.ok_or_else(|| AgentError::internal("no export branch executed"))?;
    Ok((
        ExportManifest {
            schema_version: EXPORT_MANIFEST_SCHEMA_VERSION.to_owned(),
            content_hash: input.content_hash.to_owned(),
            input_path: input.input_path.map(|p| p.display().to_string()),
            input_width: input.input_width,
            input_height: input.input_height,
            decode_count: 1,
            total_bytes,
            outputs,
        },
        spec0,
    ))
}
