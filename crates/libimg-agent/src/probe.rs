use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use libimg_codec::{
    ContainerKind, ExifGps, ExifSummary, GainMapParams, JpegScale, JpegScaledDecodeOptions,
    MetadataProbeOptions, PREFLIGHT_HEADER_WINDOW, PreflightReport, XmpSummary,
    check_container_prefix_preflight, is_avif_brand, probe_container_metadata,
    probe_container_metadata_bytes,
};
use libimg_core::{
    BudgetKind, Cicp, CodecInfo, DecodeCapabilities, ImgError, Orientation, Primaries,
    ResourceBudget, SeekTier, TransferFn,
};
use libimg_io::{ByteSource, FileSource, MeteredSource, SliceSource};
use libimg_ops::{
    CullOptions, CullTelemetry, IccSummary, MAX_CLUSTER_HASHES, compute_cull_telemetry,
    hamming_distance, inspect_icc_profile,
};
use libimg_raw::{
    CameraRawMetadata, DngMetadata, RawPreviewEntry, RawPreviewKind, extract_raw_preview_entry,
    list_raw_previews, looks_like_camera_raw, looks_like_dng, may_be_camera_raw_prefix,
    preflight_camera_raw_source, preflight_dng_source, sniff_camera_raw,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::AgentContext;
use crate::error::{AgentError, AgentResult};

/// Canonical schema version for [`AgentProbeRecord`] NDJSON lines.
pub const AGENT_PROBE_SCHEMA_VERSION: &str = "libimg.probe@v1";
/// Default target long edge (px) when choosing an embedded preview or JPEG DCT shrink scale.
pub const DEFAULT_CULL_TARGET_EDGE: u32 = 256;
/// Default pixel cap (`4 MiPx`) for decoding non-RAW raster proxies during `--agent` cull probing.
pub const DEFAULT_MAX_CULL_DECODE_PIXELS: u64 = 4_194_304;
/// Default maximum 64-bit `pHash` Hamming distance for burst clustering.
pub const DEFAULT_BURST_MAX_HAMMING: u32 = 10;
/// Default maximum capture-time gap (seconds) between frames in a burst cluster.
pub const DEFAULT_BURST_MAX_GAP_S: f64 = 5.0;
/// Default minimum EV span (stops) within a burst cluster to flag an exposure bracket.
pub const DEFAULT_BRACKET_MIN_EV_SPAN: f64 = 0.3;
/// Maximum extra metadata bytes read beyond [`PREFLIGHT_HEADER_WINDOW`] when
/// following seekable camera RAW IFD/SubIFD pointers (e.g. Sony `.ARW` SubIFD
/// `0x014a` past 64 KiB), always clamped to remaining `budget.max_bytes_read`.
pub const RAW_PROBE_EXTRA_READ_CAP: u64 = 256 * 1024;

/// Optional metadata extensions requested for [`probe_source_with_options`].
///
/// When all fields are `false` (default), non-seekable and non-RAW probing stays
/// strictly within the `<= 64 KiB` [`PREFLIGHT_HEADER_WINDOW`]; seekable RAW
/// candidates whose SubIFD/metadata extends past 64 KiB may issue bounded
/// metadata-only range reads up to [`RAW_PROBE_EXTRA_READ_CAP`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct ProbeOptions {
    /// Extract structured EXIF capture metadata.
    #[serde(default)]
    pub exif: bool,
    /// Extract ICC profile summary (description, primaries, transfer) and CICP.
    #[serde(default)]
    pub icc: bool,
    /// Extract XMP summary (`Rating`, `Label`, `dc:subject`, `lr:hierarchicalSubject`, `crs:`, `hdrgm:`).
    #[serde(default)]
    pub xmp: bool,
    /// List embedded RAW/DNG/TIFF preview byte spans via `list_raw_previews`.
    #[serde(default)]
    pub previews: bool,
}

impl ProbeOptions {
    /// Returns `true` when any optional metadata or preview section is requested.
    #[inline]
    pub const fn any(self) -> bool {
        self.exif || self.icc || self.xmp || self.previews
    }
}

/// JSON-schema-derivable ITU-T H.273 CICP descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeCicp {
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range: bool,
}

impl From<Cicp> for ProbeCicp {
    fn from(c: Cicp) -> Self {
        Self {
            color_primaries: c.color_primaries,
            transfer_characteristics: c.transfer_characteristics,
            matrix_coefficients: c.matrix_coefficients,
            full_range: c.full_range,
        }
    }
}

/// JSON-schema-derivable EXIF GPS coordinate summary.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeGps {
    pub latitude: f64,
    pub longitude: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub altitude_m: Option<f64>,
}

impl From<ExifGps> for ProbeGps {
    fn from(g: ExifGps) -> Self {
        Self {
            latitude: g.latitude,
            longitude: g.longitude,
            altitude_m: g.altitude_m,
        }
    }
}

/// JSON-schema-derivable EXIF capture metadata summary.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeExif {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub make: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_make: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial_number: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_serial_number: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iso: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shutter_speed_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_time: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aperture_f_number: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_bias_ev: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal_length_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_time: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subsec_time: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_time: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gps: Option<ProbeGps>,
    /// EXIF display orientation (`1..=8`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<u16>,
}

impl From<ExifSummary> for ProbeExif {
    fn from(e: ExifSummary) -> Self {
        Self {
            make: e.make,
            model: e.model,
            lens_make: e.lens_make,
            lens_model: e.lens_model,
            serial_number: e.serial_number,
            lens_serial_number: e.lens_serial_number,
            iso: e.iso,
            shutter_speed_s: e.shutter_speed_s,
            exposure_time: e.exposure_time,
            aperture_f_number: e.aperture_f_number,
            exposure_bias_ev: e.exposure_bias_ev,
            focal_length_mm: e.focal_length_mm,
            capture_time: e.capture_time,
            subsec_time: e.subsec_time,
            offset_time: e.offset_time,
            gps: e.gps.map(ProbeGps::from),
            orientation: e.orientation.map(|o| o as u16),
        }
    }
}

/// JSON-schema-derivable ICC profile and CICP color summary.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeIcc {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub byte_len: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_space: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primaries: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cicp: Option<ProbeCicp>,
}

impl From<IccSummary> for ProbeIcc {
    fn from(s: IccSummary) -> Self {
        Self {
            byte_len: s.byte_len,
            version: s.version,
            description: s.description,
            color_space: s.color_space,
            primaries: s.primaries.map(primaries_str),
            transfer: s.transfer.map(transfer_str),
            cicp: s.cicp.map(ProbeCicp::from),
        }
    }
}

/// Compact summary of Adobe `hdrgm:` gain-map XMP parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeHdrgm {
    pub is_multichannel: bool,
    pub use_base_color_space: bool,
    pub base_hdr_headroom: f32,
    pub alternate_hdr_headroom: f32,
    pub gain_map_min: [f32; 3],
    pub gain_map_max: [f32; 3],
    pub gamma: [f32; 3],
    pub base_offset: [f32; 3],
    pub alternate_offset: [f32; 3],
    pub negate_log_boost: bool,
}

impl From<GainMapParams> for ProbeHdrgm {
    fn from(p: GainMapParams) -> Self {
        Self {
            is_multichannel: p.is_multichannel,
            use_base_color_space: p.use_base_color_space,
            base_hdr_headroom: p.base_hdr_headroom,
            alternate_hdr_headroom: p.alternate_hdr_headroom,
            gain_map_min: [
                p.channels[0].gain_map_min,
                p.channels[1].gain_map_min,
                p.channels[2].gain_map_min,
            ],
            gain_map_max: [
                p.channels[0].gain_map_max,
                p.channels[1].gain_map_max,
                p.channels[2].gain_map_max,
            ],
            gamma: [
                p.channels[0].gamma,
                p.channels[1].gamma,
                p.channels[2].gamma,
            ],
            base_offset: [
                p.channels[0].base_offset,
                p.channels[1].base_offset,
                p.channels[2].base_offset,
            ],
            alternate_offset: [
                p.channels[0].alternate_offset,
                p.channels[1].alternate_offset,
                p.channels[2].alternate_offset,
            ],
            negate_log_boost: p.negate_log_boost,
        }
    }
}

/// JSON-schema-derivable XMP metadata summary.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeXmp {
    pub byte_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rating: Option<i8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub urgency: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub creators: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rights: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subjects: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hierarchical_subjects: Vec<String>,
    /// Non-default `crs:` Camera Raw Settings fields (null/empty entries omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crs: Option<BTreeMap<String, Value>>,
    /// Adobe `hdrgm:` gain-map parameters when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdrgm: Option<ProbeHdrgm>,
}

impl From<XmpSummary> for ProbeXmp {
    fn from(x: XmpSummary) -> Self {
        let crs = x.crs.and_then(|c| {
            let Value::Object(map) = serde_json::to_value(c).ok()? else {
                return None;
            };
            let mut compact = BTreeMap::new();
            for (k, v) in map {
                let keep = match &v {
                    Value::Null => false,
                    Value::Array(a) => !a.is_empty(),
                    _ => true,
                };
                if keep {
                    compact.insert(k, v);
                }
            }
            (!compact.is_empty()).then_some(compact)
        });
        Self {
            byte_len: x.byte_len,
            rating: x.rating,
            label: x.label,
            urgency: x.urgency,
            title: x.title,
            description: x.description,
            creators: x.creators,
            rights: x.rights,
            subjects: x.subjects,
            hierarchical_subjects: x.hierarchical_subjects,
            crs,
            hdrgm: x.hdrgm.map(ProbeHdrgm::from),
        }
    }
}

/// JSON-schema-derivable embedded RAW/DNG/TIFF preview byte span.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProbePreviewSpan {
    pub container: String,
    pub kind: String,
    pub offset: u64,
    pub byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<u16>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub soi_byte_fixup: bool,
}

impl From<RawPreviewEntry> for ProbePreviewSpan {
    fn from(e: RawPreviewEntry) -> Self {
        let container = serde_json::to_value(e.container)
            .ok()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_else(|| format!("{:?}", e.container).to_ascii_lowercase());
        let kind = match e.kind {
            RawPreviewKind::Jpeg => "jpeg",
            RawPreviewKind::Rgb8 => "rgb8",
        }
        .to_owned();
        Self {
            container,
            kind,
            offset: e.offset,
            byte_len: e.byte_len,
            width: e.width,
            height: e.height,
            orientation: e.orientation.map(|o| o as u16),
            soi_byte_fixup: e.soi_byte_fixup,
        }
    }
}

/// Streaming-trap or bitstream-access diagnostic emitted during zero-pixel [`probe_source`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct StreamingTrap {
    pub severity: String,
    pub kind: String,
    pub message: String,
    pub estimated_overhead_bytes: Option<u64>,
    pub remediation: Option<String>,
}

/// Zero-pixel header inspection report (`<= 64 KiB` initial header read, plus
/// up to [`RAW_PROBE_EXTRA_READ_CAP`] of bounded metadata-only range reads for
/// seekable camera RAW candidates with SubIFDs past 64 KiB).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeReport {
    pub container: String,
    pub format_id: Option<String>,
    /// Canonical vendor camera RAW sub-format (e.g. `"arw"`, `"cr2"`, `"nef"`)
    /// when `format_id` is `"raw"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_format: Option<String>,
    pub mime_type: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// Optional validated RAW/DNG default crop rectangle `[x, y, width, height]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_crop: Option<[u32; 4]>,
    pub estimated_live_bytes: u64,
    pub frames: u32,
    pub progressive_scans: u32,
    pub metadata_bytes: u64,
    pub chunks_or_boxes_inspected: u64,
    pub capabilities: ProbeCapabilities,
    pub camera_profile_id: Option<String>,
    pub source_len: Option<u64>,
    pub bytes_read: u64,
    pub range_requests: u64,
    pub header_complete: bool,
    pub streaming_traps: Vec<StreamingTrap>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exif: Option<ProbeExif>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icc: Option<ProbeIcc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xmp: Option<ProbeXmp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previews: Option<Vec<ProbePreviewSpan>>,
}

/// JSON-schema-derivable projection of [`DecodeCapabilities`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeCapabilities {
    pub seek_tier: String,
    pub tile_grid: Option<(u32, u32)>,
    pub tile_shape: Option<(u32, u32)>,
    pub supports_roi: bool,
    pub supports_streaming: bool,
    pub max_bit_depth: u8,
    pub subband_parallelism: u16,
    pub shrink_scales: u8,
    pub sparse_zero_tiles: bool,
    pub early_abort_scanline: bool,
    pub min_working_set_bytes: u64,
}

impl From<DecodeCapabilities> for ProbeCapabilities {
    fn from(caps: DecodeCapabilities) -> Self {
        let seek_tier = crate::schema::seek_tier_str(caps.seek_tier).to_owned();
        Self {
            seek_tier,
            tile_grid: caps.tile_grid,
            tile_shape: caps.tile_shape,
            supports_roi: caps.supports_roi,
            supports_streaming: caps.supports_streaming,
            max_bit_depth: caps.max_bit_depth,
            subband_parallelism: caps.subband_parallelism,
            shrink_scales: caps.shrink_scales,
            sparse_zero_tiles: caps.sparse_zero_tiles,
            early_abort_scanline: caps.early_abort_scanline,
            min_working_set_bytes: caps.min_working_set_bytes,
        }
    }
}

/// Internal result combining typed `PreflightReport`, `DecodeCapabilities`, and `ProbeReport`.
#[derive(Debug, Clone)]
pub(crate) struct DetailedProbe {
    pub report: ProbeReport,
    pub preflight: PreflightReport,
    pub capabilities: DecodeCapabilities,
    pub preflight_violation: Option<AgentError>,
    pub is_raw_or_dng: bool,
}

/// Zero-pixel probe of a local file path, reading at most `64 KiB`
/// (`PREFLIGHT_HEADER_WINDOW`) plus up to [`RAW_PROBE_EXTRA_READ_CAP`] of
/// bounded metadata-only range reads for seekable camera RAW candidates.
pub fn probe_path(path: &Path, ctx: &AgentContext) -> AgentResult<ProbeReport> {
    let source = FileSource::open(path).map_err(|e| {
        AgentError::io(
            format!("failed to open `{}` for probe: {e}", path.display()),
            false,
        )
    })?;
    probe_source(&source, ctx)
}

/// Zero-pixel probe of a byte slice, inspecting at most `64 KiB`
/// (`PREFLIGHT_HEADER_WINDOW`) plus up to [`RAW_PROBE_EXTRA_READ_CAP`] of
/// bounded metadata-only range reads for camera RAW candidates.
pub fn probe_bytes(bytes: &[u8], ctx: &AgentContext) -> AgentResult<ProbeReport> {
    let source = SliceSource::new(bytes);
    probe_source(&source, ctx)
}

/// Zero-pixel probe of any [`ByteSource`] via [`MeteredSource`], reading at most
/// `64 KiB` (`PREFLIGHT_HEADER_WINDOW`, clamped to `budget.max_bytes_read`),
/// plus up to [`RAW_PROBE_EXTRA_READ_CAP`] of bounded metadata-only range reads
/// (also clamped to `budget.max_bytes_read`) when a seekable camera RAW
/// candidate references IFD/SubIFD metadata past 64 KiB.
pub fn probe_source<S: ByteSource + ?Sized>(
    source: &S,
    ctx: &AgentContext,
) -> AgentResult<ProbeReport> {
    probe_source_detailed(source, ctx, false).map(|d| d.report)
}

/// Zero-pixel probe of a local file path with optional EXIF/ICC/XMP/preview extraction.
pub fn probe_path_with_options(
    path: &Path,
    opts: ProbeOptions,
    ctx: &AgentContext,
) -> AgentResult<ProbeReport> {
    let source = FileSource::open(path).map_err(|e| {
        AgentError::io(
            format!("failed to open `{}` for probe: {e}", path.display()),
            false,
        )
    })?;
    probe_source_with_options(&source, opts, ctx)
}

/// Zero-pixel probe of a byte slice with optional EXIF/ICC/XMP/preview extraction.
pub fn probe_bytes_with_options(
    bytes: &[u8],
    opts: ProbeOptions,
    ctx: &AgentContext,
) -> AgentResult<ProbeReport> {
    let source = SliceSource::new(bytes);
    probe_source_with_options(&source, opts, ctx)
}

/// Zero-pixel probe of any [`ByteSource`] with optional EXIF/ICC/XMP/preview extraction.
///
/// When `opts` has no flags enabled, delegates directly to [`probe_source`].
/// When any flag is enabled, `budget.max_bytes_read` is
/// enforced strictly against actual bytes read via [`MeteredSource`] so large
/// RAW/TIFF files can be inspected without reading pixel strips or mosaics.
pub fn probe_source_with_options<S: ByteSource + ?Sized>(
    source: &S,
    opts: ProbeOptions,
    ctx: &AgentContext,
) -> AgentResult<ProbeReport> {
    if !opts.any() {
        return probe_source(source, ctx);
    }
    let (detailed, _raw_previews, _metered) =
        probe_source_extended(source, opts, ctx, false, false)?;
    Ok(detailed.report)
}

/// Probe allowing inspection of header violations for `dry_run()` budget diagnostics.
pub(crate) fn probe_source_detailed<S: ByteSource + ?Sized>(
    source: &S,
    ctx: &AgentContext,
    inspect_budget_failures: bool,
) -> AgentResult<DetailedProbe> {
    let (detailed, _, _) = probe_source_extended(
        source,
        ProbeOptions::default(),
        ctx,
        inspect_budget_failures,
        !inspect_budget_failures,
    )?;
    Ok(detailed)
}

fn probe_source_extended<'a, S: ByteSource + ?Sized>(
    source: &'a S,
    opts: ProbeOptions,
    ctx: &AgentContext,
    inspect_budget_failures: bool,
    check_total_len: bool,
) -> AgentResult<(
    DetailedProbe,
    Vec<RawPreviewEntry>,
    MeteredSource<BorrowSource<'a, S>>,
)> {
    let budget = ctx.budget();
    budget.validate().map_err(AgentError::from)?;

    let source_len = source.len();
    if let Some(total) = source_len {
        if total == 0 {
            return Err(ImgError::malformed("empty byte source", Some(0)).into());
        }
        if check_total_len {
            budget.check_bytes_read(total).map_err(AgentError::from)?;
        }
    }

    let metered = MeteredSource::with_budget(BorrowSource(source), budget.clone());
    let window_cap = usize::try_from(budget.max_bytes_read.min(PREFLIGHT_HEADER_WINDOW as u64))
        .unwrap_or(PREFLIGHT_HEADER_WINDOW);
    let to_read = source_len.map_or(window_cap, |n| {
        usize::try_from(n).unwrap_or(window_cap).min(window_cap)
    });

    let mut head = vec![0u8; to_read];
    let mut filled = 0usize;
    while filled < head.len() {
        let n = metered
            .read_at(filled as u64, &mut head[filled..])
            .map_err(AgentError::from)?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    head.truncate(filled);

    let is_complete =
        filled < window_cap || source_len.is_some_and(|total| (filled as u64) >= total);
    let io_snap = metered.meter().snapshot();

    let mut preflight_violation: Option<AgentError> = None;
    let mut preflight = match check_container_prefix_preflight(&head, is_complete, budget) {
        Ok(report) => report,
        Err(err @ ImgError::BudgetExceeded { .. }) if inspect_budget_failures => {
            preflight_violation = Some(AgentError::from(err.clone()));
            // Re-run prefix preflight with an unconstrained inspection budget so `dry_run()` can
            // still surface analytical `peak_live_bytes` and `BudgetVerdict::Fail` remediations,
            // while still enforcing all structural cycle/malformed checks.
            let inspect_budget = unconstrained_inspect_budget(budget);
            check_container_prefix_preflight(&head, is_complete, &inspect_budget)
                .map_err(|_| AgentError::from(err))?
        }
        Err(err) => return Err(err.into()),
    };

    let mut matched_codec = resolve_codec(&head, &preflight, ctx);
    let mut is_camera_raw = preflight.container == ContainerKind::Raw
        || (preflight.container == ContainerKind::Tiff && looks_like_camera_raw(&head));
    let mut raw_metadata = if is_camera_raw {
        preflight_camera_raw_source(&SliceSource::new(&head), budget).ok()
    } else {
        None
    };
    let may_follow_raw_subifd = !is_complete
        && source.is_seekable()
        && raw_metadata.is_none()
        && (is_camera_raw
            || (preflight.container == ContainerKind::Tiff
                && !looks_like_dng(&head)
                && may_be_camera_raw_prefix(&head)));
    if may_follow_raw_subifd {
        let extra_cap = budget
            .max_bytes_read
            .saturating_sub(io_snap.bytes_read)
            .min(RAW_PROBE_EXTRA_READ_CAP);
        let cached = HeadCachedSource::new(&head, &metered, extra_cap);
        match preflight_camera_raw_source(&cached, budget) {
            Ok(meta) => raw_metadata = Some(meta),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::BytesRead,
                ..
            }) => {}
            Err(err @ ImgError::BudgetExceeded { .. }) if inspect_budget_failures => {
                preflight_violation.get_or_insert_with(|| AgentError::from(err));
                let inspect_budget = unconstrained_inspect_budget(budget);
                raw_metadata = preflight_camera_raw_source(&cached, &inspect_budget).ok();
            }
            Err(err @ ImgError::BudgetExceeded { .. }) => return Err(err.into()),
            Err(_) => {}
        }
        if let Some(ref meta) = raw_metadata {
            is_camera_raw = true;
            if let Some(raw_codec) = ctx.codecs().get("raw") {
                matched_codec = Some(raw_codec);
            }
            merge_raw_metadata_into_preflight(&mut preflight, meta);
        }
    }
    let is_dng =
        !is_camera_raw && preflight.container == ContainerKind::Tiff && looks_like_dng(&head);
    let is_raw_or_dng = is_camera_raw
        || is_dng
        || (preflight.container == ContainerKind::Isobmff && looks_like_camera_raw(&head));
    let dng_metadata = if is_dng {
        preflight_dng_source(&SliceSource::new(&head), budget).ok()
    } else {
        None
    };
    let raw_format = raw_metadata
        .as_ref()
        .map(|m| m.format)
        .or_else(|| is_camera_raw.then(|| sniff_camera_raw(&head)).flatten())
        .map(|fmt| fmt.as_str().to_owned());
    let default_crop = raw_metadata
        .as_ref()
        .and_then(|m| m.default_crop)
        .or_else(|| dng_metadata.as_ref().and_then(|m| m.default_crop));

    let capabilities = refine_capabilities(
        &preflight,
        matched_codec,
        dng_metadata.as_ref(),
        raw_metadata.as_ref(),
    );
    let camera_profile_id = dng_metadata
        .as_ref()
        .and_then(|meta| {
            if let Some(unique) = meta.unique_camera_model.as_deref()
                && let Some(cam) = ctx.cameras().lookup_unique_model(unique)
            {
                return Some(cam.id.clone());
            }
            if let (Some(make), Some(model)) = (meta.make.as_deref(), meta.model.as_deref())
                && let Some(cam) = ctx.cameras().lookup_make_model(make, model)
            {
                return Some(cam.id.clone());
            }
            None
        })
        .or_else(|| {
            raw_metadata
                .as_ref()
                .and_then(|meta| ctx.cameras().lookup_for_raw(meta).map(|c| c.id.clone()))
        });

    let streaming_traps =
        diagnose_streaming_traps(&preflight, &capabilities, source.is_seekable(), is_complete);

    let mut exif_out = None;
    let mut icc_out = None;
    let mut xmp_out = None;
    let mut previews_out = None;
    let mut raw_previews = Vec::new();

    if opts.any() {
        let meta_opts = MetadataProbeOptions {
            exif: opts.exif,
            icc: opts.icc,
            xmp: opts.xmp,
        };
        if meta_opts.any() {
            let cm = if is_complete || !source.is_seekable() {
                probe_container_metadata_bytes(&head, meta_opts, budget)
            } else {
                probe_container_metadata(&metered, meta_opts, budget)
            }
            .map_err(AgentError::from)?;
            if opts.icc {
                icc_out = build_probe_icc(&cm, budget)?;
            }
            exif_out = cm.exif.map(ProbeExif::from);
            xmp_out = cm.xmp.map(ProbeXmp::from);
        }
        if opts.previews {
            let may_have_raw_previews = is_camera_raw
                || preflight.container == ContainerKind::Tiff
                || (preflight.container == ContainerKind::Isobmff && looks_like_camera_raw(&head));
            if may_have_raw_previews {
                let listed = if is_complete || !source.is_seekable() {
                    list_raw_previews(&SliceSource::new(&head), budget)
                } else {
                    list_raw_previews(&metered, budget)
                };
                match listed {
                    Ok(entries) => {
                        previews_out = Some(
                            entries
                                .iter()
                                .copied()
                                .map(ProbePreviewSpan::from)
                                .collect(),
                        );
                        raw_previews = entries;
                    }
                    Err(err @ ImgError::BudgetExceeded { .. }) => return Err(err.into()),
                    Err(_) => {
                        previews_out = Some(Vec::new());
                    }
                }
            }
        }
    }

    let final_snap = metered.meter().snapshot();

    let report = ProbeReport {
        container: container_str(preflight.container).to_owned(),
        format_id: matched_codec.map(|c| c.id.clone()),
        raw_format,
        mime_type: matched_codec.map(|c| c.probe.mime_type.clone()),
        width: preflight.width,
        height: preflight.height,
        default_crop,
        estimated_live_bytes: preflight.estimated_live_bytes,
        frames: preflight.frames,
        progressive_scans: preflight.progressive_scans,
        metadata_bytes: preflight.metadata_bytes,
        chunks_or_boxes_inspected: preflight.chunks_or_boxes_inspected,
        capabilities: ProbeCapabilities::from(capabilities),
        camera_profile_id,
        source_len,
        bytes_read: final_snap.bytes_read,
        range_requests: final_snap.range_requests,
        header_complete: is_complete,
        streaming_traps,
        exif: exif_out,
        icc: icc_out,
        xmp: xmp_out,
        previews: previews_out,
    };

    Ok((
        DetailedProbe {
            report,
            preflight,
            capabilities,
            preflight_violation,
            is_raw_or_dng,
        },
        raw_previews,
        metered,
    ))
}

fn resolve_codec<'a>(
    head: &[u8],
    preflight: &PreflightReport,
    ctx: &'a AgentContext,
) -> Option<&'a CodecInfo> {
    if preflight.container == ContainerKind::Tiff {
        if looks_like_camera_raw(head)
            && let Some(info) = ctx.codecs().get("raw")
        {
            return Some(info);
        }
        if looks_like_dng(head)
            && let Some(info) = ctx.codecs().get("dng")
        {
            return Some(info);
        }
        if let Some(info) = ctx.codecs().get("tiff") {
            return Some(info);
        }
    }
    let container_id = match preflight.container {
        ContainerKind::Png => Some("png"),
        ContainerKind::Jpeg => Some("jpeg"),
        ContainerKind::Tiff => Some("tiff"),
        ContainerKind::Gif => Some("gif"),
        ContainerKind::Webp => Some("webp"),
        ContainerKind::OpenExr => Some("exr"),
        ContainerKind::Pnm => Some("pnm"),
        ContainerKind::Qoi => Some("qoi"),
        ContainerKind::Bmp => Some("bmp"),
        ContainerKind::Tga => Some("tga"),
        ContainerKind::Hdr => Some("hdr"),
        ContainerKind::Ico => Some("ico"),
        ContainerKind::Farbfeld => Some("farbfeld"),
        ContainerKind::Dds => Some("dds"),
        ContainerKind::Psd => Some("psd"),
        ContainerKind::Raw => Some("raw"),
        ContainerKind::Isobmff if is_avif_brand(head) => Some("avif"),
        ContainerKind::Jxl => Some("jxl"),
        ContainerKind::Isobmff | ContainerKind::Unknown => None,
    };
    if let Some(id) = container_id
        && let Some(info) = ctx.codecs().get(id)
    {
        return Some(info);
    }
    ctx.codecs().probe_bytes(head).into_iter().next()
}

fn refine_capabilities(
    preflight: &PreflightReport,
    codec: Option<&CodecInfo>,
    dng_meta: Option<&DngMetadata>,
    raw_meta: Option<&CameraRawMetadata>,
) -> DecodeCapabilities {
    let mut caps = codec.map(|c| c.capabilities).unwrap_or_default();

    if let Some(meta) = dng_meta {
        caps.max_bit_depth = meta.bit_depth.bits();
        caps.supports_roi = true;
        if meta.is_tiled {
            caps.seek_tier = SeekTier::TierATile2D;
            if let (Some(tw), Some(th)) = (meta.tile_width, meta.tile_height)
                && tw > 0
                && th > 0
            {
                caps.tile_shape = Some((tw, th));
                let cols = meta.width.div_ceil(tw);
                let rows = meta.height.div_ceil(th);
                caps = caps.with_normalized_tile_grid(cols, rows);
            }
        } else {
            caps.seek_tier = SeekTier::TierBStrip1D;
            caps.tile_grid = None;
        }
    } else if let Some(meta) = raw_meta {
        caps.max_bit_depth = meta.bit_depth.bits();
        caps.supports_streaming = false;
        caps.supports_roi = false;
        caps.seek_tier = SeekTier::TierCSequential;
        caps.min_working_set_bytes = preflight.estimated_live_bytes;
    } else if preflight.container == ContainerKind::Jpeg && preflight.progressive_scans > 0 {
        caps.seek_tier = SeekTier::TierCMinusMultiPass;
        caps.supports_streaming = false;
        caps.min_working_set_bytes = preflight.estimated_live_bytes;
    }

    caps
}

fn diagnose_streaming_traps(
    preflight: &PreflightReport,
    caps: &DecodeCapabilities,
    source_seekable: bool,
    header_complete: bool,
) -> Vec<StreamingTrap> {
    let mut traps = Vec::new();

    if preflight.container == ContainerKind::Jpeg && preflight.progressive_scans > 0 {
        traps.push(StreamingTrap {
            severity: "warning".to_owned(),
            kind: "progressive_jpeg_jcoef_floor".to_owned(),
            message: format!(
                "Progressive JPEG ({} scan(s)) buffers full-frame DCT coefficients before pixel decode",
                preflight.progressive_scans
            ),
            estimated_overhead_bytes: Some(preflight.estimated_live_bytes),
            remediation: Some(
                "Transcode to baseline DRI JPEG, tiled TIFF/COG, or PNG for constant-RAM streaming."
                    .to_owned(),
            ),
        });
    }

    if !source_seekable && caps.seek_tier.requires_seekable_source() {
        traps.push(StreamingTrap {
            severity: "warning".to_owned(),
            kind: "non_seekable_source_for_container".to_owned(),
            message: format!(
                "Container `{}` benefits from seekable random access ({:?}) but source is sequential",
                container_str(preflight.container),
                caps.seek_tier
            ),
            estimated_overhead_bytes: Some(preflight.estimated_live_bytes),
            remediation: Some(
                "Use a seekable FileSource/MemorySource or transcode to a single-pass Tier-C format."
                    .to_owned(),
            ),
        });
    }

    if !header_complete
        && preflight.width.is_none()
        && preflight.container != ContainerKind::Unknown
    {
        traps.push(StreamingTrap {
            severity: "info".to_owned(),
            kind: "header_beyond_64k_window".to_owned(),
            message: "Container header metadata (e.g., trailing IFD or late box) lies beyond the 64 KiB probe window"
                .to_owned(),
            estimated_overhead_bytes: None,
            remediation: Some(
                "Reorder IFDs/boxes before pixel data (e.g., COG IFDS_BEFORE_DATA) for 1-RTT probing."
                    .to_owned(),
            ),
        });
    }

    if preflight.frames > 1 {
        traps.push(StreamingTrap {
            severity: "info".to_owned(),
            kind: "multi_frame_container".to_owned(),
            message: format!(
                "Container reports {} frames; decode per-frame rather than buffering all frames simultaneously",
                preflight.frames
            ),
            estimated_overhead_bytes: Some(preflight.estimated_live_bytes),
            remediation: Some("Use bounded frame budgets when converting multi-frame containers.".to_owned()),
        });
    }

    if preflight.metadata_bytes > 1024 * 1024 {
        traps.push(StreamingTrap {
            severity: "warning".to_owned(),
            kind: "large_metadata_payload".to_owned(),
            message: format!(
                "Metadata payload is {} bytes (> 1 MiB)",
                preflight.metadata_bytes
            ),
            estimated_overhead_bytes: Some(preflight.metadata_bytes),
            remediation: Some(
                "Strip unused XMP/ICC/EXIF chunks when publishing web previews.".to_owned(),
            ),
        });
    }

    traps
}

const fn container_str(c: ContainerKind) -> &'static str {
    match c {
        ContainerKind::Png => "png",
        ContainerKind::Jpeg => "jpeg",
        ContainerKind::Tiff => "tiff",
        ContainerKind::Gif => "gif",
        ContainerKind::Webp => "webp",
        ContainerKind::Isobmff => "isobmff",
        ContainerKind::OpenExr => "openexr",
        ContainerKind::Jxl => "jxl",
        ContainerKind::Pnm => "pnm",
        ContainerKind::Qoi => "qoi",
        ContainerKind::Bmp => "bmp",
        ContainerKind::Tga => "tga",
        ContainerKind::Hdr => "hdr",
        ContainerKind::Ico => "ico",
        ContainerKind::Farbfeld => "farbfeld",
        ContainerKind::Dds => "dds",
        ContainerKind::Psd => "psd",
        ContainerKind::Raw => "raw",
        ContainerKind::Unknown => "unknown",
    }
}

fn unconstrained_inspect_budget(budget: &ResourceBudget) -> ResourceBudget {
    ResourceBudget {
        max_width: u32::MAX,
        max_height: u32::MAX,
        max_pixels: u64::MAX,
        max_live_bytes: u64::MAX,
        max_total_bytes: u64::MAX,
        max_bytes_read: u64::MAX,
        max_tile_count: u64::MAX,
        ..budget.clone()
    }
}

fn merge_raw_metadata_into_preflight(preflight: &mut PreflightReport, meta: &CameraRawMetadata) {
    preflight.width = Some(meta.width);
    preflight.height = Some(meta.height);
    preflight.estimated_live_bytes = preflight
        .estimated_live_bytes
        .max(meta.estimated_live_bytes);
    preflight.metadata_bytes = preflight.metadata_bytes.max(meta.metadata_bytes);
    preflight.chunks_or_boxes_inspected = preflight
        .chunks_or_boxes_inspected
        .max(u64::from(meta.chunks_inspected));
    if preflight.orientation.is_none() {
        preflight.orientation = meta.orientation.and_then(Orientation::from_exif);
    }
}

struct BorrowSource<'a, S: ?Sized>(&'a S);

impl<S: ByteSource + ?Sized> ByteSource for BorrowSource<'_, S> {
    fn len(&self) -> Option<u64> {
        self.0.len()
    }

    fn is_seekable(&self) -> bool {
        self.0.is_seekable()
    }

    fn stream_position(&self) -> Option<u64> {
        self.0.stream_position()
    }

    fn as_slice(&self) -> Option<&[u8]> {
        self.0.as_slice()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> libimg_core::ImgResult<usize> {
        self.0.read_at(offset, dst)
    }
}

/// Serves `[0, head.len())` from the already-fetched probe prefix and caps
/// additional range reads from `inner` at `extra_cap` bytes (returning EOF `0`
/// once the probe-only cap is exhausted so callers degrade cleanly).
struct HeadCachedSource<'a, S: ?Sized> {
    head: &'a [u8],
    inner: &'a S,
    extra_cap: u64,
    extra_read: AtomicU64,
}

impl<'a, S: ?Sized> HeadCachedSource<'a, S> {
    const fn new(head: &'a [u8], inner: &'a S, extra_cap: u64) -> Self {
        Self {
            head,
            inner,
            extra_cap,
            extra_read: AtomicU64::new(0),
        }
    }
}

impl<S: ByteSource + ?Sized> ByteSource for HeadCachedSource<'_, S> {
    fn len(&self) -> Option<u64> {
        self.inner.len()
    }

    fn is_seekable(&self) -> bool {
        self.inner.is_seekable()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> libimg_core::ImgResult<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if offset < self.head.len() as u64 {
            let avail = &self.head[offset as usize..];
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            return Ok(n);
        }
        let used = self.extra_read.load(Ordering::Relaxed);
        let rem = self.extra_cap.saturating_sub(used);
        if rem == 0 {
            return Ok(0);
        }
        let allow = dst.len().min(usize::try_from(rem).unwrap_or(usize::MAX));
        let n = self.inner.read_at(offset, &mut dst[..allow])?;
        self.extra_read.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

fn primaries_str(p: Primaries) -> String {
    match p {
        Primaries::Srgb => "srgb".to_owned(),
        Primaries::DisplayP3 => "display_p3".to_owned(),
        Primaries::Rec2020 => "rec2020".to_owned(),
        Primaries::AdobeRgb => "adobe_rgb".to_owned(),
        Primaries::ProPhotoRgb => "pro_photo_rgb".to_owned(),
        Primaries::Xyz => "xyz".to_owned(),
        Primaries::Unspecified => "unspecified".to_owned(),
        Primaries::Custom(code) => format!("custom_{code}"),
    }
}

fn transfer_str(t: TransferFn) -> String {
    match t {
        TransferFn::Srgb => "srgb".to_owned(),
        TransferFn::Linear => "linear".to_owned(),
        TransferFn::Pq => "pq".to_owned(),
        TransferFn::Hlg => "hlg".to_owned(),
        TransferFn::Gamma22 => "gamma22".to_owned(),
        TransferFn::Gamma24 => "gamma24".to_owned(),
        TransferFn::Unspecified => "unspecified".to_owned(),
        TransferFn::Custom(code) => format!("custom_{code}"),
    }
}

fn build_probe_icc(
    cm: &libimg_codec::ContainerMetadata,
    budget: &ResourceBudget,
) -> AgentResult<Option<ProbeIcc>> {
    let mut summary = if let Some(ref raw) = cm.icc_profile {
        let mut s = inspect_icc_profile(raw, budget).map_err(AgentError::from)?;
        if s.description.is_none() {
            s.description = cm.icc_name.clone();
        }
        s
    } else if cm.cicp.is_some() || cm.primaries.is_some() || cm.transfer.is_some() {
        IccSummary::default()
    } else {
        return Ok(None);
    };

    if let Some(cicp) = cm.cicp {
        summary.cicp = Some(cicp);
        let cp = cicp.to_primaries();
        if cp != Primaries::Unspecified && summary.primaries.is_none() {
            summary.primaries = Some(cp);
        }
        let ct = cicp.to_transfer_fn();
        if ct != TransferFn::Unspecified && summary.transfer.is_none() {
            summary.transfer = Some(ct);
        }
    }
    if summary.primaries.is_none() {
        summary.primaries = cm.primaries;
    }
    if summary.transfer.is_none() {
        summary.transfer = cm.transfer;
    }
    Ok(Some(ProbeIcc::from(summary)))
}

/// Token-minimal cull telemetry projection (omits the 128-float `8x8` grids).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AgentCullSummary {
    pub proxy_w: u32,
    pub proxy_h: u32,
    pub lap_var: f32,
    pub tenengrad: f32,
    pub center_lap_var: f32,
    pub center_tenengrad: f32,
    pub peak_cell: [u8; 2],
    pub blur_aniso: f32,
    pub blur_axis_ratio: f32,
    pub clip_hl_any_pct: f32,
    pub clip_hl_all_pct: f32,
    pub crush_sh_any_pct: f32,
    pub crush_sh_all_pct: f32,
    /// Linear luminance percentiles `[p1, p5, p25, p50, p75, p95, p99]`.
    pub luma_p: [f32; 7],
    pub mean_luma: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_mad: Option<f32>,
}

impl From<&CullTelemetry> for AgentCullSummary {
    fn from(t: &CullTelemetry) -> Self {
        let p = t.exposure.percentiles;
        Self {
            proxy_w: t.width,
            proxy_h: t.height,
            lap_var: t.sharpness.global_laplacian_var,
            tenengrad: t.sharpness.global_tenengrad,
            center_lap_var: t.sharpness.center_laplacian_var,
            center_tenengrad: t.sharpness.center_tenengrad,
            peak_cell: [t.sharpness.peak_grid_cell.0, t.sharpness.peak_grid_cell.1],
            blur_aniso: t.motion_blur.anisotropy,
            blur_axis_ratio: t.motion_blur.axis_ratio,
            clip_hl_any_pct: t.exposure.clipped_highlight_any_pct,
            clip_hl_all_pct: t.exposure.clipped_highlight_all_pct,
            crush_sh_any_pct: t.exposure.crushed_shadow_any_pct,
            crush_sh_all_pct: t.exposure.crushed_shadow_all_pct,
            luma_p: [p.p1, p.p5, p.p25, p.p50, p.p75, p.p95, p.p99],
            mean_luma: t.exposure.mean_luma,
            noise_mad: t.noise_mad,
        }
    }
}

/// Options controlling `--agent` NDJSON manifest probing and burst/bracket clustering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AgentProbeOptions {
    /// Include ICC/CICP summary in each record (default `false` to save tokens).
    pub include_icc: bool,
    /// Include XMP summary in each record (default `false` to save tokens).
    pub include_xmp: bool,
    /// Compute cull telemetry + `pHash`/`dHash` from embedded preview / scaled proxy.
    /// Never demosaics RAW/DNG mosaics.
    pub compute_cull: bool,
    /// Also compute flat-patch MAD noise estimate when `compute_cull` is `true`.
    pub compute_noise: bool,
    /// Assign deterministic `burst_id` and `bracket_id` cluster IDs across frames.
    pub cluster: bool,
    /// Target long edge (px) for preview selection and JPEG DCT shrink-on-load.
    pub cull_target_edge: u32,
    /// Maximum decoded pixel count for non-RAW raster proxies (and scaled JPEGs).
    pub max_cull_decode_pixels: u64,
    /// Maximum `pHash` Hamming distance (`0..=64`) to join a burst cluster.
    pub burst_max_hamming: u32,
    /// Maximum capture-time delta (seconds) between frames in a burst cluster.
    pub burst_max_gap_s: f64,
    /// Minimum EV span (stops) across a burst cluster to assign a `bracket_id`.
    pub bracket_min_ev_span: f64,
}

impl Default for AgentProbeOptions {
    fn default() -> Self {
        Self {
            include_icc: false,
            include_xmp: false,
            compute_cull: true,
            compute_noise: false,
            cluster: true,
            cull_target_edge: DEFAULT_CULL_TARGET_EDGE,
            max_cull_decode_pixels: DEFAULT_MAX_CULL_DECODE_PIXELS,
            burst_max_hamming: DEFAULT_BURST_MAX_HAMMING,
            burst_max_gap_s: DEFAULT_BURST_MAX_GAP_S,
            bracket_min_ev_span: DEFAULT_BRACKET_MIN_EV_SPAN,
        }
    }
}

impl AgentProbeOptions {
    /// Validate option bounds.
    pub fn validate(&self) -> AgentResult<()> {
        if self.cull_target_edge == 0 {
            return Err(AgentError::invalid_input(
                "cull_target_edge must be > 0",
                None,
            ));
        }
        if self.burst_max_hamming > 64 {
            return Err(AgentError::invalid_input(
                "burst_max_hamming must be in 0..=64",
                None,
            ));
        }
        if !self.burst_max_gap_s.is_finite() || self.burst_max_gap_s < 0.0 {
            return Err(AgentError::invalid_input(
                "burst_max_gap_s must be finite and >= 0",
                None,
            ));
        }
        if !self.bracket_min_ev_span.is_finite() || self.bracket_min_ev_span <= 0.0 {
            return Err(AgentError::invalid_input(
                "bracket_min_ev_span must be finite and > 0",
                None,
            ));
        }
        Ok(())
    }
}

/// Compact, schema-bound per-frame NDJSON record emitted by `img probe --agent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AgentProbeRecord {
    pub v: String,
    pub index: usize,
    pub path: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_read: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exif: Option<ProbeExif>,
    /// Computed `EV100 = log2(f^2 / t) - log2(iso / 100)` when exposure triplet is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ev: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icc: Option<ProbeIcc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xmp: Option<ProbeXmp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<ProbePreviewSpan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cull_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cull_skipped: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cull: Option<AgentCullSummary>,
    /// 64-bit DCT perceptual hash as 16 lowercase hex digits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phash: Option<String>,
    /// 64-bit horizontal difference hash as 16 lowercase hex digits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dhash: Option<String>,
    /// Deterministic burst cluster ID (e.g. `"b0000"`) for groups of `>= 2` frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub burst_id: Option<String>,
    /// Deterministic exposure-bracket cluster ID (e.g. `"br0000"`) within a burst.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bracket_id: Option<String>,
    /// Structured error (with `ResourceBudget` remediation) when `ok == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<AgentError>,
}

impl AgentProbeRecord {
    fn from_error(index: usize, path: String, err: AgentError) -> Self {
        Self {
            v: AGENT_PROBE_SCHEMA_VERSION.to_owned(),
            index,
            path,
            ok: false,
            format: None,
            container: None,
            width: None,
            height: None,
            source_bytes: None,
            bytes_read: None,
            exif: None,
            ev: None,
            icc: None,
            xmp: None,
            preview: None,
            preview_count: None,
            cull_source: None,
            cull_skipped: None,
            cull: None,
            phash: None,
            dhash: None,
            burst_id: None,
            bracket_id: None,
            error: Some(err),
        }
    }
}

fn select_preview_at_least(entries: &[RawPreviewEntry], min_edge: u32) -> Option<RawPreviewEntry> {
    if entries.is_empty() {
        return None;
    }
    let kind_rank = |k: RawPreviewKind| match k {
        RawPreviewKind::Jpeg => 0u8,
        RawPreviewKind::Rgb8 => 1u8,
    };
    let qualifying = entries
        .iter()
        .copied()
        .filter(|e| e.max_edge().is_some_and(|m| m >= min_edge))
        .min_by_key(|e| {
            (
                e.pixels().unwrap_or(u64::MAX),
                kind_rank(e.kind),
                e.byte_len,
                e.offset,
            )
        });
    if qualifying.is_some() {
        return qualifying;
    }
    entries.iter().copied().min_by_key(|e| {
        (
            std::cmp::Reverse(e.pixels().unwrap_or(0)),
            kind_rank(e.kind),
            std::cmp::Reverse(e.byte_len),
            e.offset,
        )
    })
}

fn compute_ev100(exif: &ProbeExif) -> Option<f64> {
    let f = exif.aperture_f_number?;
    let t = exif.shutter_speed_s?;
    let iso = exif.iso?;
    if f <= 0.0 || t <= 0.0 || iso == 0 {
        return None;
    }
    let ev = (f * f / t).log2() - (f64::from(iso) / 100.0).log2();
    ev.is_finite().then_some(ev)
}

fn cull_from_decoded(
    img: &libimg_codec::DecodedImage,
    compute_noise: bool,
    budget: &ResourceBudget,
) -> AgentResult<CullTelemetry> {
    let px = u64::from(img.spec.width).saturating_mul(u64::from(img.spec.height));
    budget
        .check_alloc_bytes(px.saturating_mul(16))
        .map_err(AgentError::from)?;
    let rgba = img.to_rgba_f32().map_err(AgentError::from)?;
    let cull_opts = CullOptions {
        input_is_linear: img.spec.color.transfer == TransferFn::Linear,
        compute_noise,
        ..CullOptions::default()
    };
    compute_cull_telemetry(img.spec.width, img.spec.height, &rgba, &cull_opts, budget)
        .map_err(AgentError::from)
}

fn cull_from_jpeg_bytes(
    bytes: &[u8],
    dims_hint: Option<(u32, u32)>,
    opts: &AgentProbeOptions,
    ctx: &AgentContext,
) -> AgentResult<Option<CullTelemetry>> {
    let resolved_dims = match dims_hint {
        Some(d) => Some(d),
        None => {
            // `bytes` is already resident in memory; scan the full slice so
            // JPEGs with > 64 KiB of APP/COM metadata before SOF0 still pick
            // the shrink-on-load scale instead of decoding at 1:1.
            let pf = check_container_prefix_preflight(bytes, true, ctx.budget())
                .map_err(AgentError::from)?;
            pf.width.zip(pf.height)
        }
    };
    let Some((w, h)) = resolved_dims else {
        return Ok(None);
    };
    let scale = JpegScale::for_target_max_edge(w, h, opts.cull_target_edge);
    let (sw, sh) = scale.scaled_dims(w, h);
    if u64::from(sw).saturating_mul(u64::from(sh)) > opts.max_cull_decode_pixels {
        return Ok(None);
    }
    let dec = ctx
        .img()
        .decode_jpeg_scaled(
            bytes,
            JpegScaledDecodeOptions {
                scale,
                apply_orientation: true,
            },
        )
        .map_err(AgentError::from)?;
    if u64::from(dec.spec.width).saturating_mul(u64::from(dec.spec.height))
        > opts.max_cull_decode_pixels
    {
        return Ok(None);
    }
    cull_from_decoded(&dec, opts.compute_noise, ctx.budget()).map(Some)
}

fn read_all_metered<S: ByteSource + ?Sized>(
    metered: &MeteredSource<BorrowSource<'_, S>>,
    len: u64,
    budget: &ResourceBudget,
) -> AgentResult<Vec<u8>> {
    budget.check_bytes_read(len).map_err(AgentError::from)?;
    budget.check_alloc_bytes(len).map_err(AgentError::from)?;
    let n = usize::try_from(len)
        .map_err(|_| AgentError::from(ImgError::overflow("agent_probe_read", Some(len), None)))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(n).map_err(|_| {
        AgentError::from(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            len,
        ))
    })?;
    buf.resize(n, 0);
    metered
        .read_exact_at(0, &mut buf)
        .map_err(AgentError::from)?;
    Ok(buf)
}

/// Probe a single [`ByteSource`] into a compact [`AgentProbeRecord`] without
/// ever decoding/demosaicing RAW/DNG mosaic pixels.
pub fn probe_agent_source<S: ByteSource + ?Sized>(
    index: usize,
    label: &str,
    source: &S,
    opts: &AgentProbeOptions,
    ctx: &AgentContext,
) -> AgentProbeRecord {
    match probe_agent_source_inner(index, label, source, opts, ctx) {
        Ok(rec) => rec,
        Err(err) => AgentProbeRecord::from_error(index, label.to_owned(), err),
    }
}

fn probe_agent_source_inner<S: ByteSource + ?Sized>(
    index: usize,
    label: &str,
    source: &S,
    opts: &AgentProbeOptions,
    ctx: &AgentContext,
) -> AgentResult<AgentProbeRecord> {
    opts.validate()?;
    let budget = ctx.budget();
    let probe_opts = ProbeOptions {
        exif: true,
        icc: opts.include_icc,
        xmp: opts.include_xmp,
        previews: true,
    };
    let (detailed, raw_previews, metered) =
        probe_source_extended(source, probe_opts, ctx, false, false)?;
    let rep = detailed.report;
    let is_raw = detailed.is_raw_or_dng
        || matches!(rep.format_id.as_deref(), Some("raw" | "dng"))
        || detailed.preflight.container == ContainerKind::Raw;
    let chosen_preview = select_preview_at_least(&raw_previews, opts.cull_target_edge);
    let preview_count = (!raw_previews.is_empty()).then_some(raw_previews.len());

    let mut exif = rep.exif;
    let mut cull_source = None;
    let mut cull_skipped = None;
    let mut telemetry: Option<CullTelemetry> = None;

    if !opts.compute_cull {
        cull_skipped = Some("disabled".to_owned());
    } else if !source.is_seekable() {
        cull_skipped = Some("non_seekable".to_owned());
    } else if let Some(entry) = chosen_preview {
        match entry.kind {
            RawPreviewKind::Jpeg => {
                let hint = entry.width.zip(entry.height);
                let scaled_exceeds = hint.is_some_and(|(w, h)| {
                    let s = JpegScale::for_target_max_edge(w, h, opts.cull_target_edge);
                    let (sw, sh) = s.scaled_dims(w, h);
                    u64::from(sw).saturating_mul(u64::from(sh)) > opts.max_cull_decode_pixels
                });
                if scaled_exceeds && exif.is_some() {
                    cull_skipped = Some("exceeds_proxy_pixel_cap".to_owned());
                } else {
                    let extracted = extract_raw_preview_entry(&metered, &entry, budget)
                        .map_err(AgentError::from)?;
                    if exif.is_none()
                        && let Ok(cm) = probe_container_metadata_bytes(
                            &extracted.bytes,
                            MetadataProbeOptions {
                                exif: true,
                                icc: false,
                                xmp: false,
                            },
                            budget,
                        )
                    {
                        exif = cm.exif.map(ProbeExif::from);
                    }
                    match cull_from_jpeg_bytes(&extracted.bytes, hint, opts, ctx)? {
                        Some(t) => {
                            cull_source = Some("embedded_preview_jpeg".to_owned());
                            telemetry = Some(t);
                        }
                        None => cull_skipped = Some("exceeds_proxy_pixel_cap".to_owned()),
                    }
                }
            }
            RawPreviewKind::Rgb8 => {
                if let (Some(pw), Some(ph)) = (entry.width, entry.height) {
                    let px = u64::from(pw).saturating_mul(u64::from(ph));
                    if px > opts.max_cull_decode_pixels {
                        cull_skipped = Some("exceeds_proxy_pixel_cap".to_owned());
                    } else if px.checked_mul(3) != Some(entry.byte_len) {
                        cull_skipped = Some("invalid_preview_size".to_owned());
                    } else {
                        let extracted = extract_raw_preview_entry(&metered, &entry, budget)
                            .map_err(AgentError::from)?;
                        if px.checked_mul(3) == Some(extracted.bytes.len() as u64) {
                            budget
                                .check_alloc_bytes(px.saturating_mul(16))
                                .map_err(AgentError::from)?;
                            let mut rgba = Vec::new();
                            rgba.try_reserve_exact(px as usize).map_err(|_| {
                                AgentError::from(ImgError::budget_exceeded(
                                    BudgetKind::LiveBytes,
                                    budget.max_live_bytes,
                                    px.saturating_mul(16),
                                ))
                            })?;
                            for c in extracted.bytes.as_chunks::<3>().0 {
                                rgba.push([
                                    f32::from(c[0]) / 255.0,
                                    f32::from(c[1]) / 255.0,
                                    f32::from(c[2]) / 255.0,
                                    1.0,
                                ]);
                            }
                            let cull_opts = CullOptions {
                                input_is_linear: false,
                                compute_noise: opts.compute_noise,
                                ..CullOptions::default()
                            };
                            let t = compute_cull_telemetry(pw, ph, &rgba, &cull_opts, budget)
                                .map_err(AgentError::from)?;
                            cull_source = Some("embedded_preview_rgb8".to_owned());
                            telemetry = Some(t);
                        } else {
                            cull_skipped = Some("invalid_preview_size".to_owned());
                        }
                    }
                } else {
                    cull_skipped = Some("unknown_preview_dims".to_owned());
                }
            }
        }
    } else if is_raw {
        // Strictly never decode/demosaic RAW mosaic pixels during agent triage.
        cull_skipped = Some("no_embedded_preview".to_owned());
    } else if detailed.preflight.container == ContainerKind::Jpeg {
        let hint = rep.width.zip(rep.height);
        let fits = hint.is_none_or(|(w, h)| {
            let s = JpegScale::for_target_max_edge(w, h, opts.cull_target_edge);
            let (sw, sh) = s.scaled_dims(w, h);
            u64::from(sw).saturating_mul(u64::from(sh)) <= opts.max_cull_decode_pixels
        });
        if !fits {
            cull_skipped = Some("exceeds_proxy_pixel_cap".to_owned());
        } else if let Some(total) = rep.source_len {
            let bytes = read_all_metered(&metered, total, budget)?;
            match cull_from_jpeg_bytes(&bytes, hint, opts, ctx)? {
                Some(t) => {
                    cull_source = Some("jpeg_scaled".to_owned());
                    telemetry = Some(t);
                }
                None => cull_skipped = Some("exceeds_proxy_pixel_cap".to_owned()),
            }
        } else {
            cull_skipped = Some("unknown_source_len".to_owned());
        }
    } else {
        let px_opt = rep
            .width
            .zip(rep.height)
            .map(|(w, h)| u64::from(w).saturating_mul(u64::from(h)));
        if px_opt.is_some_and(|px| px <= opts.max_cull_decode_pixels) {
            let (dec, _) = ctx
                .img()
                .decode_source(&metered)
                .map_err(AgentError::from)?;
            let t = cull_from_decoded(&dec, opts.compute_noise, budget)?;
            cull_source = Some("raster_proxy".to_owned());
            telemetry = Some(t);
        } else {
            cull_skipped = Some("exceeds_proxy_pixel_cap".to_owned());
        }
    }

    let ev = exif.as_ref().and_then(compute_ev100);
    let snap = metered.meter().snapshot();
    Ok(AgentProbeRecord {
        v: AGENT_PROBE_SCHEMA_VERSION.to_owned(),
        index,
        path: label.to_owned(),
        ok: true,
        format: rep.format_id,
        container: Some(rep.container),
        width: rep.width,
        height: rep.height,
        source_bytes: rep.source_len,
        bytes_read: Some(snap.bytes_read),
        exif,
        ev,
        icc: rep.icc,
        xmp: rep.xmp,
        preview: chosen_preview.map(ProbePreviewSpan::from),
        preview_count,
        cull_source,
        cull_skipped,
        cull: telemetry.as_ref().map(AgentCullSummary::from),
        phash: telemetry.as_ref().map(|t| format!("{:016x}", t.phash)),
        dhash: telemetry.as_ref().map(|t| format!("{:016x}", t.dhash)),
        burst_id: None,
        bracket_id: None,
        error: None,
    })
}

/// Howard Hinnant's civil-from-days inverse (days since 1970-01-01, proleptic Gregorian).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn parse_capture_epoch_s(exif: &ProbeExif) -> Option<f64> {
    let s = exif.capture_time.as_deref()?.trim();
    if s.len() < 19 {
        return None;
    }
    let b = s.as_bytes();
    if !b[..19].is_ascii()
        || !matches!(b[4], b':' | b'-')
        || !matches!(b[7], b':' | b'-')
        || !matches!(b[10], b' ' | b'T' | b't')
        || b[13] != b':'
        || b[16] != b':'
    {
        return None;
    }
    let year: i64 = s[0..4].parse().ok()?;
    let month: u32 = s[5..7].parse().ok()?;
    let day: u32 = s[8..10].parse().ok()?;
    let hour: u32 = s[11..13].parse().ok()?;
    let min: u32 = s[14..16].parse().ok()?;
    let sec: u32 = s[17..19].parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 60 {
        return None;
    }
    let mut total_s = (days_from_civil(year, month, day) * 86_400
        + i64::from(hour) * 3_600
        + i64::from(min) * 60
        + i64::from(sec)) as f64;

    if let Some(sub) = exif.subsec_time.as_deref() {
        let digits: String = sub
            .trim()
            .chars()
            .take_while(char::is_ascii_digit)
            .take(9)
            .collect();
        if !digits.is_empty()
            && let Ok(v) = digits.parse::<u64>()
        {
            total_s += (v as f64) / 10f64.powi(digits.len() as i32);
        }
    }
    if let Some(off) = exif.offset_time.as_deref().map(str::trim)
        && off.len() == 6
        && off.is_ascii()
        && matches!(off.as_bytes()[0], b'+' | b'-')
        && off.as_bytes()[3] == b':'
        && off.as_bytes()[1..3].iter().all(u8::is_ascii_digit)
        && off.as_bytes()[4..6].iter().all(u8::is_ascii_digit)
        && let (Ok(oh), Ok(om)) = (off[1..3].parse::<u32>(), off[4..6].parse::<u32>())
        && oh <= 23
        && om <= 59
    {
        let sign = if off.as_bytes()[0] == b'+' {
            1i64
        } else {
            -1i64
        };
        total_s -= (sign * (i64::from(oh) * 3_600 + i64::from(om) * 60)) as f64;
    }
    total_s.is_finite().then_some(total_s)
}

fn same_camera_when_known(a: Option<&ProbeExif>, b: Option<&ProbeExif>) -> bool {
    let (Some(a), Some(b)) = (a, b) else {
        return true;
    };
    let eq_opt = |x: &Option<String>, y: &Option<String>| match (x, y) {
        (Some(xs), Some(ys)) => xs == ys,
        _ => true,
    };
    eq_opt(&a.make, &b.make)
        && eq_opt(&a.model, &b.model)
        && eq_opt(&a.serial_number, &b.serial_number)
}

/// Assign deterministic `burst_id` and `bracket_id` cluster identifiers across
/// `records` (bounded by [`MAX_CLUSTER_HASHES`]).
///
/// Singletons leave both IDs `None` to minimize token usage. A burst cluster of
/// `>= 2` frames is also assigned a `bracket_id` when its members span at least
/// `opts.bracket_min_ev_span` stops in either `exposure_bias_ev` or computed `ev`.
pub fn cluster_agent_records(
    records: &mut [AgentProbeRecord],
    opts: &AgentProbeOptions,
) -> AgentResult<()> {
    opts.validate()?;
    if records.len() > MAX_CLUSTER_HASHES {
        return Err(AgentError::budget_exceeded(
            BudgetKind::Frames,
            MAX_CLUSTER_HASHES as u64,
            records.len() as u64,
            None,
            format!(
                "agent probe clustering supports at most {MAX_CLUSTER_HASHES} frames, got {}",
                records.len()
            ),
        ));
    }

    for rec in records.iter_mut() {
        rec.burst_id = None;
        rec.bracket_id = None;
    }

    let hashes: Vec<Option<u64>> = records
        .iter()
        .map(|r| {
            r.phash
                .as_deref()
                .and_then(|h| u64::from_str_radix(h, 16).ok())
        })
        .collect();
    let times: Vec<Option<f64>> = records
        .iter()
        .map(|r| r.exif.as_ref().and_then(parse_capture_epoch_s))
        .collect();

    // Leader-based deterministic clustering (mirrors `cluster_hashes_hamming`,
    // additionally gated by camera identity and capture-timestamp proximity).
    let mut clusters: Vec<(usize, Vec<usize>)> = Vec::new();
    for (i, rec) in records.iter().enumerate() {
        if !rec.ok {
            continue;
        }
        let Some(hi) = hashes[i] else {
            continue;
        };
        let mut placed = false;
        for (leader, members) in &mut clusters {
            let Some(hl) = hashes[*leader] else {
                continue;
            };
            if hamming_distance(hi, hl) > opts.burst_max_hamming {
                continue;
            }
            if !members
                .iter()
                .all(|&m| same_camera_when_known(rec.exif.as_ref(), records[m].exif.as_ref()))
            {
                continue;
            }
            if let Some(ti) = times[i] {
                let any_timed = members.iter().any(|&m| times[m].is_some());
                let within_gap = members
                    .iter()
                    .filter_map(|&m| times[m])
                    .any(|tm| (ti - tm).abs() <= opts.burst_max_gap_s);
                if any_timed && !within_gap {
                    continue;
                }
            }
            members.push(i);
            placed = true;
            break;
        }
        if !placed {
            clusters.push((i, vec![i]));
        }
    }

    let mut burst_seq = 0usize;
    let mut bracket_seq = 0usize;
    for (_, members) in clusters {
        if members.len() < 2 {
            continue;
        }
        let bid = format!("b{burst_seq:04}");
        burst_seq += 1;

        let span_of = |vals: &[f64]| -> f64 {
            if vals.len() < 2 {
                return 0.0;
            }
            let min = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if min.is_finite() && max.is_finite() {
                max - min
            } else {
                0.0
            }
        };
        let biases: Vec<f64> = members
            .iter()
            .filter_map(|&m| records[m].exif.as_ref().and_then(|e| e.exposure_bias_ev))
            .collect();
        let evs: Vec<f64> = members.iter().filter_map(|&m| records[m].ev).collect();
        let is_bracket = span_of(&biases) >= opts.bracket_min_ev_span
            || span_of(&evs) >= opts.bracket_min_ev_span;
        let brid = if is_bracket {
            let id = format!("br{bracket_seq:04}");
            bracket_seq += 1;
            Some(id)
        } else {
            None
        };

        for m in members {
            records[m].burst_id = Some(bid.clone());
            records[m].bracket_id = brid.clone();
        }
    }
    Ok(())
}

fn sorted_paths(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = paths.to_vec();
    out.sort_by(|a, b| {
        a.to_string_lossy()
            .cmp(&b.to_string_lossy())
            .then_with(|| a.cmp(b))
    });
    out
}

fn probe_one_path(
    index: usize,
    path: &Path,
    opts: &AgentProbeOptions,
    ctx: &AgentContext,
) -> AgentProbeRecord {
    let label = path.display().to_string();
    match FileSource::open(path) {
        Ok(src) => probe_agent_source(index, &label, &src, opts, ctx),
        Err(e) => AgentProbeRecord::from_error(
            index,
            label.clone(),
            AgentError::io(format!("failed to open `{label}` for probe: {e}"), false),
        ),
    }
}

/// Probe `paths` in deterministic lexicographical order into compact
/// [`AgentProbeRecord`]s, optionally assigning burst/bracket cluster IDs.
pub fn probe_agent_paths(
    paths: &[PathBuf],
    opts: &AgentProbeOptions,
    ctx: &AgentContext,
) -> AgentResult<Vec<AgentProbeRecord>> {
    opts.validate()?;
    if opts.cluster && paths.len() > MAX_CLUSTER_HASHES {
        return Err(AgentError::budget_exceeded(
            BudgetKind::Frames,
            MAX_CLUSTER_HASHES as u64,
            paths.len() as u64,
            None,
            format!(
                "agent probe clustering supports at most {MAX_CLUSTER_HASHES} frames, got {}",
                paths.len()
            ),
        ));
    }
    let ordered = sorted_paths(paths);
    let mut records = Vec::with_capacity(ordered.len());
    for (idx, path) in ordered.iter().enumerate() {
        records.push(probe_one_path(idx, path, opts, ctx));
    }
    if opts.cluster {
        cluster_agent_records(&mut records, opts)?;
    }
    Ok(records)
}

/// Write [`AgentProbeRecord`]s as compact, ANSI-free NDJSON (one object per line).
pub fn write_agent_probe_ndjson<W: Write>(
    records: &[AgentProbeRecord],
    writer: &mut W,
) -> AgentResult<()> {
    for rec in records {
        let line = serde_json::to_string(rec)
            .map_err(|e| AgentError::internal(format!("failed to serialize probe record: {e}")))?;
        writer
            .write_all(line.as_bytes())
            .and_then(|()| writer.write_all(b"\n"))
            .map_err(|e| AgentError::io(format!("failed to write probe NDJSON: {e}"), false))?;
    }
    writer
        .flush()
        .map_err(|e| AgentError::io(format!("failed to flush probe NDJSON: {e}"), false))
}

/// Probe `paths` in deterministic order and stream compact NDJSON lines to
/// `writer`, returning the number of frames with `ok == false`.
pub fn stream_agent_probe_paths<W: Write>(
    paths: &[PathBuf],
    opts: &AgentProbeOptions,
    ctx: &AgentContext,
    writer: &mut W,
) -> AgentResult<usize> {
    opts.validate()?;
    if !opts.cluster || paths.len() <= 1 {
        let ordered = sorted_paths(paths);
        let mut failed = 0usize;
        for (idx, path) in ordered.iter().enumerate() {
            let rec = probe_one_path(idx, path, opts, ctx);
            if !rec.ok {
                failed += 1;
            }
            write_agent_probe_ndjson(std::slice::from_ref(&rec), writer)?;
        }
        return Ok(failed);
    }
    let records = probe_agent_paths(paths, opts, ctx)?;
    let failed = records.iter().filter(|r| !r.ok).count();
    write_agent_probe_ndjson(&records, writer)?;
    Ok(failed)
}
