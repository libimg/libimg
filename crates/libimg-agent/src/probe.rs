use std::path::Path;

use libimg_codec::{
    ContainerKind, PREFLIGHT_HEADER_WINDOW, PreflightReport, check_container_prefix_preflight,
    is_avif_brand,
};
use libimg_core::{CodecInfo, DecodeCapabilities, ImgError, ResourceBudget, SeekTier};
use libimg_io::{ByteSource, FileSource, MeteredSource, SliceSource};
use libimg_raw::{
    CameraRawMetadata, DngMetadata, looks_like_camera_raw, looks_like_dng,
    preflight_camera_raw_source, preflight_dng_source,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::config::AgentContext;
use crate::error::{AgentError, AgentResult};

/// Streaming-trap or bitstream-access diagnostic emitted during zero-pixel [`probe_source`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct StreamingTrap {
    pub severity: String,
    pub kind: String,
    pub message: String,
    pub estimated_overhead_bytes: Option<u64>,
    pub remediation: Option<String>,
}

/// Zero-pixel header inspection report (`<= 64 KiB` header read).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeReport {
    pub container: String,
    pub format_id: Option<String>,
    pub mime_type: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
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
}

/// Zero-pixel probe of a local file path, reading at most `64 KiB` (`PREFLIGHT_HEADER_WINDOW`).
pub fn probe_path(path: &Path, ctx: &AgentContext) -> AgentResult<ProbeReport> {
    let source = FileSource::open(path).map_err(|e| {
        AgentError::io(
            format!("failed to open `{}` for probe: {e}", path.display()),
            false,
        )
    })?;
    probe_source(&source, ctx)
}

/// Zero-pixel probe of a byte slice, inspecting at most `64 KiB` (`PREFLIGHT_HEADER_WINDOW`).
pub fn probe_bytes(bytes: &[u8], ctx: &AgentContext) -> AgentResult<ProbeReport> {
    let source = SliceSource::new(bytes);
    probe_source(&source, ctx)
}

/// Zero-pixel probe of any [`ByteSource`] via [`MeteredSource`], reading strictly
/// `<= 64 KiB` (`PREFLIGHT_HEADER_WINDOW`, clamped to `budget.max_bytes_read`).
pub fn probe_source<S: ByteSource + ?Sized>(
    source: &S,
    ctx: &AgentContext,
) -> AgentResult<ProbeReport> {
    probe_source_detailed(source, ctx, false).map(|d| d.report)
}

/// Probe allowing inspection of header violations for `dry_run()` budget diagnostics.
pub(crate) fn probe_source_detailed<S: ByteSource + ?Sized>(
    source: &S,
    ctx: &AgentContext,
    inspect_budget_failures: bool,
) -> AgentResult<DetailedProbe> {
    let budget = ctx.budget();
    budget.validate().map_err(AgentError::from)?;

    let source_len = source.len();
    if let Some(total) = source_len {
        if total == 0 {
            return Err(ImgError::malformed("empty byte source", Some(0)).into());
        }
        if !inspect_budget_failures {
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
    let preflight = match check_container_prefix_preflight(&head, is_complete, budget) {
        Ok(report) => report,
        Err(err @ ImgError::BudgetExceeded { .. }) if inspect_budget_failures => {
            preflight_violation = Some(AgentError::from(err.clone()));
            // Re-run prefix preflight with an unconstrained inspection budget so `dry_run()` can
            // still surface analytical `peak_live_bytes` and `BudgetVerdict::Fail` remediations,
            // while still enforcing all structural cycle/malformed checks.
            let inspect_budget = ResourceBudget {
                max_width: u32::MAX,
                max_height: u32::MAX,
                max_pixels: u64::MAX,
                max_live_bytes: u64::MAX,
                max_total_bytes: u64::MAX,
                max_bytes_read: u64::MAX,
                max_tile_count: u64::MAX,
                ..budget.clone()
            };
            check_container_prefix_preflight(&head, is_complete, &inspect_budget)
                .map_err(|_| AgentError::from(err))?
        }
        Err(err) => return Err(err.into()),
    };

    let matched_codec = resolve_codec(&head, &preflight, ctx);
    let is_camera_raw = preflight.container == ContainerKind::Raw
        || (preflight.container == ContainerKind::Tiff && looks_like_camera_raw(&head));
    let raw_metadata = if is_camera_raw {
        preflight_camera_raw_source(&SliceSource::new(&head), budget).ok()
    } else {
        None
    };
    let dng_metadata =
        if !is_camera_raw && preflight.container == ContainerKind::Tiff && looks_like_dng(&head) {
            preflight_dng_source(&SliceSource::new(&head), budget).ok()
        } else {
            None
        };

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

    let report = ProbeReport {
        container: container_str(preflight.container).to_owned(),
        format_id: matched_codec.map(|c| c.id.clone()),
        mime_type: matched_codec.map(|c| c.probe.mime_type.clone()),
        width: preflight.width,
        height: preflight.height,
        estimated_live_bytes: preflight.estimated_live_bytes,
        frames: preflight.frames,
        progressive_scans: preflight.progressive_scans,
        metadata_bytes: preflight.metadata_bytes,
        chunks_or_boxes_inspected: preflight.chunks_or_boxes_inspected,
        capabilities: ProbeCapabilities::from(capabilities),
        camera_profile_id,
        source_len,
        bytes_read: io_snap.bytes_read,
        range_requests: io_snap.range_requests,
        header_complete: is_complete,
        streaming_traps,
    };

    Ok(DetailedProbe {
        report,
        preflight,
        capabilities,
        preflight_violation,
    })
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
