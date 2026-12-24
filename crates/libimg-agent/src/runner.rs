use std::path::Path;
use std::time::Instant;

use libimg_codec::{CodecFormat, DecodedImage};
use libimg_core::{
    AlphaMode, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, PixelFormat,
    ResourceBudget, SampleType,
};
use libimg_hal::ExecutionStats;
use libimg_io::{FileSource, IoSnapshot};
use libimg_ir::{
    AlphaPrecision, ImageViewF32, ImageViewF32Mut, Mask, OpChain, convolve, gaussian_blur, unsharp,
};
use libimg_ops::SpatialOp;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::AgentContext;
use crate::dag::{DagDocument, DagMaskSpec, ParsedDagOp};
use crate::error::{AgentError, AgentResult};
use crate::planner::{BudgetVerdict, dry_run_path};

/// Strict upper bound on inline base64 preview payload size (`64 KiB` raw encoded bytes).
pub const MAX_PREVIEW_INLINE_BYTES: usize = 64 * 1024;
/// Maximum preview edge length allowed in `libimg preview`.
pub const MAX_PREVIEW_EDGE: u32 = 1024;

/// Execution telemetry report returned by `libimg run`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RunReport {
    pub content_hash: String,
    #[schemars(with = "crate::schema::ImageSpecSchema")]
    pub input_spec: ImageSpec,
    #[schemars(with = "crate::schema::ImageSpecSchema")]
    pub output_spec: ImageSpec,
    pub output_format: String,
    pub output_path: Option<String>,
    pub output_bytes: usize,
    pub output_sha256: String,
    #[schemars(with = "crate::schema::IoSnapshotSchema")]
    pub io_snapshot: IoSnapshot,
    pub fused_stages: usize,
    pub tiles_full: usize,
    pub tiles_partial_binary: usize,
    pub tiles_partial_alpha: usize,
    pub tiles_empty_skipped: usize,
    pub pixels_evaluated: u64,
    pub elapsed_ms: u64,
}

/// Execution telemetry report returned by `libimg convert`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConvertReport {
    #[schemars(with = "crate::schema::ImageSpecSchema")]
    pub input_spec: ImageSpec,
    #[schemars(with = "crate::schema::ImageSpecSchema")]
    pub output_spec: ImageSpec,
    pub output_format: String,
    pub output_path: String,
    pub output_bytes: usize,
    pub output_sha256: String,
    #[schemars(with = "crate::schema::IoSnapshotSchema")]
    pub io_snapshot: IoSnapshot,
    pub elapsed_ms: u64,
}

/// Bounded preview report returned by `libimg preview`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PreviewReport {
    #[schemars(with = "crate::schema::ImageSpecSchema")]
    pub input_spec: ImageSpec,
    pub preview_width: u32,
    pub preview_height: u32,
    pub format: String,
    pub output_path: Option<String>,
    pub encoded_bytes: usize,
    pub sha256: String,
    pub inline_base64: Option<String>,
    pub truncated: bool,
    #[schemars(with = "crate::schema::IoSnapshotSchema")]
    pub io_snapshot: IoSnapshot,
    pub elapsed_ms: u64,
}

/// Validate via zero-pixel `dry_run_path`, execute a `libimg.dag@v1` pipeline under `ResourceBudget`,
/// and encode/write output.
pub fn run_dag_path(
    dag: &DagDocument,
    input_path: Option<&Path>,
    output_path: Option<&Path>,
    output_format: Option<&str>,
    ctx: &AgentContext,
) -> AgentResult<RunReport> {
    let started = Instant::now();
    let plan = dry_run_path(dag, input_path, ctx)?;
    if let BudgetVerdict::Fail { violations, .. } = &plan.verdict {
        return Err(violations.first().cloned().unwrap_or_else(|| {
            AgentError::invalid_input("DAG failed ResourceBudget preflight", None)
        }));
    }
    check_wall_timeout(started, ctx.budget())?;

    let resolved_input = input_path
        .map(Path::to_path_buf)
        .or_else(|| {
            dag.source
                .as_ref()
                .and_then(|s| s.path.as_deref().map(Path::new).map(Path::to_path_buf))
        })
        .ok_or_else(|| {
            AgentError::invalid_input(
                "run requires an input image via `--input` or `dag.source.path`",
                Some("Pass `--input <path>` to `libimg run`.".to_owned()),
            )
        })?;

    let source = FileSource::open(&resolved_input).map_err(|e| {
        AgentError::io(
            format!("failed to open `{}`: {e}", resolved_input.display()),
            false,
        )
    })?;
    let (mut current_img, io_snapshot) =
        ctx.img().decode_source(&source).map_err(AgentError::from)?;
    check_wall_timeout(started, ctx.budget())?;

    let validated = dag.validate(ctx)?;
    let mask_spec = dag.mask.as_ref().unwrap_or(&DagMaskSpec::Full);
    let mut current_mask = mask_spec.evaluate(
        current_img.spec.width,
        current_img.spec.height,
        ctx.budget(),
    )?;

    let mut total_stats = ExecutionStats::default();
    let mut idx = 0usize;
    let nodes = &validated.ordered_nodes;
    while idx < nodes.len() {
        check_wall_timeout(started, ctx.budget())?;
        if matches!(nodes[idx].parsed, ParsedDagOp::Point(_)) {
            let mut chain = OpChain::new();
            while idx < nodes.len() {
                if let ParsedDagOp::Point(ref op) = nodes[idx].parsed {
                    chain.ops.push(op.clone());
                    idx += 1;
                } else {
                    break;
                }
            }
            let (next_img, stats) = ctx
                .img()
                .execute_masked_pipeline(&current_img, &current_mask, &chain)
                .map_err(AgentError::from)?;
            current_img = next_img;
            accumulate_stats(&mut total_stats, &stats);
            continue;
        }

        let node = &nodes[idx];
        idx += 1;
        match &node.parsed {
            ParsedDagOp::Point(_) => {}
            ParsedDagOp::Stencil(spec) => {
                let mut rgba = current_img
                    .to_rgba_f32()
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                let mut out_rgba = vec![[0.0f32; 4]; rgba.len()];
                let src_view =
                    ImageViewF32::new(current_img.spec.width, current_img.spec.height, &rgba)
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                let mut dst_view = ImageViewF32Mut::new(
                    current_img.spec.width,
                    current_img.spec.height,
                    &mut out_rgba,
                )
                .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                match spec {
                    libimg_ir::StencilSpec::GaussianBlur { sigma, mode } => {
                        gaussian_blur(&src_view, &mut dst_view, &current_mask, *sigma, *mode)
                    }
                    libimg_ir::StencilSpec::Unsharp {
                        sigma,
                        amount,
                        threshold,
                        mode,
                    } => unsharp(
                        &src_view,
                        &mut dst_view,
                        &current_mask,
                        *sigma,
                        *amount,
                        *threshold,
                        *mode,
                    ),
                    libimg_ir::StencilSpec::Separable {
                        kernel_x,
                        kernel_y,
                        mode,
                    } => convolve(
                        &src_view,
                        &mut dst_view,
                        &current_mask,
                        kernel_x,
                        kernel_y,
                        *mode,
                    ),
                }
                .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                rgba.clear();
                current_img = DecodedImage::from_rgba_f32(
                    current_img.spec.clone(),
                    current_img.capabilities,
                    &out_rgba,
                )
                .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                total_stats.pixels_evaluated = total_stats.pixels_evaluated.saturating_add(
                    u64::from(current_img.spec.width) * u64::from(current_img.spec.height),
                );
            }
            ParsedDagOp::Spatial(sp) => {
                let (dst_w, dst_h) = sp
                    .output_dims(current_img.spec.width, current_img.spec.height)
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                ctx.budget()
                    .check_dimensions(dst_w, dst_h)
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                let out_bytes = u64::from(dst_w)
                    .checked_mul(u64::from(dst_h))
                    .and_then(|p| p.checked_mul(16))
                    .ok_or_else(|| {
                        AgentError::from(ImgError::overflow("spatial_out_bytes", None, None))
                            .with_node_id(&node.id)
                    })?;
                ctx.budget()
                    .check_alloc_bytes(out_bytes)
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;

                let rgba = current_img
                    .to_rgba_f32()
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                let (rw, rh, out_rgba) = sp
                    .apply_rgba_f32(current_img.spec.width, current_img.spec.height, &rgba)
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                let mut next_spec = current_img.spec.clone();
                next_spec.width = rw;
                next_spec.height = rh;
                current_img =
                    DecodedImage::from_rgba_f32(next_spec, current_img.capabilities, &out_rgba)
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                if (rw, rh) != current_mask.dims() {
                    current_mask = Mask::new_full((rw, rh), AlphaPrecision::U8, ctx.budget())
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                }
                total_stats.pixels_evaluated = total_stats
                    .pixels_evaluated
                    .saturating_add(u64::from(rw) * u64::from(rh));
            }
            ParsedDagOp::PorterDuff(pd, coverage) => {
                let mut rgba = current_img
                    .to_rgba_f32()
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                for px in &mut rgba {
                    *px = pd.compose_pixel_masked(*px, *px, *coverage);
                }
                current_img = DecodedImage::from_rgba_f32(
                    current_img.spec.clone(),
                    current_img.capabilities,
                    &rgba,
                )
                .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                total_stats.pixels_evaluated = total_stats
                    .pixels_evaluated
                    .saturating_add(rgba.len() as u64);
            }
        }
    }

    check_wall_timeout(started, ctx.budget())?;

    let resolved_output_path = output_path.map(Path::to_path_buf).or_else(|| {
        dag.sink
            .as_ref()
            .and_then(|s| s.path.as_deref().map(Path::new).map(Path::to_path_buf))
    });
    let target_fmt = resolve_output_format(
        output_format,
        dag.sink.as_ref().and_then(|s| s.format.as_deref()),
        resolved_output_path.as_deref(),
        CodecFormat::Png,
    )?;

    let encode_ready = adapt_for_encode(&current_img, target_fmt, ctx.budget())?;
    let encoded = ctx
        .img()
        .encode_bytes(&encode_ready, target_fmt)
        .map_err(AgentError::from)?;
    let output_sha256 = sha256_bytes(&encoded);
    let output_bytes = encoded.len();

    if let Some(ref out_p) = resolved_output_path {
        std::fs::write(out_p, &encoded).map_err(|e| {
            AgentError::io(format!("failed to write `{}`: {e}", out_p.display()), false)
        })?;
    }

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(RunReport {
        content_hash: plan.content_hash,
        input_spec: plan.input_spec,
        output_spec: encode_ready.spec,
        output_format: target_fmt.id().to_owned(),
        output_path: resolved_output_path.map(|p| p.display().to_string()),
        output_bytes,
        output_sha256,
        io_snapshot,
        fused_stages: plan.fusion_plan.fused_stage_count,
        tiles_full: total_stats.tiles_full,
        tiles_partial_binary: total_stats.tiles_partial_binary,
        tiles_partial_alpha: total_stats.tiles_partial_alpha,
        tiles_empty_skipped: total_stats.tiles_empty_skipped,
        pixels_evaluated: total_stats.pixels_evaluated,
        elapsed_ms,
    })
}

/// Convert an image from `input` to `output` under `ResourceBudget`.
pub fn convert_path(
    input: &Path,
    output: &Path,
    format_override: Option<&str>,
    ctx: &AgentContext,
) -> AgentResult<ConvertReport> {
    let started = Instant::now();
    let source = FileSource::open(input)
        .map_err(|e| AgentError::io(format!("failed to open `{}`: {e}", input.display()), false))?;
    let (decoded, io_snapshot) = ctx.img().decode_source(&source).map_err(AgentError::from)?;
    check_wall_timeout(started, ctx.budget())?;

    let target_fmt = resolve_output_format(format_override, None, Some(output), CodecFormat::Png)?;
    let ready = adapt_for_encode(&decoded, target_fmt, ctx.budget())?;
    let encoded = ctx
        .img()
        .encode_bytes(&ready, target_fmt)
        .map_err(AgentError::from)?;
    check_wall_timeout(started, ctx.budget())?;

    std::fs::write(output, &encoded).map_err(|e| {
        AgentError::io(
            format!("failed to write `{}`: {e}", output.display()),
            false,
        )
    })?;

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(ConvertReport {
        input_spec: decoded.spec,
        output_spec: ready.spec,
        output_format: target_fmt.id().to_owned(),
        output_path: output.display().to_string(),
        output_bytes: encoded.len(),
        output_sha256: sha256_bytes(&encoded),
        io_snapshot,
        elapsed_ms,
    })
}

/// Generate a bounded downscaled preview under `ResourceBudget`, capping inline base64 payloads
/// strictly at `MAX_PREVIEW_INLINE_BYTES` (`64 KiB`).
pub fn preview_path(
    input: &Path,
    output: Option<&Path>,
    max_edge: u32,
    format_override: Option<&str>,
    inline_base64: bool,
    max_inline_bytes: Option<usize>,
    ctx: &AgentContext,
) -> AgentResult<PreviewReport> {
    let started = Instant::now();
    if max_edge == 0 || max_edge > MAX_PREVIEW_EDGE {
        return Err(AgentError::invalid_input(
            format!("preview max_edge {max_edge} must be in 1..={MAX_PREVIEW_EDGE}"),
            Some(format!(
                "Pass `--max-edge` between 1 and {MAX_PREVIEW_EDGE}."
            )),
        ));
    }
    let inline_cap = max_inline_bytes
        .unwrap_or(MAX_PREVIEW_INLINE_BYTES)
        .min(MAX_PREVIEW_INLINE_BYTES);

    let source = FileSource::open(input)
        .map_err(|e| AgentError::io(format!("failed to open `{}`: {e}", input.display()), false))?;
    let (decoded, io_snapshot) = ctx.img().decode_source(&source).map_err(AgentError::from)?;
    check_wall_timeout(started, ctx.budget())?;

    let target_fmt = resolve_output_format(format_override, None, output, CodecFormat::Png)?;

    let (pw, ph) = scaled_dims(decoded.spec.width, decoded.spec.height, max_edge);
    let mut preview_img = if (pw, ph) == (decoded.spec.width, decoded.spec.height) {
        decoded.clone()
    } else {
        resize_decoded(&decoded, pw, ph, ctx.budget())?
    };

    let mut ready = adapt_for_encode(&preview_img, target_fmt, ctx.budget())?;
    let mut encoded = ctx
        .img()
        .encode_bytes(&ready, target_fmt)
        .map_err(AgentError::from)?;

    // If inline_base64 is requested and encoded bytes exceed inline_cap, shrink once more
    // before marking truncated=true so MCP/CLI stdout never emits unbounded base64.
    let mut truncated = false;
    let mut out_base64 = None;
    if inline_base64 {
        if encoded.len() > inline_cap {
            let shrunk_edge = (max_edge / 2).clamp(16, 64);
            let (sw, sh) = scaled_dims(decoded.spec.width, decoded.spec.height, shrunk_edge);
            if (sw, sh) != (preview_img.spec.width, preview_img.spec.height) {
                preview_img = resize_decoded(&decoded, sw, sh, ctx.budget())?;
                ready = adapt_for_encode(&preview_img, target_fmt, ctx.budget())?;
                encoded = ctx
                    .img()
                    .encode_bytes(&ready, target_fmt)
                    .map_err(AgentError::from)?;
            }
        }
        if encoded.len() <= inline_cap {
            out_base64 = Some(encode_base64(&encoded));
        } else {
            truncated = true;
        }
    }

    if let Some(out_p) = output {
        std::fs::write(out_p, &encoded).map_err(|e| {
            AgentError::io(
                format!("failed to write preview `{}`: {e}", out_p.display()),
                false,
            )
        })?;
    }

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(PreviewReport {
        input_spec: decoded.spec,
        preview_width: ready.spec.width,
        preview_height: ready.spec.height,
        format: target_fmt.id().to_owned(),
        output_path: output.map(|p| p.display().to_string()),
        encoded_bytes: encoded.len(),
        sha256: sha256_bytes(&encoded),
        inline_base64: out_base64,
        truncated,
        io_snapshot,
        elapsed_ms,
    })
}

fn check_wall_timeout(started: Instant, budget: &ResourceBudget) -> AgentResult<()> {
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if elapsed_ms > budget.max_wall_ms {
        return Err(AgentError::timeout(budget.max_wall_ms, elapsed_ms));
    }
    Ok(())
}

fn accumulate_stats(dst: &mut ExecutionStats, src: &ExecutionStats) {
    dst.tiles_full += src.tiles_full;
    dst.tiles_partial_binary += src.tiles_partial_binary;
    dst.partial_binary_coherent_rows += src.partial_binary_coherent_rows;
    dst.partial_binary_branchless_rows += src.partial_binary_branchless_rows;
    dst.tiles_partial_alpha += src.tiles_partial_alpha;
    dst.partial_alpha_zero_rows += src.partial_alpha_zero_rows;
    dst.partial_alpha_full_rows += src.partial_alpha_full_rows;
    dst.partial_alpha_fringe_rows += src.partial_alpha_fringe_rows;
    dst.pixels_evaluated = dst.pixels_evaluated.saturating_add(src.pixels_evaluated);
}

fn resolve_output_format(
    explicit: Option<&str>,
    sink_fmt: Option<&str>,
    path: Option<&Path>,
    default_fmt: CodecFormat,
) -> AgentResult<CodecFormat> {
    if let Some(id) = explicit.or(sink_fmt) {
        return CodecFormat::from_id(id).ok_or_else(|| {
            AgentError::unsupported(
                format!("unknown or unsupported output format `{id}`"),
                Some("Use one of: png, qoi, pnm, tiff, webp, exr, gif, dng.".to_owned()),
            )
        });
    }
    if let Some(ext) = path.and_then(|p| p.extension()).and_then(|s| s.to_str())
        && let Some(fmt) = CodecFormat::from_id(ext)
    {
        return Ok(fmt);
    }
    Ok(default_fmt)
}

fn adapt_for_encode(
    img: &DecodedImage,
    target: CodecFormat,
    budget: &ResourceBudget,
) -> AgentResult<DecodedImage> {
    let needs_convert = match target {
        CodecFormat::Gif => {
            img.spec.format.sample_type != SampleType::U8
                || img.spec.format.layout != ChannelLayout::Rgba
                || img.spec.format.is_planar
        }
        CodecFormat::Qoi => {
            img.spec.format.sample_type != SampleType::U8
                || !matches!(
                    img.spec.format.layout,
                    ChannelLayout::Rgb | ChannelLayout::Rgba
                )
                || img.spec.format.is_planar
        }
        CodecFormat::Webp | CodecFormat::Png | CodecFormat::Pnm | CodecFormat::Tiff => {
            img.spec.format.sample_type == SampleType::F32
                || img.spec.format.sample_type == SampleType::F16
                || img.spec.format.is_planar
                || !matches!(
                    img.spec.format.layout,
                    ChannelLayout::Gray
                        | ChannelLayout::GrayAlpha
                        | ChannelLayout::Rgb
                        | ChannelLayout::Rgba
                )
        }
        CodecFormat::Exr => {
            !matches!(
                img.spec.format.sample_type,
                SampleType::F16 | SampleType::F32
            ) || !matches!(
                img.spec.format.layout,
                ChannelLayout::Rgb | ChannelLayout::Rgba
            ) || img.spec.format.is_planar
        }
        CodecFormat::Dng | CodecFormat::Jpeg | CodecFormat::Raw => false,
    };

    if !needs_convert {
        return Ok(img.clone());
    }

    let rgba = img.to_rgba_f32().map_err(AgentError::from)?;
    let target_fmt = match target {
        CodecFormat::Exr => PixelFormat::RGBA_F32,
        _ => PixelFormat::RGBA8,
    };
    let mut target_spec =
        ImageSpec::new(img.spec.width, img.spec.height, target_fmt).map_err(AgentError::from)?;
    target_spec.color = ColorInfo {
        alpha: if img.spec.format.layout.has_alpha() {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        },
        ..img.spec.color.clone()
    };
    target_spec.frame_count = 1;
    let out_bytes = target_spec.buffer_bytes_u64().map_err(AgentError::from)?;
    budget
        .check_alloc_bytes(out_bytes)
        .map_err(AgentError::from)?;
    DecodedImage::from_rgba_f32(target_spec, DecodeCapabilities::default(), &rgba)
        .map_err(AgentError::from)
}

fn scaled_dims(w: u32, h: u32, max_edge: u32) -> (u32, u32) {
    let cur_max = w.max(h);
    if cur_max <= max_edge || cur_max == 0 {
        return (w.max(1), h.max(1));
    }
    let nw = ((u64::from(w) * u64::from(max_edge)) / u64::from(cur_max)).max(1) as u32;
    let nh = ((u64::from(h) * u64::from(max_edge)) / u64::from(cur_max)).max(1) as u32;
    (nw, nh)
}

fn resize_decoded(
    decoded: &DecodedImage,
    dst_w: u32,
    dst_h: u32,
    budget: &ResourceBudget,
) -> AgentResult<DecodedImage> {
    let rgba = decoded.to_rgba_f32().map_err(AgentError::from)?;
    let sp = SpatialOp::BilinearResize {
        dst_width: dst_w,
        dst_height: dst_h,
        border: libimg_ops::BorderMode::Clamp,
    };
    let (rw, rh, resized) = sp
        .apply_rgba_f32(decoded.spec.width, decoded.spec.height, &rgba)
        .map_err(AgentError::from)?;
    let mut spec = ImageSpec::new(rw, rh, PixelFormat::RGBA8).map_err(AgentError::from)?;
    spec.color = decoded.spec.color.clone();
    let bytes = spec.buffer_bytes_u64().map_err(AgentError::from)?;
    budget.check_alloc_bytes(bytes).map_err(AgentError::from)?;
    DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), &resized)
        .map_err(AgentError::from)
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut chunks = input.chunks_exact(3);
    for chunk in &mut chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    let rem = chunks.remainder();
    match rem.len() {
        1 => {
            let n = u32::from(rem[0]) << 16;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}
