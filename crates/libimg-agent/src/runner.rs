use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use libimg_codec::{CodecFormat, DecodedImage};
#[cfg(test)]
use libimg_core::ChannelLayout;
use libimg_core::{
    AlphaMode, BitDepth, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, PixelFormat,
    Primaries, ResourceBudget, SampleType, TransferFn,
};
use libimg_hal::{CpuBackend, ExecutionStats};
use libimg_io::{ByteSource, FileSource, IoSnapshot};
use libimg_ir::{
    AlphaPrecision, ImageViewF32, ImageViewF32Mut, Mask, OpChain, convolve, gaussian_blur, unsharp,
};
use libimg_ops::SpatialOp;
use libimg_ops::color::linear_to_srgb_span_inplace;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::AgentContext;
use crate::dag::{DAG_SCHEMA_VERSION, DagDocument, DagMaskSpec, ParsedDagOp, ValidatedDagNode};
use crate::error::{AgentError, AgentResult};
use crate::export::{
    DagSrcsetSpec, ExportManifest, ExportRunInput, SourceExportMeta, execute_export_branches,
    resolve_export_branches,
};
use crate::planner::{BudgetVerdict, dry_run_inner, dry_run_path};

/// Strict upper bound on inline base64 preview payload size (`64 KiB` raw encoded bytes).
pub const MAX_PREVIEW_INLINE_BYTES: usize = 64 * 1024;
/// Maximum preview edge length allowed in `img preview`.
pub const MAX_PREVIEW_EDGE: u32 = 1024;

/// Execution telemetry report returned by `img run`.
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
    /// Deterministic multi-branch export manifest when `dag.sinks` or `dag.srcset` is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<ExportManifest>,
}

/// Execution telemetry report returned by `img convert`.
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

/// Bounded preview report returned by `img preview`.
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
                Some("Pass `--input <path>` to `img run`.".to_owned()),
            )
        })?;

    let source = FileSource::open(&resolved_input).map_err(|e| {
        AgentError::io(
            format!("failed to open `{}`: {e}", resolved_input.display()),
            false,
        )
    })?;
    run_dag_with_plan(
        dag,
        &source,
        Some(&resolved_input),
        output_path,
        output_format,
        plan,
        (started, ctx),
    )
}

/// Validate via zero-pixel [`crate::dry_run`], decode `source` once, execute a
/// `libimg.dag@v1` pipeline (including multi-branch `sinks`/`srcset` fan-out),
/// and encode/write outputs under `ResourceBudget`.
pub fn run_dag_source(
    dag: &DagDocument,
    source: &dyn ByteSource,
    input_label: Option<&Path>,
    output_path: Option<&Path>,
    output_format: Option<&str>,
    ctx: &AgentContext,
) -> AgentResult<RunReport> {
    let started = Instant::now();
    let plan = dry_run_inner(dag, Some(source), input_label, ctx)?;
    if let BudgetVerdict::Fail { violations, .. } = &plan.verdict {
        return Err(violations.first().cloned().unwrap_or_else(|| {
            AgentError::invalid_input("DAG failed ResourceBudget preflight", None)
        }));
    }
    check_wall_timeout(started, ctx.budget())?;
    run_dag_with_plan(
        dag,
        source,
        input_label,
        output_path,
        output_format,
        plan,
        (started, ctx),
    )
}

/// Convenience wrapper running a single-decode responsive `srcset` export from
/// `input_path` and returning its deterministic [`ExportManifest`].
pub fn export_srcset_path(
    input_path: &Path,
    srcset: DagSrcsetSpec,
    ctx: &AgentContext,
) -> AgentResult<ExportManifest> {
    let dag = DagDocument {
        version: DAG_SCHEMA_VERSION.to_owned(),
        name: None,
        source: None,
        mask: None,
        sink: None,
        sinks: Vec::new(),
        srcset: Some(srcset),
        nodes: Vec::new(),
    };
    let report = run_dag_path(&dag, Some(input_path), None, None, ctx)?;
    report
        .manifest
        .ok_or_else(|| AgentError::internal("srcset export produced no manifest"))
}

fn run_dag_with_plan<S: ByteSource + ?Sized>(
    dag: &DagDocument,
    source: &S,
    input_label: Option<&Path>,
    output_path: Option<&Path>,
    output_format: Option<&str>,
    plan: crate::planner::DryRunPlan,
    (started, ctx): (Instant, &AgentContext),
) -> AgentResult<RunReport> {
    let (decoded_img, io_snapshot) = ctx.img().decode_source(source).map_err(AgentError::from)?;
    check_wall_timeout(started, ctx.budget())?;
    check_decoded_against_budget(&decoded_img, ctx.budget())?;

    let decoded_input_spec = decoded_img.spec.clone();
    let source_meta = SourceExportMeta {
        exif: decoded_img.spec.exif.clone(),
        orientation: decoded_img.spec.orientation,
        gain_map: decoded_img.gain_map.clone(),
    };
    let validated = dag.validate(ctx)?;
    let mask_spec = dag.mask.as_ref().unwrap_or(&DagMaskSpec::Full);
    // `dag.mask` is defined in `input_spec` pixel coordinates (matching `planner.rs`);
    // nodes operating on transformed dimensions run under a `Full` mask.
    let base_mask = mask_spec.evaluate(
        decoded_input_spec.width,
        decoded_input_spec.height,
        ctx.budget(),
    )?;

    let mut total_stats = ExecutionStats::default();
    let nodes = &validated.ordered_nodes;
    let source_tapped = validated.export_branches.iter().any(|b| b.from == "source");
    let (mut retained_images, primary_key) = if nodes.is_empty() {
        let mut map = BTreeMap::new();
        map.insert("source".to_owned(), decoded_img);
        (map, "source".to_owned())
    } else {
        let mut source_opt = Some(decoded_img);
        let mut source_uses = nodes
            .iter()
            .flat_map(|n| n.inputs.iter())
            .filter(|id| id.as_str() == "source")
            .count()
            + usize::from(source_tapped);
        let mut remaining_uses: BTreeMap<String, usize> =
            nodes.iter().map(|n| (n.id.clone(), n.out_degree)).collect();
        let mut node_outputs: BTreeMap<String, DecodedImage> = BTreeMap::new();
        let mut last_id: Option<String> = None;

        let mut idx = 0usize;
        while idx < nodes.len() {
            check_wall_timeout(started, ctx.budget())?;
            if matches!(nodes[idx].parsed, ParsedDagOp::Point(_)) {
                let first_input_id = nodes[idx].inputs[0].clone();
                let mut chain = OpChain::new();
                let mut last_chain_node = &nodes[idx];
                while idx < nodes.len() {
                    let cur = &nodes[idx];
                    let can_fuse = if chain.ops.is_empty() {
                        true
                    } else {
                        last_chain_node.out_degree == 1
                            && cur.inputs.len() == 1
                            && cur.inputs[0] == last_chain_node.id
                    };
                    if !can_fuse {
                        break;
                    }
                    if let ParsedDagOp::Point(ref op) = cur.parsed {
                        chain.ops.push(op.clone());
                        last_chain_node = cur;
                        idx += 1;
                    } else {
                        break;
                    }
                }
                let in_img = take_input_image(
                    &first_input_id,
                    &mut source_opt,
                    &mut source_uses,
                    &mut node_outputs,
                    &mut remaining_uses,
                )?;
                let stage_mask = mask_for_dims(
                    &base_mask,
                    in_img.spec.width,
                    in_img.spec.height,
                    ctx.budget(),
                )?;
                let (next_img, stats) = ctx
                    .img()
                    .execute_masked_pipeline(&in_img, &stage_mask, &chain)
                    .map_err(|e| AgentError::from(e).with_node_id(&last_chain_node.id))?;
                accumulate_stats(&mut total_stats, &stats);
                last_id = Some(last_chain_node.id.clone());
                node_outputs.insert(last_chain_node.id.clone(), next_img);
                continue;
            }

            let node: &ValidatedDagNode = &nodes[idx];
            idx += 1;
            let next_img = match &node.parsed {
                ParsedDagOp::Point(_) => unreachable!(),
                ParsedDagOp::Stencil(spec) => {
                    let in_img = take_input_image(
                        &node.inputs[0],
                        &mut source_opt,
                        &mut source_uses,
                        &mut node_outputs,
                        &mut remaining_uses,
                    )?;
                    let w = in_img.spec.width;
                    let h = in_img.spec.height;
                    let px = u64::from(w) * u64::from(h);
                    let f32_bytes = px.saturating_mul(16);
                    let two_f32 = f32_bytes.saturating_mul(2);
                    let in_bytes = in_img.spec.buffer_bytes_u64().map_err(AgentError::from)?;
                    ctx.budget()
                        .check_alloc_bytes(in_bytes.saturating_add(two_f32))
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;

                    let stage_mask = mask_for_dims(&base_mask, w, h, ctx.budget())?;
                    let rgba = in_img
                        .to_rgba_f32()
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    let mut out_rgba = vec![[0.0f32; 4]; rgba.len()];
                    let src_view = ImageViewF32::new(w, h, &rgba)
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    let mut dst_view = ImageViewF32Mut::new(w, h, &mut out_rgba)
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    match spec {
                        libimg_ir::StencilSpec::GaussianBlur { sigma, mode } => {
                            gaussian_blur(&src_view, &mut dst_view, &stage_mask, *sigma, *mode)
                        }
                        libimg_ir::StencilSpec::Unsharp {
                            sigma,
                            amount,
                            threshold,
                            mode,
                        } => unsharp(
                            &src_view,
                            &mut dst_view,
                            &stage_mask,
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
                            &stage_mask,
                            kernel_x,
                            kernel_y,
                            *mode,
                        ),
                    }
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    drop(rgba);
                    let out = DecodedImage::from_rgba_f32(
                        in_img.spec.clone(),
                        in_img.capabilities,
                        &out_rgba,
                    )
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    let counts = stage_mask.tile_counts();
                    total_stats.tiles_full += counts.full;
                    total_stats.tiles_partial_binary += counts.partial_binary;
                    total_stats.tiles_partial_alpha += counts.partial_alpha;
                    total_stats.tiles_empty_skipped += counts.empty;
                    total_stats.pixels_evaluated = total_stats.pixels_evaluated.saturating_add(px);
                    out
                }
                ParsedDagOp::Spatial(sp) => {
                    let in_img = take_input_image(
                        &node.inputs[0],
                        &mut source_opt,
                        &mut source_uses,
                        &mut node_outputs,
                        &mut remaining_uses,
                    )?;
                    let (dst_w, dst_h) = sp
                        .output_dims(in_img.spec.width, in_img.spec.height)
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    ctx.budget()
                        .check_dimensions(dst_w, dst_h)
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    let src_px = u64::from(in_img.spec.width) * u64::from(in_img.spec.height);
                    let dst_px = u64::from(dst_w) * u64::from(dst_h);
                    let src_f32 = src_px.checked_mul(16).ok_or_else(|| {
                        AgentError::from(ImgError::overflow("spatial_src_bytes", None, None))
                            .with_node_id(&node.id)
                    })?;
                    let dst_f32 = dst_px.checked_mul(16).ok_or_else(|| {
                        AgentError::from(ImgError::overflow("spatial_dst_bytes", None, None))
                            .with_node_id(&node.id)
                    })?;
                    let scratch = ctx
                        .backend()
                        .spatial_op_scratch_bytes(in_img.spec.width, in_img.spec.height, sp, 1)
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    let total_f32 = src_f32
                        .checked_add(dst_f32)
                        .and_then(|v| v.checked_add(scratch))
                        .ok_or_else(|| {
                            AgentError::from(ImgError::overflow("spatial_total_bytes", None, None))
                                .with_node_id(&node.id)
                        })?;
                    let in_bytes = in_img.spec.buffer_bytes_u64().map_err(AgentError::from)?;
                    ctx.budget()
                        .check_alloc_bytes(in_bytes.saturating_add(total_f32))
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;

                    let rgba = in_img
                        .to_rgba_f32()
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    let (rw, rh, out_rgba) = sp
                        .apply_rgba_f32(in_img.spec.width, in_img.spec.height, &rgba)
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    drop(rgba);
                    let mut next_spec = in_img.spec.clone();
                    next_spec.width = rw;
                    next_spec.height = rh;
                    let out =
                        DecodedImage::from_rgba_f32(next_spec, in_img.capabilities, &out_rgba)
                            .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    total_stats.pixels_evaluated = total_stats
                        .pixels_evaluated
                        .saturating_add(u64::from(rw) * u64::from(rh));
                    out
                }
                ParsedDagOp::Geometry(tf) => {
                    let in_img = take_input_image(
                        &node.inputs[0],
                        &mut source_opt,
                        &mut source_uses,
                        &mut node_outputs,
                        &mut remaining_uses,
                    )?;
                    let (out, plan) = ctx
                        .img()
                        .apply_geometry(&in_img, tf)
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    let (rw, rh) = plan.output_dims();
                    total_stats.pixels_evaluated = total_stats
                        .pixels_evaluated
                        .saturating_add(u64::from(rw) * u64::from(rh));
                    out
                }
                ParsedDagOp::ApplyStyle(op) => {
                    let in_img = take_input_image(
                        &node.inputs[0],
                        &mut source_opt,
                        &mut source_uses,
                        &mut node_outputs,
                        &mut remaining_uses,
                    )?;
                    let out = op
                        .apply_to_image(in_img, ctx.budget())
                        .map_err(|e| e.with_node_id(&node.id))?;
                    total_stats.pixels_evaluated = total_stats
                        .pixels_evaluated
                        .saturating_add(u64::from(out.spec.width) * u64::from(out.spec.height));
                    out
                }
                ParsedDagOp::PorterDuff(pd, coverage) => {
                    let fg_img = take_input_image(
                        &node.inputs[0],
                        &mut source_opt,
                        &mut source_uses,
                        &mut node_outputs,
                        &mut remaining_uses,
                    )?;
                    let bg_img = take_input_image(
                        &node.inputs[1],
                        &mut source_opt,
                        &mut source_uses,
                        &mut node_outputs,
                        &mut remaining_uses,
                    )?;
                    if (fg_img.spec.width, fg_img.spec.height)
                        != (bg_img.spec.width, bg_img.spec.height)
                    {
                        return Err(AgentError::schema_invalid(
                            format!(
                                "Porter-Duff node `{}` input dimensions mismatch: fg is {}x{}, bg is {}x{}",
                                node.id,
                                fg_img.spec.width,
                                fg_img.spec.height,
                                bg_img.spec.width,
                                bg_img.spec.height
                            ),
                            Some(node.id.clone()),
                            Some(
                                "Ensure both Porter-Duff inputs have identical dimensions."
                                    .to_owned(),
                            ),
                        ));
                    }
                    let w = fg_img.spec.width;
                    let h = fg_img.spec.height;
                    let px = u64::from(w) * u64::from(h);
                    let three_f32 = px.saturating_mul(48);
                    let fg_bytes = fg_img.spec.buffer_bytes_u64().map_err(AgentError::from)?;
                    let bg_bytes = bg_img.spec.buffer_bytes_u64().map_err(AgentError::from)?;
                    ctx.budget()
                        .check_alloc_bytes(
                            fg_bytes.saturating_add(bg_bytes).saturating_add(three_f32),
                        )
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;

                    let stage_mask = mask_for_dims(&base_mask, w, h, ctx.budget())?;
                    let fg_rgba = fg_img
                        .to_rgba_f32()
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    let bg_rgba = bg_img
                        .to_rgba_f32()
                        .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    let mut out_rgba = vec![[0.0f32; 4]; fg_rgba.len()];
                    let w_usize = w as usize;
                    for (idx_px, ((fg_px, bg_px), dst_px)) in
                        fg_rgba.iter().zip(&bg_rgba).zip(&mut out_rgba).enumerate()
                    {
                        let x = (idx_px % w_usize) as u32;
                        let y = (idx_px / w_usize) as u32;
                        let m_alpha = stage_mask.pixel_alpha_f32(x, y);
                        *dst_px = pd.compose_pixel_masked(*fg_px, *bg_px, m_alpha * *coverage);
                    }
                    drop(fg_rgba);
                    drop(bg_rgba);
                    let out = DecodedImage::from_rgba_f32(
                        bg_img.spec.clone(),
                        bg_img.capabilities,
                        &out_rgba,
                    )
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                    let counts = stage_mask.tile_counts();
                    total_stats.tiles_full += counts.full;
                    total_stats.tiles_partial_binary += counts.partial_binary;
                    total_stats.tiles_partial_alpha += counts.partial_alpha;
                    total_stats.tiles_empty_skipped += counts.empty;
                    total_stats.pixels_evaluated = total_stats.pixels_evaluated.saturating_add(px);
                    out
                }
            };
            last_id = Some(node.id.clone());
            node_outputs.insert(node.id.clone(), next_img);
        }

        if source_tapped && let Some(src_img) = source_opt.take() {
            node_outputs.insert("source".to_owned(), src_img);
        }
        let sink_key = last_id.ok_or_else(|| AgentError::internal("DAG produced no output"))?;
        (node_outputs, sink_key)
    };

    check_wall_timeout(started, ctx.budget())?;

    let resolved_output_path = output_path.map(Path::to_path_buf).or_else(|| {
        dag.sink
            .as_ref()
            .and_then(|s| s.path.as_deref().map(Path::new).map(Path::to_path_buf))
    });
    let has_exports = !validated.export_branches.is_empty();
    let emit_primary =
        !has_exports || output_path.is_some() || output_format.is_some() || dag.sink.is_some();
    if emit_primary && has_exports && validated.terminal_count > 1 {
        return Err(AgentError::schema_invalid(
            "cannot specify `--output`/`--out-format` or `sink` on a DAG with multiple terminal nodes",
            None,
            Some("Configure destination paths/formats directly inside `sinks`.".to_owned()),
        ));
    }

    let export_outcome = if has_exports {
        let dims_map: BTreeMap<String, (u32, u32)> = retained_images
            .iter()
            .map(|(k, img)| (k.clone(), (img.spec.width, img.spec.height)))
            .collect();
        let resolved_branches = resolve_export_branches(
            &validated.export_branches,
            &dims_map,
            input_label,
            if emit_primary {
                resolved_output_path.as_deref()
            } else {
                None
            },
        )?;
        Some(execute_export_branches(
            ExportRunInput {
                content_hash: &plan.content_hash,
                input_path: input_label,
                input_width: decoded_input_spec.width,
                input_height: decoded_input_spec.height,
                branches: &resolved_branches,
                images: &retained_images,
                source_meta: &source_meta,
                started,
            },
            ctx,
        )?)
    } else {
        None
    };

    if !emit_primary {
        let (manifest, first_spec) = export_outcome
            .ok_or_else(|| AgentError::internal("export branches produced no manifest"))?;
        let first = manifest
            .outputs
            .first()
            .ok_or_else(|| AgentError::internal("export manifest is empty"))?;
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        return Ok(RunReport {
            content_hash: plan.content_hash,
            input_spec: decoded_input_spec,
            output_spec: first_spec,
            output_format: first.format.clone(),
            output_path: first.path.clone(),
            output_bytes: first.bytes,
            output_sha256: first.sha256.clone(),
            io_snapshot,
            fused_stages: plan.fusion_plan.fused_stage_count,
            tiles_full: total_stats.tiles_full,
            tiles_partial_binary: total_stats.tiles_partial_binary,
            tiles_partial_alpha: total_stats.tiles_partial_alpha,
            tiles_empty_skipped: total_stats.tiles_empty_skipped,
            pixels_evaluated: total_stats.pixels_evaluated,
            elapsed_ms,
            manifest: Some(manifest),
        });
    }

    let current_img = retained_images
        .remove(&primary_key)
        .ok_or_else(|| AgentError::internal("DAG sink output missing"))?;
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
        input_spec: decoded_input_spec,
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
        manifest: export_outcome.map(|(m, _)| m),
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
    let ready = adapt_for_encode_inner(&decoded, target_fmt, ctx.budget(), true)?;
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
        resize_decoded(&decoded, pw, ph, target_fmt, ctx.budget())?
    };

    let mut ready = adapt_for_encode_inner(&preview_img, target_fmt, ctx.budget(), true)?;
    let mut encoded = ctx
        .img()
        .encode_bytes(&ready, target_fmt)
        .map_err(AgentError::from)?;

    if let Some(out_p) = output {
        std::fs::write(out_p, &encoded).map_err(|e| {
            AgentError::io(
                format!("failed to write preview `{}`: {e}", out_p.display()),
                false,
            )
        })?;
    }

    // If inline_base64 is requested and base64-encoded bytes exceed inline_cap, shrink once more
    // before marking truncated=true so MCP/CLI stdout never emits unbounded base64.
    let mut truncated = false;
    let mut out_base64 = None;
    if inline_base64 {
        let raw_cap = (inline_cap / 4) * 3;
        if encoded.len() > raw_cap {
            let shrunk_edge = (max_edge / 2).clamp(1, 64);
            let (sw, sh) = scaled_dims(decoded.spec.width, decoded.spec.height, shrunk_edge);
            if (sw, sh) != (preview_img.spec.width, preview_img.spec.height) {
                preview_img = resize_decoded(&decoded, sw, sh, target_fmt, ctx.budget())?;
                ready = adapt_for_encode_inner(&preview_img, target_fmt, ctx.budget(), true)?;
                encoded = ctx
                    .img()
                    .encode_bytes(&ready, target_fmt)
                    .map_err(AgentError::from)?;
            }
        }
        if encoded.len() <= raw_cap {
            out_base64 = Some(encode_base64(&encoded));
        } else {
            truncated = true;
        }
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

pub(crate) fn check_wall_timeout(started: Instant, budget: &ResourceBudget) -> AgentResult<()> {
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if elapsed_ms > budget.max_wall_ms {
        return Err(AgentError::timeout(budget.max_wall_ms, elapsed_ms));
    }
    Ok(())
}

fn check_decoded_against_budget(img: &DecodedImage, budget: &ResourceBudget) -> AgentResult<()> {
    budget.check_spec(&img.spec).map_err(AgentError::from)?;
    Ok(())
}

fn take_input_image(
    id: &str,
    source_opt: &mut Option<DecodedImage>,
    source_uses: &mut usize,
    node_outputs: &mut BTreeMap<String, DecodedImage>,
    remaining_uses: &mut BTreeMap<String, usize>,
) -> AgentResult<DecodedImage> {
    if id == "source" {
        *source_uses = source_uses.saturating_sub(1);
        if *source_uses == 0 {
            source_opt
                .take()
                .ok_or_else(|| AgentError::internal("DAG source image already consumed"))
        } else {
            source_opt
                .as_ref()
                .cloned()
                .ok_or_else(|| AgentError::internal("DAG source image missing"))
        }
    } else {
        let rem = remaining_uses.get_mut(id).ok_or_else(|| {
            AgentError::internal(format!("DAG input node `{id}` use counter missing"))
        })?;
        *rem = rem.saturating_sub(1);
        if *rem == 0 {
            node_outputs
                .remove(id)
                .ok_or_else(|| AgentError::internal(format!("DAG input `{id}` already consumed")))
        } else {
            node_outputs
                .get(id)
                .cloned()
                .ok_or_else(|| AgentError::internal(format!("DAG input `{id}` missing")))
        }
    }
}

fn mask_for_dims(base_mask: &Mask, w: u32, h: u32, budget: &ResourceBudget) -> AgentResult<Mask> {
    if base_mask.dims() == (w, h) {
        Ok(base_mask.clone())
    } else {
        Mask::new_full((w, h), AlphaPrecision::U8, budget).map_err(AgentError::from)
    }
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
    dst.tiles_empty_skipped += src.tiles_empty_skipped;
    dst.pixels_evaluated = dst.pixels_evaluated.saturating_add(src.pixels_evaluated);
}

pub(crate) fn resolve_output_format(
    explicit: Option<&str>,
    sink_fmt: Option<&str>,
    path: Option<&Path>,
    default_fmt: CodecFormat,
) -> AgentResult<CodecFormat> {
    if let Some(id) = explicit.or(sink_fmt) {
        return CodecFormat::from_id(id).ok_or_else(|| {
            AgentError::unsupported(
                format!("unknown or unsupported output format `{id}`"),
                Some(
                    "Use one of: png, qoi, pnm, tiff, webp, exr, gif, dng, bmp, tga, hdr, ico, avif."
                        .to_owned(),
                ),
            )
        });
    }
    if let Some(ext) = path.and_then(|p| p.extension()).and_then(|s| s.to_str()) {
        return CodecFormat::from_id(ext).ok_or_else(|| {
            AgentError::unsupported(
                format!("unknown or unsupported output extension `.{ext}`"),
                Some("Use a supported extension (png, qoi, pnm, tiff, webp, exr, gif, bmp, tga, hdr, ico, avif) or pass `--out-format`.".to_owned()),
            )
        });
    }
    Ok(default_fmt)
}

pub(crate) fn adapt_for_encode(
    img: &DecodedImage,
    target: CodecFormat,
    budget: &ResourceBudget,
) -> AgentResult<DecodedImage> {
    adapt_for_encode_inner(img, target, budget, false)
}

fn should_encode_linear_to_srgb(
    src: &ImageSpec,
    target_fmt: PixelFormat,
    target: CodecFormat,
) -> bool {
    matches!(src.format.sample_type, SampleType::F16 | SampleType::F32)
        && target_fmt.sample_type == SampleType::U8
        && !matches!(target, CodecFormat::Exr | CodecFormat::Hdr)
        && src.color.primaries == Primaries::Srgb
        && src.color.transfer == TransferFn::Linear
        && src.color.icc_profile.is_none()
        && src.color.cicp.is_none()
}

fn adapt_for_encode_inner(
    img: &DecodedImage,
    target: CodecFormat,
    budget: &ResourceBudget,
    encode_linear_to_srgb: bool,
) -> AgentResult<DecodedImage> {
    let policy = target.as_descriptor().encode_policy;
    let needs_convert = !policy.accepts(img.spec.format);

    if !needs_convert {
        // Sub-16-bit `U16` samples (e.g. 10-bit AVIF in `0..=1023`) must be scaled to
        // full-range `BitDepth::B16` for PNG/PNM/TIFF/farbfeld encoders, which expect `0..=65535`.
        if policy.requires_full_range_u16()
            && img.spec.format.sample_type == SampleType::U16
            && img.spec.format.bit_depth != BitDepth::B16
        {
            let target_fmt = PixelFormat::new(
                img.spec.format.layout,
                SampleType::U16,
                BitDepth::B16,
                false,
            )
            .map_err(AgentError::from)?;
            let mut target_spec = ImageSpec::new(img.spec.width, img.spec.height, target_fmt)
                .map_err(AgentError::from)?;
            target_spec.color = img.spec.color.clone();
            target_spec.frame_count = 1;
            let img_bytes = img.spec.buffer_bytes_u64().map_err(AgentError::from)?;
            let out_bytes = target_spec.buffer_bytes_u64().map_err(AgentError::from)?;
            budget
                .check_alloc_bytes(img_bytes.saturating_add(out_bytes))
                .map_err(AgentError::from)?;
            let bits = u32::from(img.spec.format.bit_depth.bits().clamp(1, 16));
            let src_max = (1u64 << bits) - 1;
            let mut scaled = Vec::with_capacity(img.data.len());
            for chunk in img.data.as_chunks::<2>().0 {
                let v = u64::from(u16::from_ne_bytes([chunk[0], chunk[1]])).min(src_max);
                let s = ((v * 65_535 + src_max / 2) / src_max) as u16;
                scaled.extend_from_slice(&s.to_ne_bytes());
            }
            return DecodedImage::new(target_spec, DecodeCapabilities::default(), scaled)
                .map_err(AgentError::from);
        }
        return Ok(img.clone());
    }

    let px = u64::from(img.spec.width)
        .checked_mul(u64::from(img.spec.height))
        .ok_or_else(|| AgentError::from(ImgError::overflow("adapt_pixels", None, None)))?;
    let f32_bytes = px
        .checked_mul(16)
        .ok_or_else(|| AgentError::from(ImgError::overflow("adapt_f32_bytes", None, None)))?;

    let target_fmt = policy.fallback_format(img.spec.format);
    let mut target_spec =
        ImageSpec::new(img.spec.width, img.spec.height, target_fmt).map_err(AgentError::from)?;
    target_spec.color = ColorInfo {
        alpha: if target_fmt.layout.has_alpha() && img.spec.format.layout.has_alpha() {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        },
        ..img.spec.color.clone()
    };
    target_spec.frame_count = 1;
    let out_bytes = target_spec.buffer_bytes_u64().map_err(AgentError::from)?;
    let img_bytes = img.spec.buffer_bytes_u64().map_err(AgentError::from)?;

    budget
        .check_alloc_bytes(
            img_bytes
                .saturating_add(f32_bytes)
                .saturating_add(out_bytes),
        )
        .map_err(AgentError::from)?;

    let mut rgba = img.to_rgba_f32().map_err(AgentError::from)?;
    if encode_linear_to_srgb && should_encode_linear_to_srgb(&img.spec, target_fmt, target) {
        linear_to_srgb_span_inplace(&mut rgba);
        target_spec.color.transfer = TransferFn::Srgb;
    }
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
    target: CodecFormat,
    budget: &ResourceBudget,
) -> AgentResult<DecodedImage> {
    let src_px = u64::from(decoded.spec.width)
        .checked_mul(u64::from(decoded.spec.height))
        .ok_or_else(|| AgentError::from(ImgError::overflow("resize_src_px", None, None)))?;
    let dst_px = u64::from(dst_w)
        .checked_mul(u64::from(dst_h))
        .ok_or_else(|| AgentError::from(ImgError::overflow("resize_dst_px", None, None)))?;
    let src_f32 = src_px
        .checked_mul(16)
        .ok_or_else(|| AgentError::from(ImgError::overflow("resize_src_f32", None, None)))?;
    let dst_f32 = dst_px
        .checked_mul(16)
        .ok_or_else(|| AgentError::from(ImgError::overflow("resize_dst_f32", None, None)))?;
    let dec_bytes = decoded.spec.buffer_bytes_u64().map_err(AgentError::from)?;
    let mut spec = ImageSpec::new(dst_w, dst_h, PixelFormat::RGBA8).map_err(AgentError::from)?;
    spec.color = decoded.spec.color.clone();
    let out_bytes = spec.buffer_bytes_u64().map_err(AgentError::from)?;

    let sp = SpatialOp::BilinearResize {
        dst_width: dst_w,
        dst_height: dst_h,
        border: libimg_ops::BorderMode::Clamp,
    };
    let scratch = CpuBackend::new_safe()
        .spatial_op_scratch_bytes(decoded.spec.width, decoded.spec.height, &sp, 1)
        .map_err(AgentError::from)?;
    let alloc_total = src_f32
        .saturating_add(dst_f32)
        .saturating_add(scratch)
        .saturating_add(out_bytes);
    budget
        .check_alloc_bytes(dec_bytes.saturating_add(alloc_total))
        .map_err(AgentError::from)?;

    let rgba = decoded.to_rgba_f32().map_err(AgentError::from)?;
    let (rw, rh, mut resized) = sp
        .apply_rgba_f32(decoded.spec.width, decoded.spec.height, &rgba)
        .map_err(AgentError::from)?;
    drop(rgba);
    if (rw, rh) != (dst_w, dst_h) {
        spec.width = rw;
        spec.height = rh;
    }
    if should_encode_linear_to_srgb(&decoded.spec, PixelFormat::RGBA8, target) {
        linear_to_srgb_span_inplace(&mut resized);
        spec.color.transfer = TransferFn::Srgb;
    }
    DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), &resized)
        .map_err(AgentError::from)
}

pub(crate) fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_decoded_budgets_resample_scratch() {
        // 1x2 RGBA8 -> 4096x1: dec(8) + src_f32(32) + dst_f32(65_536) + out(16_384) = 81_960 B,
        // which fits in 90_000 B, but bilinear ring + x_table scratch adds ~196 KiB.
        let spec = ImageSpec::new(1, 2, PixelFormat::RGBA8).unwrap();
        let img = DecodedImage::new(spec, DecodeCapabilities::default(), vec![128u8; 8]).unwrap();
        let budget = ResourceBudget {
            max_live_bytes: 90_000,
            ..ResourceBudget::default()
        };
        let err = resize_decoded(&img, 4096, 1, CodecFormat::Png, &budget).unwrap_err();
        assert_eq!(err.code.as_ref(), "BUDGET_EXCEEDED", "got {err:?}");
    }

    #[test]
    fn encode_base64_handles_all_remainder_lengths() {
        // RFC 4648 section 10 vectors covering empty input and remainders 0, 1, and 2.
        for (input, expected) in [
            (b"".as_slice(), ""),
            (b"f".as_slice(), "Zg=="),
            (b"fo".as_slice(), "Zm8="),
            (b"foo".as_slice(), "Zm9v"),
            (b"foob".as_slice(), "Zm9vYg=="),
            (b"fooba".as_slice(), "Zm9vYmE="),
            (b"foobar".as_slice(), "Zm9vYmFy"),
        ] {
            assert_eq!(encode_base64(input), expected);
        }
    }

    #[test]
    fn adapt_for_encode_jpeg_preserves_native_u8_and_converts_others() {
        let budget = ResourceBudget::default();
        let gray_alpha8 = PixelFormat::new(
            ChannelLayout::GrayAlpha,
            SampleType::U8,
            BitDepth::B8,
            false,
        )
        .unwrap();
        for (fmt, expected, val) in [
            (PixelFormat::GRAY8, PixelFormat::GRAY8, 120u8),
            (PixelFormat::RGB8, PixelFormat::RGB8, 120u8),
            (PixelFormat::RGBA8, PixelFormat::RGBA8, 120u8),
            (gray_alpha8, PixelFormat::GRAY8, 120u8),
            (PixelFormat::GRAY16, PixelFormat::GRAY8, 0x80u8),
            (PixelFormat::RGBA16, PixelFormat::RGB8, 0x80u8),
        ] {
            let spec = ImageSpec::new(3, 2, fmt).unwrap();
            let len = spec.buffer_bytes().unwrap();
            let img =
                DecodedImage::new(spec, DecodeCapabilities::default(), vec![val; len]).unwrap();
            let adapted = adapt_for_encode(&img, CodecFormat::Jpeg, &budget).unwrap();
            assert_eq!(adapted.spec.format, expected, "from {fmt:?}");
            if fmt != expected && !expected.layout.has_alpha() {
                assert_eq!(adapted.spec.color.alpha, AlphaMode::Opaque);
            }
            let jpg = libimg_codec::encode_format(&adapted, CodecFormat::Jpeg).unwrap();
            assert_eq!(&jpg[..2], &[0xFF, 0xD8]);
        }
    }

    #[test]
    fn convert_adapt_encodes_untagged_linear_f32_to_srgb_u8_only() {
        let budget = ResourceBudget::default();
        let mut spec = ImageSpec::new(2, 1, PixelFormat::RGBA_F32).unwrap();
        spec.color = ColorInfo {
            primaries: Primaries::Srgb,
            transfer: TransferFn::Linear,
            alpha: AlphaMode::Opaque,
            cicp: None,
            icc_profile: None,
        };
        let px = [[0.18f32, 0.18, 0.18, 1.0], [0.0, 0.5, 1.0, 1.0]];
        let img =
            DecodedImage::from_rgba_f32(spec.clone(), DecodeCapabilities::default(), &px).unwrap();

        // convert/preview path encodes untagged linear sRGB float -> sRGB U8 (~117, not 46).
        let srgb_jpg = adapt_for_encode_inner(&img, CodecFormat::Jpeg, &budget, true).unwrap();
        assert_eq!(srgb_jpg.spec.format, PixelFormat::RGB8);
        assert_eq!(srgb_jpg.spec.color.transfer, TransferFn::Srgb);
        assert!(
            (i32::from(srgb_jpg.data[0]) - 117).abs() <= 1,
            "got {}",
            srgb_jpg.data[0]
        );
        assert_eq!(srgb_jpg.data[3], 0);
        assert!(
            (i32::from(srgb_jpg.data[4]) - 188).abs() <= 1,
            "got {}",
            srgb_jpg.data[4]
        );
        assert_eq!(srgb_jpg.data[5], 255);

        // Raw adapt_for_encode (run_dag / ExportColorSpace::Source) stays unchanged.
        let raw_jpg = adapt_for_encode(&img, CodecFormat::Jpeg, &budget).unwrap();
        assert_eq!(raw_jpg.spec.color.transfer, TransferFn::Linear);
        assert_eq!(raw_jpg.data[0], 46);

        // EXR stays linear RGBA_F32.
        let exr = adapt_for_encode_inner(&img, CodecFormat::Exr, &budget, true).unwrap();
        assert_eq!(exr.spec.format, PixelFormat::RGBA_F32);
        assert_eq!(exr.spec.color.transfer, TransferFn::Linear);

        // ICC-tagged and CICP-tagged linear inputs are not silently re-encoded.
        let mut icc_spec = spec.clone();
        icc_spec.color.icc_profile = Some(vec![0u8; 16].into());
        let icc_img =
            DecodedImage::from_rgba_f32(icc_spec, DecodeCapabilities::default(), &px).unwrap();
        let icc_out = adapt_for_encode_inner(&icc_img, CodecFormat::Jpeg, &budget, true).unwrap();
        assert_eq!(icc_out.spec.color.transfer, TransferFn::Linear);
        assert_eq!(icc_out.data[0], 46);

        let mut cicp_spec = spec;
        cicp_spec.color.cicp = Some(libimg_core::Cicp {
            color_primaries: 1,
            transfer_characteristics: 8,
            matrix_coefficients: 0,
            full_range: true,
        });
        let cicp_img =
            DecodedImage::from_rgba_f32(cicp_spec, DecodeCapabilities::default(), &px).unwrap();
        let cicp_out = adapt_for_encode_inner(&cicp_img, CodecFormat::Jpeg, &budget, true).unwrap();
        assert_eq!(cicp_out.spec.color.transfer, TransferFn::Linear);
        assert_eq!(cicp_out.data[0], 46);

        // resize_decoded encodes to sRGB for JPEG preview, stays linear for EXR preview.
        let prev_jpg = resize_decoded(&img, 1, 1, CodecFormat::Jpeg, &budget).unwrap();
        assert_eq!(prev_jpg.spec.color.transfer, TransferFn::Srgb);
        let prev_exr = resize_decoded(&img, 1, 1, CodecFormat::Exr, &budget).unwrap();
        assert_eq!(prev_exr.spec.color.transfer, TransferFn::Linear);
    }
}
