use std::collections::BTreeMap;
use std::path::Path;

use libimg_codec::PREFLIGHT_HEADER_WINDOW;
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use libimg_hal::CpuBackend;
use libimg_io::{ByteSource, FileSource, RangeCoalescer, SliceSource};
use libimg_ir::CompiledDagStage;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::config::AgentContext;
use crate::dag::{DagDocument, DagMaskSpec, ParsedDagOp, ValidatedDag};
use crate::error::{AgentError, AgentResult, remediation_for_budget_kind};
use crate::export::{PlannedExportOutput, resolve_export_branches};
use crate::probe::{DetailedProbe, ProbeReport, StreamingTrap, probe_source_detailed};

/// Cap on mask tile allocations inside `dry_run()` (`4096` tiles = `16 MiB` U8 mask max)
/// so oversized headers never cause large planner allocations.
const PLANNER_MASK_TILE_CAP: u64 = 4_096;
/// Hard byte cap on planner mask materialization (`16 MiB`).
const PLANNER_MASK_BYTES_CAP: u64 = 16 * 1024 * 1024;

/// Summary of a fused stage inside the compiled `OpChain` / `DagGraph`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FusedStageSummary {
    pub stage_index: usize,
    pub kind: String,
    pub raw_ops: Vec<String>,
    pub compiled_micro_stages: usize,
    pub halo_radius: (u32, u32),
}

/// Summary of `OpChain` algebraic fusion across the DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FusionPlan {
    pub raw_op_count: usize,
    pub fused_stage_count: usize,
    pub stages: Vec<FusedStageSummary>,
}

/// Backward halo and sparse tile culling summary produced by `dry_run()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HaloPlan {
    pub total_halo_radius: (u32, u32),
    pub stage_halos: Vec<(u32, u32)>,
    pub total_source_tiles: usize,
    pub required_source_tiles: usize,
    pub skipped_source_tiles: usize,
    pub active_tile_fraction: f64,
    pub active_bbox: Option<[u32; 4]>,
}

/// Pass/fail verdict returned by zero-pixel [`dry_run`] against [`ResourceBudget`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BudgetVerdict {
    Pass,
    Fail {
        violations: Vec<AgentError>,
        remediations: Vec<String>,
    },
}

impl BudgetVerdict {
    #[inline]
    pub fn is_pass(&self) -> bool {
        matches!(self, Self::Pass)
    }

    pub fn first_error(&self) -> Option<&AgentError> {
        match self {
            Self::Pass => None,
            Self::Fail { violations, .. } => violations.first(),
        }
    }
}

/// Complete zero-pixel execution plan emitted by [`dry_run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DryRunPlan {
    pub schema_version: String,
    pub content_hash: String,
    pub input_probe: Option<ProbeReport>,
    #[schemars(with = "crate::schema::ImageSpecSchema")]
    pub input_spec: ImageSpec,
    #[schemars(with = "crate::schema::ImageSpecSchema")]
    pub output_spec: ImageSpec,
    pub fusion_plan: FusionPlan,
    pub halo_plan: HaloPlan,
    pub peak_live_bytes: u64,
    pub total_alloc_bytes: u64,
    pub estimated_bytes_read: u64,
    pub estimated_range_requests: u64,
    pub active_tile_fraction: f64,
    pub chosen_backend: String,
    pub streaming_traps: Vec<StreamingTrap>,
    pub verdict: BudgetVerdict,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub export_outputs: Vec<PlannedExportOutput>,
}

/// Zero-pixel planner entry point for a [`DagDocument`] and optional source file path.
pub fn dry_run_path(
    dag: &DagDocument,
    input_path_override: Option<&Path>,
    ctx: &AgentContext,
) -> AgentResult<DryRunPlan> {
    if let Some(path) = input_path_override {
        let source = FileSource::open(path).map_err(|e| {
            AgentError::io(
                format!("failed to open `{}` for dry_run: {e}", path.display()),
                false,
            )
        })?;
        return dry_run_inner(dag, Some(&source), Some(path), ctx);
    }
    if let Some(src_spec) = &dag.source
        && let Some(ref p) = src_spec.path
    {
        let source = FileSource::open(Path::new(p)).map_err(|e| {
            AgentError::io(
                format!("failed to open DAG source `{p}` for dry_run: {e}"),
                false,
            )
        })?;
        return dry_run_inner(dag, Some(&source), Some(Path::new(p)), ctx);
    }
    dry_run_inner(dag, None, None, ctx)
}

/// Zero-pixel planner entry point for a [`DagDocument`] and optional in-memory bytes.
pub fn dry_run_bytes(
    dag: &DagDocument,
    input_bytes: Option<&[u8]>,
    ctx: &AgentContext,
) -> AgentResult<DryRunPlan> {
    match input_bytes {
        Some(bytes) => {
            let src = SliceSource::new(bytes);
            dry_run(dag, Some(&src), ctx)
        }
        None => dry_run(dag, None, ctx),
    }
}

/// Execute full zero-pixel DAG validation, backward halo/ROI inference, `OpChain` fusion,
/// analytical memory/I/O estimation, and [`BudgetVerdict`] evaluation (`0` pixel bytes decoded).
pub fn dry_run(
    dag: &DagDocument,
    source: Option<&dyn ByteSource>,
    ctx: &AgentContext,
) -> AgentResult<DryRunPlan> {
    dry_run_inner(dag, source, None, ctx)
}

pub(crate) fn dry_run_inner(
    dag: &DagDocument,
    source: Option<&dyn ByteSource>,
    input_path_override: Option<&Path>,
    ctx: &AgentContext,
) -> AgentResult<DryRunPlan> {
    let budget = ctx.budget();
    budget.validate().map_err(AgentError::from)?;

    let validated = dag.validate(ctx)?;

    let probed: Option<DetailedProbe> = match source {
        Some(src) => Some(probe_source_detailed(src, ctx, true)?),
        None => None,
    };

    let ResolvedInputModel {
        spec: input_spec,
        caps: input_caps,
        source_len,
        header_bytes_read,
        streaming_traps,
        input_probe,
    } = resolve_input_model(dag, probed.as_ref())?;

    let stage_summary =
        compute_stage_summary(&input_spec, &validated, dag, input_path_override, budget)?;
    let output_spec = stage_summary.output_spec.clone();

    let compiled_dag = validated.ir_dag.compile(budget).map_err(AgentError::from)?;
    let fusion_plan = build_fusion_plan(&validated, &compiled_dag.stages);

    let stage_halos: Vec<(u32, u32)> = compiled_dag
        .stages
        .iter()
        .map(|s| s.halo_radius())
        .collect();
    let total_halo_radius = stage_halos
        .iter()
        .fold((0u32, 0u32), |(ax, ay), &(hx, hy)| {
            (ax.saturating_add(hx), ay.saturating_add(hy))
        });

    let (halo_plan, coalesced_span_count) = compute_halo_plan(HaloPlanInput {
        dag,
        compiled_dag: &compiled_dag,
        input_spec: &input_spec,
        caps: &input_caps,
        source_len,
        stage_halos: &stage_halos,
        total_halo_radius,
        budget,
    })?;

    let active_tile_fraction = halo_plan.active_tile_fraction;
    let estimates = compute_analytical_estimates(EstimateInput {
        input_spec: &input_spec,
        stage_summary: &stage_summary,
        caps: &input_caps,
        probed: probed.as_ref(),
        source_len,
        header_bytes_read,
        active_tile_fraction,
        coalesced_span_count,
    });

    let verdict = evaluate_budget_verdict(
        budget,
        &stage_summary,
        probed.as_ref(),
        &halo_plan,
        &estimates,
    );

    let caps = ctx.backend().capabilities;
    let chosen_backend = format!("cpu:{:?}", caps.level).to_ascii_lowercase();

    Ok(DryRunPlan {
        schema_version: crate::dag::DAG_SCHEMA_VERSION.to_owned(),
        content_hash: validated.content_hash,
        input_probe,
        input_spec,
        output_spec,
        fusion_plan,
        halo_plan,
        peak_live_bytes: estimates.peak_live_bytes,
        total_alloc_bytes: estimates.total_alloc_bytes,
        estimated_bytes_read: estimates.estimated_bytes_read,
        estimated_range_requests: estimates.estimated_range_requests,
        active_tile_fraction,
        chosen_backend,
        streaming_traps,
        export_outputs: stage_summary.export_outputs,
        verdict,
    })
}

struct ResolvedInputModel {
    spec: ImageSpec,
    caps: DecodeCapabilities,
    source_len: Option<u64>,
    header_bytes_read: u64,
    streaming_traps: Vec<StreamingTrap>,
    input_probe: Option<ProbeReport>,
}

fn resolve_input_model(
    dag: &DagDocument,
    probed: Option<&DetailedProbe>,
) -> AgentResult<ResolvedInputModel> {
    if let Some(p) = probed {
        let width = p
            .preflight
            .width
            .or_else(|| dag.source.as_ref().and_then(|s| s.width))
            .ok_or_else(|| {
                AgentError::schema_invalid(
                    "unable to determine image width from 64 KiB header probe; supply source.width",
                    None,
                    Some("Provide `source.width` and `source.height` or use a format with leading header metadata.".to_owned()),
                )
            })?;
        let height = p
            .preflight
            .height
            .or_else(|| dag.source.as_ref().and_then(|s| s.height))
            .ok_or_else(|| {
                AgentError::schema_invalid(
                    "unable to determine image height from 64 KiB header probe; supply source.height",
                    None,
                    Some("Provide `source.width` and `source.height` or use a format with leading header metadata.".to_owned()),
                )
            })?;
        let bit_depth =
            BitDepth::new(p.capabilities.max_bit_depth.clamp(1, 32)).map_err(AgentError::from)?;
        let sample_type = if bit_depth.bits() > 16 {
            SampleType::F32
        } else if bit_depth.bits() > 8 {
            SampleType::U16
        } else {
            SampleType::U8
        };
        let format = PixelFormat::new(ChannelLayout::Rgba, sample_type, bit_depth, false)
            .map_err(AgentError::from)?;
        let mut spec = ImageSpec::new(width, height, format).map_err(AgentError::from)?;
        spec.frame_count = p.preflight.frames.max(1);
        spec.color = ColorInfo {
            alpha: AlphaMode::Straight,
            ..ColorInfo::srgb()
        };
        return Ok(ResolvedInputModel {
            spec,
            caps: p.capabilities,
            source_len: p.report.source_len,
            header_bytes_read: p.report.bytes_read,
            streaming_traps: p.report.streaming_traps.clone(),
            input_probe: Some(p.report.clone()),
        });
    }

    let Some(ref src_spec) = dag.source else {
        return Err(AgentError::invalid_input(
            "dry_run requires either an input image (`--input`) or `source.width`/`source.height` in the DAG",
            Some("Pass `--input <path>` or set `source.width` and `source.height`.".to_owned()),
        ));
    };
    let width = src_spec.width.ok_or_else(|| {
        AgentError::invalid_input(
            "DAG `source.width` is required when no `--input` image is provided",
            None,
        )
    })?;
    let height = src_spec.height.ok_or_else(|| {
        AgentError::invalid_input(
            "DAG `source.height` is required when no `--input` image is provided",
            None,
        )
    })?;
    let spec = ImageSpec::new(width, height, PixelFormat::RGBA8).map_err(AgentError::from)?;
    Ok(ResolvedInputModel {
        spec,
        caps: DecodeCapabilities::default(),
        source_len: None,
        header_bytes_read: 0,
        streaming_traps: Vec::new(),
        input_probe: None,
    })
}

struct StageSummary {
    output_spec: ImageSpec,
    peak_width: u32,
    peak_height: u32,
    peak_pixels: u64,
    peak_stage_live_bytes: u64,
    total_stage_alloc_bytes: u64,
    overflowed: bool,
    export_outputs: Vec<PlannedExportOutput>,
}

fn compute_stage_summary(
    input_spec: &ImageSpec,
    validated: &ValidatedDag,
    dag: &DagDocument,
    input_path_override: Option<&Path>,
    budget: &ResourceBudget,
) -> AgentResult<StageSummary> {
    let bpp = u64::try_from(input_spec.format.bytes_per_pixel().unwrap_or(4)).unwrap_or(4);
    let mut node_dims: BTreeMap<String, (u32, u32, u64)> = BTreeMap::new();
    let in_px = u64::from(input_spec.width).saturating_mul(u64::from(input_spec.height));
    let in_raster = input_spec.buffer_bytes_u64().unwrap_or(u64::MAX);
    node_dims.insert(
        "source".to_owned(),
        (input_spec.width, input_spec.height, in_raster),
    );

    let mut remaining_uses: BTreeMap<String, usize> = BTreeMap::new();
    let mut source_uses = 0usize;
    for node in &validated.ordered_nodes {
        remaining_uses.insert(node.id.clone(), node.out_degree);
        for inp in &node.inputs {
            if inp == "source" {
                source_uses += 1;
            }
        }
    }
    if validated.export_branches.iter().any(|b| b.from == "source") {
        source_uses += 1;
    }

    let mut peak_w = input_spec.width;
    let mut peak_h = input_spec.height;
    let mut peak_px = in_px;
    let mut peak_stage_live_bytes = in_raster;
    let mut total_stage_alloc_bytes = in_raster;
    let mut overflowed = false;

    let mut prev_point_node: Option<String> = None;
    let mut last_dims = (input_spec.width, input_spec.height);

    for node in &validated.ordered_nodes {
        let mut live_inputs_bytes = 0u64;
        for (k, v) in &node_dims {
            let keep = if k == "source" {
                source_uses > 0
            } else {
                remaining_uses.get(k).copied().unwrap_or(0) > 0
            };
            if keep {
                live_inputs_bytes = live_inputs_bytes.saturating_add(v.2);
            }
        }

        let (out_w, out_h, stage_extra_live, stage_alloc) = match &node.parsed {
            ParsedDagOp::Point(_) => {
                let (iw, ih, _) = node_dims[&node.inputs[0]];
                let px = u64::from(iw).checked_mul(u64::from(ih)).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                let f32_bytes = px.checked_mul(16).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                let is_fused_with_prev = prev_point_node
                    .as_deref()
                    .is_some_and(|pid| node.inputs.len() == 1 && node.inputs[0] == pid)
                    && validated
                        .ordered_nodes
                        .iter()
                        .find(|n| Some(n.id.as_str()) == prev_point_node.as_deref())
                        .is_some_and(|n| n.out_degree == 1);
                prev_point_node = Some(node.id.clone());
                if is_fused_with_prev {
                    (iw, ih, f32_bytes, 0)
                } else {
                    (iw, ih, f32_bytes, f32_bytes)
                }
            }
            ParsedDagOp::Stencil(_) => {
                prev_point_node = None;
                let (iw, ih, _) = node_dims[&node.inputs[0]];
                let px = u64::from(iw).checked_mul(u64::from(ih)).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                // Stencil holds `current_img` + `rgba` (16 B/px) + `out_rgba` (16 B/px).
                let two_f32 = px.checked_mul(32).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                (iw, ih, two_f32, two_f32)
            }
            ParsedDagOp::Spatial(sp) => {
                prev_point_node = None;
                let (iw, ih, _) = node_dims[&node.inputs[0]];
                let (rw, rh) = sp
                    .output_dims(iw, ih)
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                let src_px = u64::from(iw).checked_mul(u64::from(ih)).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                let dst_px = u64::from(rw).checked_mul(u64::from(rh)).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                // Spatial holds `current_img` + `src_rgba` (16 B/px) + `dst_rgba` (16 B/px) +
                // transient separable ring/tap-table scratch.
                let src_f32 = src_px.checked_mul(16).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                let dst_f32 = dst_px.checked_mul(16).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                let scratch = CpuBackend::new_safe()
                    .spatial_op_scratch_bytes(iw, ih, sp, 1)
                    .unwrap_or_else(|_| {
                        overflowed = true;
                        u64::MAX
                    });
                let total_f32 = src_f32
                    .checked_add(dst_f32)
                    .and_then(|v| v.checked_add(scratch))
                    .unwrap_or_else(|| {
                        overflowed = true;
                        u64::MAX
                    });
                (rw, rh, total_f32, total_f32)
            }
            ParsedDagOp::Geometry(tf) => {
                prev_point_node = None;
                let (iw, ih, _) = node_dims[&node.inputs[0]];
                let plan = libimg_ops::plan_geometry(iw, ih, tf, budget)
                    .map_err(|e| AgentError::from(e).with_node_id(&node.id))?;
                let (cw, ch) = plan.canvas_dims();
                peak_w = peak_w.max(cw);
                peak_h = peak_h.max(ch);
                peak_px = peak_px.max(u64::from(cw).saturating_mul(u64::from(ch)));
                let (rw, rh) = plan.output_dims();
                let src_f32 = u64::from(iw)
                    .checked_mul(u64::from(ih))
                    .and_then(|px| px.checked_mul(16))
                    .unwrap_or_else(|| {
                        overflowed = true;
                        u64::MAX
                    });
                let dst_f32 = plan.output_bytes();
                let scratch = plan.scratch_bytes();
                let dst_raster = u64::from(rw)
                    .checked_mul(u64::from(rh))
                    .and_then(|px| px.checked_mul(bpp))
                    .unwrap_or_else(|| {
                        overflowed = true;
                        u64::MAX
                    });
                let (extra_live, alloc) =
                    if plan.is_identity_warp() && plan.output_rect().fits_in(iw, ih) {
                        let crop_live = src_f32.checked_add(dst_raster).unwrap_or_else(|| {
                            overflowed = true;
                            u64::MAX
                        });
                        (crop_live, crop_live)
                    } else {
                        let exec_live = src_f32
                            .checked_add(dst_f32)
                            .and_then(|v| v.checked_add(scratch))
                            .unwrap_or_else(|| {
                                overflowed = true;
                                u64::MAX
                            });
                        let pack_live = dst_f32.checked_add(dst_raster).unwrap_or_else(|| {
                            overflowed = true;
                            u64::MAX
                        });
                        let total = exec_live.checked_add(dst_raster).unwrap_or_else(|| {
                            overflowed = true;
                            u64::MAX
                        });
                        (exec_live.max(pack_live), total)
                    };
                (rw, rh, extra_live, alloc)
            }
            ParsedDagOp::ApplyStyle(op) => {
                prev_point_node = None;
                let (iw, ih, _) = node_dims[&node.inputs[0]];
                let px = u64::from(iw).checked_mul(u64::from(ih)).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                let src_f32 = px.checked_mul(16).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                let scratch = op.peak_scratch_bytes(iw, ih).unwrap_or_else(|_| {
                    overflowed = true;
                    u64::MAX
                });
                let dst_raster = px.checked_mul(bpp).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                let extra_live =
                    src_f32
                        .checked_add(scratch.max(dst_raster))
                        .unwrap_or_else(|| {
                            overflowed = true;
                            u64::MAX
                        });
                let alloc = src_f32
                    .checked_add(scratch)
                    .and_then(|v| v.checked_add(dst_raster))
                    .unwrap_or_else(|| {
                        overflowed = true;
                        u64::MAX
                    });
                (iw, ih, extra_live, alloc)
            }
            ParsedDagOp::PorterDuff(_, _) => {
                prev_point_node = None;
                let (fw, fh, _) = node_dims[&node.inputs[0]];
                let (bw, bh, _) = node_dims[&node.inputs[1]];
                if (fw, fh) != (bw, bh) {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "Porter-Duff node `{}` input dimensions mismatch: fg is {}x{}, bg is {}x{}",
                            node.id, fw, fh, bw, bh
                        ),
                        Some(node.id.clone()),
                        Some(
                            "Ensure both Porter-Duff inputs have identical dimensions.".to_owned(),
                        ),
                    ));
                }
                let px = u64::from(fw).checked_mul(u64::from(fh)).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                // Holds fg_img + bg_img + fg_rgba + bg_rgba + out_rgba (48 B/px f32).
                let three_f32 = px.checked_mul(48).unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
                (fw, fh, three_f32, three_f32)
            }
        };

        let out_px = u64::from(out_w)
            .checked_mul(u64::from(out_h))
            .unwrap_or_else(|| {
                overflowed = true;
                u64::MAX
            });
        let out_raster = out_px.checked_mul(bpp).unwrap_or_else(|| {
            overflowed = true;
            u64::MAX
        });

        peak_w = peak_w.max(out_w);
        peak_h = peak_h.max(out_h);
        peak_px = peak_px.max(out_px);
        let stage_live = live_inputs_bytes
            .checked_add(stage_extra_live)
            .unwrap_or_else(|| {
                overflowed = true;
                u64::MAX
            });
        peak_stage_live_bytes = peak_stage_live_bytes.max(stage_live);
        total_stage_alloc_bytes = total_stage_alloc_bytes
            .checked_add(stage_alloc)
            .unwrap_or_else(|| {
                overflowed = true;
                u64::MAX
            });

        for inp in &node.inputs {
            if inp == "source" {
                source_uses = source_uses.saturating_sub(1);
            } else if let Some(rem) = remaining_uses.get_mut(inp) {
                *rem = rem.saturating_sub(1);
            }
        }
        node_dims.insert(node.id.clone(), (out_w, out_h, out_raster));
        last_dims = (out_w, out_h);
    }

    let mut out_fmt = input_spec.format;
    if let Some(ref sink) = dag.sink
        && let Some(ref fmt) = sink.format
        && matches!(fmt.to_ascii_lowercase().as_str(), "qoi" | "webp" | "gif")
    {
        out_fmt = PixelFormat::RGBA8;
    }

    let mut output_spec =
        ImageSpec::new(last_dims.0, last_dims.1, out_fmt).map_err(AgentError::from)?;
    output_spec.color = input_spec.color.clone();
    output_spec.frame_count = input_spec.frame_count;

    let out_raster_bytes = output_spec.buffer_bytes_u64().unwrap_or_else(|_| {
        overflowed = true;
        u64::MAX
    });
    peak_stage_live_bytes = peak_stage_live_bytes.max(out_raster_bytes);
    total_stage_alloc_bytes = total_stage_alloc_bytes
        .checked_add(out_raster_bytes)
        .unwrap_or_else(|| {
            overflowed = true;
            u64::MAX
        });

    let mut export_outputs = Vec::new();
    if !validated.export_branches.is_empty() {
        let dims_only: BTreeMap<String, (u32, u32)> = node_dims
            .iter()
            .map(|(k, &(w, h, _))| (k.clone(), (w, h)))
            .collect();
        let src_path = input_path_override.or_else(|| {
            dag.source
                .as_ref()
                .and_then(|s| s.path.as_deref())
                .map(Path::new)
        });
        let sink_path = dag
            .sink
            .as_ref()
            .and_then(|s| s.path.as_deref())
            .map(Path::new);
        let resolved =
            resolve_export_branches(&validated.export_branches, &dims_only, src_path, sink_path)?;
        let backend = CpuBackend::new_safe();
        let mut last_resize_key: Option<(String, u32, u32)> = None;
        for b in resolved {
            let &(sw, sh, _) = node_dims.get(&b.from).ok_or_else(|| {
                AgentError::internal(format!("missing planned dims for `{}`", b.from))
            })?;
            let dst_px = u64::from(b.width)
                .checked_mul(u64::from(b.height))
                .unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
            peak_w = peak_w.max(b.width);
            peak_h = peak_h.max(b.height);
            peak_px = peak_px.max(dst_px);
            let dst_raster = dst_px.checked_mul(4).unwrap_or_else(|| {
                overflowed = true;
                u64::MAX
            });
            let dst_f32 = dst_px.checked_mul(16).unwrap_or_else(|| {
                overflowed = true;
                u64::MAX
            });
            let src_f32 = u64::from(sw)
                .saturating_mul(u64::from(sh))
                .checked_mul(16)
                .unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
            let key = (b.from.clone(), b.width, b.height);
            let branch_live = if (sw, sh) != (b.width, b.height) {
                let sp = libimg_ops::SpatialOp::Lanczos3Resize {
                    dst_width: b.width,
                    dst_height: b.height,
                    border: libimg_ops::BorderMode::Clamp,
                };
                let scratch = backend
                    .spatial_op_scratch_bytes(sw, sh, &sp, 1)
                    .unwrap_or_else(|_| {
                        overflowed = true;
                        u64::MAX
                    });
                src_f32.saturating_add(dst_f32).saturating_add(scratch)
            } else {
                dst_f32.saturating_add(dst_raster)
            };
            peak_stage_live_bytes = peak_stage_live_bytes.max(branch_live);
            let alloc_add = if last_resize_key.as_ref() != Some(&key) {
                last_resize_key = Some(key);
                dst_f32.saturating_add(dst_raster)
            } else {
                dst_raster
            };
            total_stage_alloc_bytes = total_stage_alloc_bytes
                .checked_add(alloc_add)
                .unwrap_or_else(|| {
                    overflowed = true;
                    u64::MAX
                });
            export_outputs.push(PlannedExportOutput {
                id: b.id,
                from: b.from,
                path: b.path.map(|p| p.display().to_string()),
                format: b.format.id().to_owned(),
                width: b.width,
                height: b.height,
                color_space: b.color_space.as_str().to_owned(),
                metadata_policy: b.metadata_policy.as_str().to_owned(),
            });
        }
    }

    Ok(StageSummary {
        output_spec,
        peak_width: peak_w,
        peak_height: peak_h,
        peak_pixels: peak_px,
        peak_stage_live_bytes,
        total_stage_alloc_bytes,
        overflowed,
        export_outputs,
    })
}

fn build_fusion_plan(validated: &ValidatedDag, stages: &[CompiledDagStage]) -> FusionPlan {
    let mut node_idx = 0usize;
    let mut summaries = Vec::with_capacity(stages.len());

    for (stage_index, stage) in stages.iter().enumerate() {
        match stage {
            CompiledDagStage::OpChain { raw_ops, compiled } => {
                let mut raw_names = Vec::with_capacity(raw_ops.ops.len());
                for op in &raw_ops.ops {
                    if let Some(n) = validated.ordered_nodes.get(node_idx) {
                        raw_names.push(format!("{}:{}", n.id, n.op_id));
                        node_idx += 1;
                    } else {
                        raw_names.push(op.id().to_owned());
                    }
                }
                summaries.push(FusedStageSummary {
                    stage_index,
                    kind: "op_chain".to_owned(),
                    raw_ops: raw_names,
                    compiled_micro_stages: compiled.stage_count(),
                    halo_radius: (0, 0),
                });
            }
            CompiledDagStage::Stencil(spec) => {
                let raw_name = validated
                    .ordered_nodes
                    .get(node_idx)
                    .map_or_else(|| "stencil".to_owned(), |n| format!("{}:{}", n.id, n.op_id));
                node_idx += 1;
                summaries.push(FusedStageSummary {
                    stage_index,
                    kind: "stencil".to_owned(),
                    raw_ops: vec![raw_name],
                    compiled_micro_stages: 1,
                    halo_radius: spec.halo_radius(),
                });
            }
            CompiledDagStage::HostSpanHook {
                name,
                halo_x,
                halo_y,
            } => {
                let raw_name = validated
                    .ordered_nodes
                    .get(node_idx)
                    .map_or_else(|| name.clone(), |n| format!("{}:{}", n.id, n.op_id));
                node_idx += 1;
                summaries.push(FusedStageSummary {
                    stage_index,
                    kind: "spatial_or_compose".to_owned(),
                    raw_ops: vec![raw_name],
                    compiled_micro_stages: 1,
                    halo_radius: (*halo_x, *halo_y),
                });
            }
        }
    }

    FusionPlan {
        raw_op_count: validated.ordered_nodes.len(),
        fused_stage_count: summaries.len(),
        stages: summaries,
    }
}

struct HaloPlanInput<'a> {
    dag: &'a DagDocument,
    compiled_dag: &'a libimg_ir::CompiledDag,
    input_spec: &'a ImageSpec,
    caps: &'a DecodeCapabilities,
    source_len: Option<u64>,
    stage_halos: &'a [(u32, u32)],
    total_halo_radius: (u32, u32),
    budget: &'a ResourceBudget,
}

fn compute_halo_plan(input: HaloPlanInput<'_>) -> AgentResult<(HaloPlan, u64)> {
    let tile_edge_u32 = libimg_core::CANONICAL_TILE_EDGE;
    let tile_edge = u64::from(tile_edge_u32);
    let cols = u64::from(input.input_spec.width).div_ceil(tile_edge);
    let rows = u64::from(input.input_spec.height).div_ceil(tile_edge);
    let total_tiles_u64 = cols.saturating_mul(rows);

    let est_mask_bytes = u64::from(input.input_spec.width)
        .saturating_mul(u64::from(input.input_spec.height))
        .saturating_mul(3);
    let planner_mem_cap = input.budget.max_live_bytes.min(PLANNER_MASK_BYTES_CAP);
    let can_materialize_mask = total_tiles_u64 <= PLANNER_MASK_TILE_CAP
        && total_tiles_u64 <= input.budget.max_tile_count
        && input.input_spec.width <= input.budget.max_width
        && input.input_spec.height <= input.budget.max_height
        && est_mask_bytes <= planner_mem_cap;

    if can_materialize_mask {
        let planner_budget = ResourceBudget {
            max_width: input.input_spec.width,
            max_height: input.input_spec.height,
            max_pixels: u64::from(input.input_spec.width)
                .saturating_mul(u64::from(input.input_spec.height))
                .max(1),
            max_tile_count: input.budget.max_tile_count.min(PLANNER_MASK_TILE_CAP),
            max_live_bytes: planner_mem_cap,
            max_total_bytes: input.budget.max_total_bytes.min(PLANNER_MASK_BYTES_CAP * 2),
            max_bytes_read: input.budget.max_bytes_read,
            max_range_requests: input.budget.max_range_requests,
            ..input.budget.clone()
        };

        // Evaluate `dag.mask` in `input_spec` coordinates (matching `runner.rs`) without
        // allocating dense `f32` Gaussian feathering slabs.
        let mask_spec = input.dag.mask.as_ref().unwrap_or(&DagMaskSpec::Full);
        let plan_mask = mask_spec.evaluate_for_plan(
            input.input_spec.width,
            input.input_spec.height,
            &planner_budget,
        )?;

        let dag_plan = input
            .compiled_dag
            .plan_backward(
                &plan_mask,
                input.caps,
                None,
                RangeCoalescer::default(),
                input.source_len,
                &planner_budget,
            )
            .map_err(AgentError::from)?;

        let m0 = &dag_plan.stage_masks[0];
        let bbox = m0.active_bbox();
        let active_bbox = if bbox.is_empty() {
            None
        } else {
            Some([bbox.x, bbox.y, bbox.width, bbox.height])
        };
        let active_fraction = dag_plan.active_tile_fraction();
        let required = dag_plan.required_source_tiles.len();
        let span_count = match input.caps.seek_tier {
            SeekTier::TierATile2D | SeekTier::TierAMinusGroup2D => (required as u64).max(1),
            SeekTier::TierBStrip1D | SeekTier::TierBMinusRestartScan => {
                let active_rows = dag_plan
                    .required_source_tiles
                    .iter()
                    .map(|&(_, ty)| ty)
                    .collect::<std::collections::BTreeSet<_>>()
                    .len();
                (active_rows as u64).max(1)
            }
            SeekTier::TierCSequential | SeekTier::TierCMinusMultiPass => 1,
        };

        return Ok((
            HaloPlan {
                total_halo_radius: input.total_halo_radius,
                stage_halos: input.stage_halos.to_vec(),
                total_source_tiles: dag_plan.total_source_tiles,
                required_source_tiles: required,
                skipped_source_tiles: dag_plan.skipped_source_tiles,
                active_tile_fraction: active_fraction,
                active_bbox,
            },
            span_count,
        ));
    }

    // Analytical O(1) fallback for oversized bomb images without allocating tile slabs.
    let total_tiles = usize::try_from(total_tiles_u64).unwrap_or(usize::MAX);
    let (active_fraction, required_tiles, active_bbox) = match input.dag.mask.as_ref() {
        Some(DagMaskSpec::Empty) => (0.0, 0usize, None),
        Some(DagMaskSpec::Rect {
            x,
            y,
            width: rw,
            height: rh,
        }) => {
            let rx0 = x.saturating_sub(input.total_halo_radius.0);
            let ry0 = y.saturating_sub(input.total_halo_radius.1);
            let rx1 = x
                .saturating_add(*rw)
                .saturating_add(input.total_halo_radius.0)
                .min(input.input_spec.width);
            let ry1 = y
                .saturating_add(*rh)
                .saturating_add(input.total_halo_radius.1)
                .min(input.input_spec.height);
            let ew = rx1.saturating_sub(rx0);
            let eh = ry1.saturating_sub(ry0);
            if ew == 0 || eh == 0 {
                (0.0, 0usize, None)
            } else {
                let first_col = u64::from(rx0 / tile_edge_u32);
                let last_col = u64::from((rx1 - 1) / tile_edge_u32);
                let first_row = u64::from(ry0 / tile_edge_u32);
                let last_row = u64::from((ry1 - 1) / tile_edge_u32);
                let req_cols = last_col.saturating_sub(first_col).saturating_add(1);
                let req_rows = last_row.saturating_sub(first_row).saturating_add(1);
                let req_u64 = req_cols.saturating_mul(req_rows).min(total_tiles_u64);
                let req = usize::try_from(req_u64).unwrap_or(usize::MAX);
                let frac = if total_tiles_u64 == 0 {
                    0.0
                } else {
                    (req_u64 as f64) / (total_tiles_u64 as f64)
                };
                (frac, req, Some([rx0, ry0, ew, eh]))
            }
        }
        _ => (
            1.0,
            total_tiles,
            Some([0, 0, input.input_spec.width, input.input_spec.height]),
        ),
    };

    Ok((
        HaloPlan {
            total_halo_radius: input.total_halo_radius,
            stage_halos: input.stage_halos.to_vec(),
            total_source_tiles: total_tiles,
            required_source_tiles: required_tiles,
            skipped_source_tiles: total_tiles.saturating_sub(required_tiles),
            active_tile_fraction: active_fraction,
            active_bbox,
        },
        1,
    ))
}

struct EstimateInput<'a> {
    input_spec: &'a ImageSpec,
    stage_summary: &'a StageSummary,
    caps: &'a DecodeCapabilities,
    probed: Option<&'a DetailedProbe>,
    source_len: Option<u64>,
    header_bytes_read: u64,
    active_tile_fraction: f64,
    coalesced_span_count: u64,
}

struct AnalyticalEstimates {
    peak_live_bytes: u64,
    total_alloc_bytes: u64,
    estimated_bytes_read: u64,
    estimated_range_requests: u64,
    overflowed: bool,
}

fn compute_analytical_estimates(input: EstimateInput<'_>) -> AnalyticalEstimates {
    let mut overflowed = input.stage_summary.overflowed;

    let in_raster_bytes = input.input_spec.buffer_bytes_u64().unwrap_or_else(|_| {
        overflowed = true;
        u64::MAX
    });
    let preflight_floor = input.probed.map_or(0, |p| p.preflight.estimated_live_bytes);

    let peak_live_bytes = input
        .stage_summary
        .peak_stage_live_bytes
        .max(preflight_floor.max(in_raster_bytes));
    let total_alloc_bytes = input.stage_summary.total_stage_alloc_bytes;

    let estimated_bytes_read = match input.source_len {
        Some(total_len) => {
            let header = input
                .header_bytes_read
                .min(PREFLIGHT_HEADER_WINDOW as u64)
                .min(total_len);
            let payload = total_len.saturating_sub(header);
            if input.caps.seek_tier.supports_spatial_tile_seek() {
                let frac = input.active_tile_fraction.clamp(0.0, 1.0);
                let active_payload = ((payload as f64) * frac).ceil() as u64;
                header.saturating_add(active_payload).min(total_len)
            } else {
                total_len
            }
        }
        None => 0,
    };

    let estimated_range_requests = if input.source_len.is_some() {
        1u64.saturating_add(input.coalesced_span_count)
    } else {
        0
    };

    AnalyticalEstimates {
        peak_live_bytes,
        total_alloc_bytes,
        estimated_bytes_read,
        estimated_range_requests,
        overflowed,
    }
}

fn evaluate_budget_verdict(
    budget: &ResourceBudget,
    stage_summary: &StageSummary,
    probed: Option<&DetailedProbe>,
    halo_plan: &HaloPlan,
    est: &AnalyticalEstimates,
) -> BudgetVerdict {
    let mut violations = Vec::new();
    let mut remediations = Vec::new();

    let max_w = stage_summary.peak_width;
    let max_h = stage_summary.peak_height;

    if max_w > budget.max_width {
        let msg = format!("image width {max_w} exceeds max_width {}", budget.max_width);
        remediations.push(remediation_for_budget_kind(
            BudgetKind::Width,
            u64::from(budget.max_width),
            u64::from(max_w),
        ));
        violations.push(AgentError::budget_exceeded(
            BudgetKind::Width,
            u64::from(budget.max_width),
            u64::from(max_w),
            None,
            msg,
        ));
    }

    if max_h > budget.max_height {
        let msg = format!(
            "image height {max_h} exceeds max_height {}",
            budget.max_height
        );
        remediations.push(remediation_for_budget_kind(
            BudgetKind::Height,
            u64::from(budget.max_height),
            u64::from(max_h),
        ));
        violations.push(AgentError::budget_exceeded(
            BudgetKind::Height,
            u64::from(budget.max_height),
            u64::from(max_h),
            None,
            msg,
        ));
    }

    let max_px = stage_summary.peak_pixels;
    if max_px > budget.max_pixels {
        let msg = format!(
            "pixel count {max_px} exceeds max_pixels {}",
            budget.max_pixels
        );
        remediations.push(remediation_for_budget_kind(
            BudgetKind::Pixels,
            budget.max_pixels,
            max_px,
        ));
        violations.push(AgentError::budget_exceeded(
            BudgetKind::Pixels,
            budget.max_pixels,
            max_px,
            None,
            msg,
        ));
    }

    if (halo_plan.total_source_tiles as u64) > budget.max_tile_count {
        let tiles = halo_plan.total_source_tiles as u64;
        remediations.push(remediation_for_budget_kind(
            BudgetKind::TileCount,
            budget.max_tile_count,
            tiles,
        ));
        violations.push(AgentError::budget_exceeded(
            BudgetKind::TileCount,
            budget.max_tile_count,
            tiles,
            None,
            format!(
                "tile count {tiles} exceeds max_tile_count {}",
                budget.max_tile_count
            ),
        ));
    }

    if est.overflowed || est.peak_live_bytes > budget.max_live_bytes {
        remediations.push(remediation_for_budget_kind(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            est.peak_live_bytes,
        ));
        violations.push(AgentError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            est.peak_live_bytes,
            None,
            format!(
                "analytical peak_live_bytes {} exceeds max_live_bytes {}",
                est.peak_live_bytes, budget.max_live_bytes
            ),
        ));
    }

    if est.total_alloc_bytes > budget.max_total_bytes {
        remediations.push(remediation_for_budget_kind(
            BudgetKind::TotalBytes,
            budget.max_total_bytes,
            est.total_alloc_bytes,
        ));
        violations.push(AgentError::budget_exceeded(
            BudgetKind::TotalBytes,
            budget.max_total_bytes,
            est.total_alloc_bytes,
            None,
            format!(
                "analytical total_alloc_bytes {} exceeds max_total_bytes {}",
                est.total_alloc_bytes, budget.max_total_bytes
            ),
        ));
    }

    if est.estimated_bytes_read > budget.max_bytes_read {
        remediations.push(remediation_for_budget_kind(
            BudgetKind::BytesRead,
            budget.max_bytes_read,
            est.estimated_bytes_read,
        ));
        violations.push(AgentError::budget_exceeded(
            BudgetKind::BytesRead,
            budget.max_bytes_read,
            est.estimated_bytes_read,
            None,
            format!(
                "estimated_bytes_read {} exceeds max_bytes_read {}",
                est.estimated_bytes_read, budget.max_bytes_read
            ),
        ));
    }

    if est.estimated_range_requests > budget.max_range_requests {
        remediations.push(remediation_for_budget_kind(
            BudgetKind::RangeRequests,
            budget.max_range_requests,
            est.estimated_range_requests,
        ));
        violations.push(AgentError::budget_exceeded(
            BudgetKind::RangeRequests,
            budget.max_range_requests,
            est.estimated_range_requests,
            None,
            format!(
                "estimated_range_requests {} exceeds max_range_requests {}",
                est.estimated_range_requests, budget.max_range_requests
            ),
        ));
    }

    if let Some(p) = probed {
        if p.preflight.frames > budget.max_frames {
            remediations.push(remediation_for_budget_kind(
                BudgetKind::Frames,
                u64::from(budget.max_frames),
                u64::from(p.preflight.frames),
            ));
            violations.push(AgentError::budget_exceeded(
                BudgetKind::Frames,
                u64::from(budget.max_frames),
                u64::from(p.preflight.frames),
                None,
                format!(
                    "frame count {} exceeds max_frames {}",
                    p.preflight.frames, budget.max_frames
                ),
            ));
        }
        if p.preflight.progressive_scans > budget.max_scans {
            remediations.push(remediation_for_budget_kind(
                BudgetKind::Scans,
                u64::from(budget.max_scans),
                u64::from(p.preflight.progressive_scans),
            ));
            violations.push(AgentError::budget_exceeded(
                BudgetKind::Scans,
                u64::from(budget.max_scans),
                u64::from(p.preflight.progressive_scans),
                None,
                format!(
                    "progressive scan count {} exceeds max_scans {}",
                    p.preflight.progressive_scans, budget.max_scans
                ),
            ));
        }
        if p.preflight.metadata_bytes > budget.max_metadata_bytes {
            remediations.push(remediation_for_budget_kind(
                BudgetKind::MetadataBytes,
                budget.max_metadata_bytes,
                p.preflight.metadata_bytes,
            ));
            violations.push(AgentError::budget_exceeded(
                BudgetKind::MetadataBytes,
                budget.max_metadata_bytes,
                p.preflight.metadata_bytes,
                None,
                format!(
                    "metadata_bytes {} exceeds max_metadata_bytes {}",
                    p.preflight.metadata_bytes, budget.max_metadata_bytes
                ),
            ));
        }
        if let Some(ref pv) = p.preflight_violation {
            let already_represented = violations
                .iter()
                .any(|v| v.limit == pv.limit && v.observed == pv.observed);
            if !already_represented {
                if let Some(ref rem) = pv.remediation {
                    remediations.push(rem.to_string());
                }
                violations.push(pv.clone());
            }
        }
    }

    if violations.is_empty() {
        BudgetVerdict::Pass
    } else {
        BudgetVerdict::Fail {
            violations,
            remediations,
        }
    }
}
