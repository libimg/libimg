use std::path::Path;

use libimg_codec::PREFLIGHT_HEADER_WINDOW;
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use libimg_io::{ByteSource, FileSource, RangeCoalescer, SliceSource};
use libimg_ir::{AlphaPrecision, CompiledDagStage, Mask};
use libimg_ops::SpatialOp;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::config::AgentContext;
use crate::dag::{DagDocument, DagMaskSpec, ParsedDagOp, ValidatedDag};
use crate::error::{AgentError, AgentResult, remediation_for_budget_kind};
use crate::probe::{DetailedProbe, ProbeReport, StreamingTrap, probe_source_detailed};

/// Cap on mask tile allocations inside `dry_run()` so oversized headers never cause large planner allocs.
const PLANNER_MASK_TILE_CAP: u64 = 262_144;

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
        return dry_run(dag, Some(&source), ctx);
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
        return dry_run(dag, Some(&source), ctx);
    }
    dry_run(dag, None, ctx)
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

    let output_spec = compute_output_spec(&input_spec, &validated, dag)?;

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
        output_spec: &output_spec,
        caps: &input_caps,
        source_len,
        stage_halos: &stage_halos,
        total_halo_radius,
        budget,
    })?;

    let active_tile_fraction = halo_plan.active_tile_fraction;
    let estimates = compute_analytical_estimates(EstimateInput {
        input_spec: &input_spec,
        output_spec: &output_spec,
        caps: &input_caps,
        probed: probed.as_ref(),
        source_len,
        header_bytes_read,
        active_tile_fraction,
        coalesced_span_count,
        stages: &compiled_dag.stages,
    });

    let verdict = evaluate_budget_verdict(
        budget,
        &input_spec,
        &output_spec,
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

fn compute_output_spec(
    input_spec: &ImageSpec,
    validated: &ValidatedDag,
    dag: &DagDocument,
) -> AgentResult<ImageSpec> {
    let mut w = input_spec.width;
    let mut h = input_spec.height;
    for node in &validated.ordered_nodes {
        match &node.parsed {
            ParsedDagOp::Spatial(SpatialOp::Crop {
                x,
                y,
                width,
                height,
            }) => {
                let end_x = x.checked_add(*width).ok_or_else(|| {
                    AgentError::from(ImgError::overflow(
                        "crop_end_x",
                        Some(u64::from(*x)),
                        Some(u64::from(*width)),
                    ))
                    .with_node_id(&node.id)
                })?;
                let end_y = y.checked_add(*height).ok_or_else(|| {
                    AgentError::from(ImgError::overflow(
                        "crop_end_y",
                        Some(u64::from(*y)),
                        Some(u64::from(*height)),
                    ))
                    .with_node_id(&node.id)
                })?;
                if end_x > w || end_y > h {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "crop ({x},{y},{width}x{height}) exceeds current dimensions ({w}x{h})"
                        ),
                        Some(node.id.clone()),
                        Some("Keep crop bounds within input dimensions.".to_owned()),
                    ));
                }
                w = *width;
                h = *height;
            }
            ParsedDagOp::Spatial(SpatialOp::BilinearResize {
                dst_width,
                dst_height,
                ..
            }) => {
                w = *dst_width;
                h = *dst_height;
            }
            ParsedDagOp::Spatial(SpatialOp::Rotate90 { quarter_turns }) => {
                if quarter_turns % 2 == 1 {
                    std::mem::swap(&mut w, &mut h);
                }
            }
            _ => {}
        }
    }

    let mut out_fmt = input_spec.format;
    if let Some(ref sink) = dag.sink
        && let Some(ref fmt) = sink.format
        && matches!(fmt.to_ascii_lowercase().as_str(), "qoi" | "webp" | "gif")
    {
        out_fmt = PixelFormat::RGBA8;
    }

    let mut out = ImageSpec::new(w, h, out_fmt).map_err(AgentError::from)?;
    out.color = input_spec.color.clone();
    out.frame_count = input_spec.frame_count;
    Ok(out)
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
    output_spec: &'a ImageSpec,
    caps: &'a DecodeCapabilities,
    source_len: Option<u64>,
    stage_halos: &'a [(u32, u32)],
    total_halo_radius: (u32, u32),
    budget: &'a ResourceBudget,
}

fn compute_halo_plan(input: HaloPlanInput<'_>) -> AgentResult<(HaloPlan, u64)> {
    let tile_edge = u64::from(libimg_core::CANONICAL_TILE_EDGE);
    let cols = u64::from(input.input_spec.width).div_ceil(tile_edge);
    let rows = u64::from(input.input_spec.height).div_ceil(tile_edge);
    let total_tiles_u64 = cols.saturating_mul(rows);

    let out_cols = u64::from(input.output_spec.width).div_ceil(tile_edge);
    let out_rows = u64::from(input.output_spec.height).div_ceil(tile_edge);
    let out_tiles_u64 = out_cols.saturating_mul(out_rows);

    let can_materialize_mask = total_tiles_u64 <= PLANNER_MASK_TILE_CAP
        && out_tiles_u64 <= PLANNER_MASK_TILE_CAP
        && input.input_spec.width <= input.budget.max_width.max(16_384)
        && input.input_spec.height <= input.budget.max_height.max(16_384)
        && input.output_spec.width <= input.budget.max_width.max(16_384)
        && input.output_spec.height <= input.budget.max_height.max(16_384);

    if can_materialize_mask {
        let planner_budget = ResourceBudget {
            max_width: input.output_spec.width.max(input.input_spec.width),
            max_height: input.output_spec.height.max(input.input_spec.height),
            max_pixels: u64::from(input.output_spec.width.max(input.input_spec.width))
                .saturating_mul(u64::from(
                    input.output_spec.height.max(input.input_spec.height),
                ))
                .max(1),
            max_tile_count: PLANNER_MASK_TILE_CAP,
            max_live_bytes: u64::MAX / 2,
            max_total_bytes: u64::MAX / 2,
            max_bytes_read: u64::MAX / 2,
            max_range_requests: u64::MAX / 2,
            ..input.budget.clone()
        };

        // Evaluate output mask at output dimensions, then map to input dims if geometry matches.
        let mask_spec = input.dag.mask.as_ref().unwrap_or(&DagMaskSpec::Full);
        let output_mask = mask_spec.evaluate(
            input.output_spec.width,
            input.output_spec.height,
            &planner_budget,
        )?;
        let plan_mask = if output_mask.dims() == (input.input_spec.width, input.input_spec.height) {
            output_mask
        } else {
            let bbox = output_mask.active_bbox();
            if bbox.is_empty() {
                Mask::new_empty(
                    (input.input_spec.width, input.input_spec.height),
                    AlphaPrecision::U8,
                    &planner_budget,
                )
                .map_err(AgentError::from)?
            } else {
                Mask::new_full(
                    (input.input_spec.width, input.input_spec.height),
                    AlphaPrecision::U8,
                    &planner_budget,
                )
                .map_err(AgentError::from)?
            }
        };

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
            let req_cols = u64::from(ew).div_ceil(tile_edge);
            let req_rows = u64::from(eh).div_ceil(tile_edge);
            let req_u64 = req_cols.saturating_mul(req_rows).min(total_tiles_u64);
            let req = usize::try_from(req_u64).unwrap_or(usize::MAX);
            let frac = if total_tiles_u64 == 0 {
                0.0
            } else {
                (req_u64 as f64) / (total_tiles_u64 as f64)
            };
            (frac, req, Some([rx0, ry0, ew, eh]))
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
    output_spec: &'a ImageSpec,
    caps: &'a DecodeCapabilities,
    probed: Option<&'a DetailedProbe>,
    source_len: Option<u64>,
    header_bytes_read: u64,
    active_tile_fraction: f64,
    coalesced_span_count: u64,
    stages: &'a [CompiledDagStage],
}

struct AnalyticalEstimates {
    peak_live_bytes: u64,
    total_alloc_bytes: u64,
    estimated_bytes_read: u64,
    estimated_range_requests: u64,
    overflowed: bool,
}

fn compute_analytical_estimates(input: EstimateInput<'_>) -> AnalyticalEstimates {
    let mut overflowed = false;

    let in_pixels = u64::from(input.input_spec.width)
        .checked_mul(u64::from(input.input_spec.height))
        .unwrap_or_else(|| {
            overflowed = true;
            u64::MAX
        });
    let out_pixels = u64::from(input.output_spec.width)
        .checked_mul(u64::from(input.output_spec.height))
        .unwrap_or_else(|| {
            overflowed = true;
            u64::MAX
        });

    let in_raster_bytes = input.input_spec.buffer_bytes_u64().unwrap_or_else(|_| {
        overflowed = true;
        u64::MAX
    });
    let out_raster_bytes = input.output_spec.buffer_bytes_u64().unwrap_or_else(|_| {
        overflowed = true;
        u64::MAX
    });
    let working_f32_bytes = in_pixels
        .max(out_pixels)
        .checked_mul(16)
        .unwrap_or_else(|| {
            overflowed = true;
            u64::MAX
        });

    let preflight_floor = input.probed.map_or(0, |p| p.preflight.estimated_live_bytes);

    let peak_decode_and_work = in_raster_bytes
        .max(preflight_floor)
        .checked_add(if input.stages.is_empty() {
            0
        } else {
            working_f32_bytes
        })
        .unwrap_or_else(|| {
            overflowed = true;
            u64::MAX
        });

    let peak_live_bytes = peak_decode_and_work.max(out_raster_bytes);

    let non_fused_copies = (input.stages.len() as u64).saturating_sub(1);
    let extra_stage_alloc = working_f32_bytes
        .checked_mul(non_fused_copies)
        .unwrap_or_else(|| {
            overflowed = true;
            u64::MAX
        });
    let total_alloc_bytes = in_raster_bytes
        .checked_add(if input.stages.is_empty() {
            0
        } else {
            working_f32_bytes
        })
        .and_then(|v| v.checked_add(extra_stage_alloc))
        .and_then(|v| v.checked_add(out_raster_bytes))
        .unwrap_or_else(|| {
            overflowed = true;
            u64::MAX
        });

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
    input_spec: &ImageSpec,
    output_spec: &ImageSpec,
    probed: Option<&DetailedProbe>,
    halo_plan: &HaloPlan,
    est: &AnalyticalEstimates,
) -> BudgetVerdict {
    let mut violations = Vec::new();
    let mut remediations = Vec::new();

    let max_w = input_spec.width.max(output_spec.width);
    let max_h = input_spec.height.max(output_spec.height);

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

    let in_px = u64::from(input_spec.width).checked_mul(u64::from(input_spec.height));
    let out_px = u64::from(output_spec.width).checked_mul(u64::from(output_spec.height));
    let max_px = match (in_px, out_px) {
        (Some(a), Some(b)) => a.max(b),
        _ => u64::MAX,
    };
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
