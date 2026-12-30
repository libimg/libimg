use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

use libimg_core::{
    BudgetKind, ImgError, OpDescriptor, OpParameterKind, ResourceBudget, SampleType,
};
use libimg_ir::{
    AlphaPrecision, DagGraph, DagNode, Mask, Op, OpChain, RectU32, StencilMode, StencilSpec,
    difference, dilate, erode, feather_gaussian, from_rect, from_rects, intersect, invert, union,
};
use libimg_ops::{BorderMode, GeometryTransform, PorterDuff, ResampleFilter, SpatialOp};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::AgentContext;
use crate::error::{AgentError, AgentResult};
use crate::export::{DagExportSink, DagSrcsetSpec, ValidatedExportBranch, validate_export_specs};
use crate::style::{DagApplyStyleOp, GeometrySpec, parse_geometry_dag_params};

/// Canonical DAG document version.
pub const DAG_SCHEMA_VERSION: &str = "libimg.dag@v1";
/// Maximum DAG document byte size accepted from disk or stdin (`16 MiB`).
pub const MAX_DAG_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Source specification embedded in a [`DagDocument`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DagSourceSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_profile: Option<String>,
}

/// Sink specification embedded in a [`DagDocument`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DagSinkSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

/// Rectangle coordinates for declarative mask construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MaskRectSpec {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl MaskRectSpec {
    pub fn to_rect_u32(self) -> AgentResult<RectU32> {
        RectU32::new(self.x, self.y, self.width, self.height).map_err(AgentError::from)
    }
}

/// Declarative sparse mask AST matching `libimg-ir` `Mask` + `P1–P5` algebra (zero mini-DSL).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DagMaskSpec {
    Full,
    Empty,
    Rect {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    Rects {
        rects: Vec<MaskRectSpec>,
    },
    Union {
        lhs: Box<DagMaskSpec>,
        rhs: Box<DagMaskSpec>,
    },
    Intersect {
        lhs: Box<DagMaskSpec>,
        rhs: Box<DagMaskSpec>,
    },
    Difference {
        lhs: Box<DagMaskSpec>,
        rhs: Box<DagMaskSpec>,
    },
    Invert {
        inner: Box<DagMaskSpec>,
    },
    Dilate {
        inner: Box<DagMaskSpec>,
        radius: u32,
    },
    Erode {
        inner: Box<DagMaskSpec>,
        radius: u32,
    },
    FeatherGaussian {
        inner: Box<DagMaskSpec>,
        sigma: f32,
    },
}

impl DagMaskSpec {
    /// Validate mask specification parameters before allocation.
    pub fn validate(&self) -> AgentResult<()> {
        self.validate_with_depth(0, 64)
    }

    /// Validate mask specification parameters enforcing `max_recursion_depth`.
    pub fn validate_with_depth(&self, depth: u32, max_depth: u32) -> AgentResult<()> {
        if depth > max_depth {
            return Err(AgentError::budget_exceeded(
                BudgetKind::RecursionDepth,
                u64::from(max_depth),
                u64::from(depth),
                None,
                format!("mask AST depth {depth} exceeds max_recursion_depth {max_depth}"),
            ));
        }
        match self {
            Self::Full | Self::Empty => Ok(()),
            Self::Rect {
                x,
                y,
                width,
                height,
            } => {
                if *width == 0 || *height == 0 {
                    return Err(AgentError::schema_invalid(
                        "mask rect width and height must be > 0",
                        None,
                        Some(
                            "Provide strictly positive width and height for rect mask.".to_owned(),
                        ),
                    ));
                }
                RectU32::new(*x, *y, *width, *height).map_err(AgentError::from)?;
                Ok(())
            }
            Self::Rects { rects } => {
                if rects.is_empty() {
                    return Err(AgentError::schema_invalid(
                        "mask rects list must not be empty",
                        None,
                        None,
                    ));
                }
                for r in rects {
                    if r.width == 0 || r.height == 0 {
                        return Err(AgentError::schema_invalid(
                            "mask rect width and height must be > 0",
                            None,
                            None,
                        ));
                    }
                    r.to_rect_u32()?;
                }
                Ok(())
            }
            Self::Union { lhs, rhs }
            | Self::Intersect { lhs, rhs }
            | Self::Difference { lhs, rhs } => {
                lhs.validate_with_depth(depth + 1, max_depth)?;
                rhs.validate_with_depth(depth + 1, max_depth)
            }
            Self::Invert { inner } => inner.validate_with_depth(depth + 1, max_depth),
            Self::Dilate { inner, radius } | Self::Erode { inner, radius } => {
                if *radius > 512 {
                    return Err(AgentError::schema_invalid(
                        format!("mask morphology radius {radius} exceeds max 512"),
                        None,
                        None,
                    ));
                }
                inner.validate_with_depth(depth + 1, max_depth)
            }
            Self::FeatherGaussian { inner, sigma } => {
                if !sigma.is_finite() || *sigma < 0.0 || *sigma > 256.0 {
                    return Err(AgentError::schema_invalid(
                        "mask feather_gaussian sigma must be finite in [0, 256]",
                        None,
                        None,
                    ));
                }
                inner.validate_with_depth(depth + 1, max_depth)
            }
        }
    }

    /// Evaluate this mask AST into a concrete `64x64`-tiled [`Mask`] of `(width, height)`.
    pub fn evaluate(&self, width: u32, height: u32, budget: &ResourceBudget) -> AgentResult<Mask> {
        self.validate_with_depth(0, budget.max_recursion_depth)?;
        budget
            .check_dimensions(width, height)
            .map_err(AgentError::from)?;
        self.evaluate_inner(width, height, budget, false)
    }

    /// Evaluate spatial support of this mask for zero-pixel `dry_run()` planning without
    /// allocating dense `f32` Gaussian feathering slabs.
    pub fn evaluate_for_plan(
        &self,
        width: u32,
        height: u32,
        budget: &ResourceBudget,
    ) -> AgentResult<Mask> {
        self.validate_with_depth(0, budget.max_recursion_depth)?;
        budget
            .check_dimensions(width, height)
            .map_err(AgentError::from)?;
        self.evaluate_inner(width, height, budget, true)
    }

    fn evaluate_inner(
        &self,
        width: u32,
        height: u32,
        budget: &ResourceBudget,
        plan_support_only: bool,
    ) -> AgentResult<Mask> {
        match self {
            Self::Full => Mask::new_full((width, height), AlphaPrecision::U8, budget)
                .map_err(AgentError::from),
            Self::Empty => Mask::new_empty((width, height), AlphaPrecision::U8, budget)
                .map_err(AgentError::from),
            Self::Rect {
                x,
                y,
                width: rw,
                height: rh,
            } => {
                let rect = RectU32::new(*x, *y, *rw, *rh).map_err(AgentError::from)?;
                from_rect((width, height), rect, AlphaPrecision::U8, budget)
                    .map_err(AgentError::from)
            }
            Self::Rects { rects } => {
                let converted = rects
                    .iter()
                    .map(|r| r.to_rect_u32())
                    .collect::<AgentResult<Vec<RectU32>>>()?;
                from_rects((width, height), &converted, AlphaPrecision::U8, budget)
                    .map_err(AgentError::from)
            }
            Self::Union { lhs, rhs } => {
                let a = lhs.evaluate_inner(width, height, budget, plan_support_only)?;
                let b = rhs.evaluate_inner(width, height, budget, plan_support_only)?;
                union(&a, &b, budget).map_err(AgentError::from)
            }
            Self::Intersect { lhs, rhs } => {
                let a = lhs.evaluate_inner(width, height, budget, plan_support_only)?;
                let b = rhs.evaluate_inner(width, height, budget, plan_support_only)?;
                intersect(&a, &b, budget).map_err(AgentError::from)
            }
            Self::Difference { lhs, rhs } => {
                let a = lhs.evaluate_inner(width, height, budget, plan_support_only)?;
                let b = rhs.evaluate_inner(width, height, budget, plan_support_only)?;
                difference(&a, &b, budget).map_err(AgentError::from)
            }
            Self::Invert { inner } => {
                let m = inner.evaluate_inner(width, height, budget, plan_support_only)?;
                invert(&m, budget).map_err(AgentError::from)
            }
            Self::Dilate { inner, radius } => {
                let m = inner.evaluate_inner(width, height, budget, plan_support_only)?;
                dilate(&m, *radius, *radius, budget).map_err(AgentError::from)
            }
            Self::Erode { inner, radius } => {
                let m = inner.evaluate_inner(width, height, budget, plan_support_only)?;
                erode(&m, *radius, *radius, budget).map_err(AgentError::from)
            }
            Self::FeatherGaussian { inner, sigma } => {
                let m = inner.evaluate_inner(width, height, budget, plan_support_only)?;
                if plan_support_only {
                    let k_rad = ((*sigma * 1.5).ceil() as u32).min(512);
                    dilate(&m, k_rad, k_rad, budget).map_err(AgentError::from)
                } else {
                    feather_gaussian(&m, *sigma, budget).map_err(AgentError::from)
                }
            }
        }
    }
}

/// Typed node declaration inside a `libimg.dag@v1` pipeline document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DagNodeSpec {
    pub id: String,
    #[serde(default)]
    pub inputs: Vec<String>,
    pub op: String,
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
}

/// Canonical JSON/TOML DAG specification (`libimg.dag@v1`, zero mini-DSL).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DagDocument {
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<DagSourceSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<DagMaskSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sink: Option<DagSinkSpec>,
    pub nodes: Vec<DagNodeSpec>,
    /// Optional explicit multi-branch export sinks (single-decode fan-out).
    /// Placed after `nodes` to preserve 6-element positional serde compatibility.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sinks: Vec<DagExportSink>,
    /// Optional declarative responsive `srcset` pyramid export (single-decode fan-out).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub srcset: Option<DagSrcsetSpec>,
}

impl DagDocument {
    /// Parse a `libimg.dag@v1` document from JSON.
    pub fn from_json_str(src: &str) -> AgentResult<Self> {
        let doc: Self = serde_json::from_str(src).map_err(|e| {
            AgentError::schema_invalid(
                format!("invalid DAG JSON: {e}"),
                None,
                Some(
                    "Ensure JSON matches libimg.dag@v1 schema (`img ops --json-schema`)."
                        .to_owned(),
                ),
            )
        })?;
        Ok(doc)
    }

    /// Parse a `libimg.dag@v1` document from TOML.
    pub fn from_toml_str(src: &str) -> AgentResult<Self> {
        let doc: Self = toml::from_str(src).map_err(|e| {
            AgentError::schema_invalid(
                format!("invalid DAG TOML: {e}"),
                None,
                Some(
                    "Ensure TOML matches libimg.dag@v1 schema (`img ops --json-schema`)."
                        .to_owned(),
                ),
            )
        })?;
        Ok(doc)
    }

    /// Auto-detect JSON (starts with `{`) vs TOML and parse `libimg.dag@v1`.
    pub fn from_str_auto(src: &str) -> AgentResult<Self> {
        let trimmed = src.trim_start();
        if trimmed.starts_with('{') {
            Self::from_json_str(src)
        } else {
            Self::from_toml_str(src)
        }
    }

    /// Read and parse a JSON or TOML `libimg.dag@v1` file from disk (capped at `MAX_DAG_FILE_BYTES`).
    pub fn from_path(path: &Path) -> AgentResult<Self> {
        let file = std::fs::File::open(path).map_err(|e| {
            AgentError::io(
                format!("failed to open DAG file `{}`: {e}", path.display()),
                false,
            )
        })?;
        if let Ok(meta) = file.metadata()
            && meta.len() > MAX_DAG_FILE_BYTES
        {
            return Err(AgentError::budget_exceeded(
                BudgetKind::BytesRead,
                MAX_DAG_FILE_BYTES,
                meta.len(),
                None,
                format!(
                    "DAG file `{}` size {} B exceeds cap {MAX_DAG_FILE_BYTES} B",
                    path.display(),
                    meta.len()
                ),
            ));
        }
        let mut raw = String::new();
        file.take(MAX_DAG_FILE_BYTES.saturating_add(1))
            .read_to_string(&mut raw)
            .map_err(|e| {
                AgentError::io(
                    format!("failed to read DAG file `{}`: {e}", path.display()),
                    false,
                )
            })?;
        if (raw.len() as u64) > MAX_DAG_FILE_BYTES {
            return Err(AgentError::budget_exceeded(
                BudgetKind::BytesRead,
                MAX_DAG_FILE_BYTES,
                raw.len() as u64,
                None,
                format!(
                    "DAG file `{}` exceeds max read cap {MAX_DAG_FILE_BYTES} B",
                    path.display()
                ),
            ));
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("json") => Self::from_json_str(&raw),
            Some("toml") => Self::from_toml_str(&raw),
            _ => Self::from_str_auto(&raw),
        }
    }

    /// Produce deterministic canonical JSON (lexicographically sorted keys, `-0.0` normalized to `0`,
    /// zero insignificant whitespace) over the typed `DagDocument` AST.
    pub fn to_canonical_json(&self) -> AgentResult<String> {
        let val = serde_json::to_value(self).map_err(|e| {
            AgentError::schema_invalid(format!("failed to serialize DAG AST: {e}"), None, None)
        })?;
        let mut out = String::new();
        write_canonical_value(&val, &mut out, "$")?;
        Ok(out)
    }

    /// Compute the deterministic lowercase 64-character hex SHA-256 content hash over the
    /// canonicalized AST (invariant to JSON/TOML formatting and key order).
    pub fn content_hash(&self) -> AgentResult<String> {
        let canonical = self.to_canonical_json()?;
        let mut hasher = Sha256::new();
        hasher.update(canonical.as_bytes());
        Ok(hex::encode(hasher.finalize()))
    }

    /// Validate version, topology (cycle-free), `OpRegistry` membership, and typed parameters,
    /// returning a compiled [`ValidatedDag`] ready for `dry_run()` planning and execution.
    pub fn validate(&self, ctx: &AgentContext) -> AgentResult<ValidatedDag> {
        if self.version != DAG_SCHEMA_VERSION {
            return Err(AgentError::schema_invalid(
                format!(
                    "unsupported DAG schema version `{}`; expected `{DAG_SCHEMA_VERSION}`",
                    self.version
                ),
                None,
                Some(format!("Set `version` to \"{DAG_SCHEMA_VERSION}\".")),
            ));
        }

        let max_depth = ctx.budget().max_recursion_depth as usize;
        if self.nodes.len() > max_depth {
            return Err(AgentError::budget_exceeded(
                libimg_core::BudgetKind::RecursionDepth,
                u64::from(ctx.budget().max_recursion_depth),
                self.nodes.len() as u64,
                None,
                format!(
                    "DAG node count {} exceeds max_recursion_depth {max_depth}",
                    self.nodes.len()
                ),
            ));
        }

        if let Some(ref mask) = self.mask {
            mask.validate_with_depth(0, ctx.budget().max_recursion_depth)?;
        }

        if let Some(ref src) = self.source {
            if let Some(ref fmt) = src.format
                && ctx.codecs().get(fmt).is_none()
            {
                return Err(AgentError::unsupported(
                    format!("DAG source.format `{fmt}` is not registered in CodecRegistry"),
                    Some(
                        "Run `img ops` to inspect registered codec IDs or supply `--config`."
                            .to_owned(),
                    ),
                ));
            }
            if let Some(ref cam) = src.camera_profile
                && ctx.cameras().get(cam).is_none()
            {
                return Err(AgentError::unsupported(
                    format!(
                        "DAG source.camera_profile `{cam}` is not registered in CameraRegistry"
                    ),
                    Some(
                        "Run `img ops` to inspect registered camera profiles or supply `--config`."
                            .to_owned(),
                    ),
                ));
            }
        }

        // Index nodes and enforce unique, non-empty, non-reserved node IDs.
        let mut id_to_idx: BTreeMap<String, usize> = BTreeMap::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            let trimmed = node.id.trim();
            if trimmed.is_empty() {
                return Err(AgentError::schema_invalid(
                    format!("DAG node at index {idx} has an empty id"),
                    None,
                    None,
                ));
            }
            if trimmed == "source" {
                return Err(AgentError::schema_invalid(
                    "DAG node id `source` is reserved for the input image",
                    Some(node.id.clone()),
                    None,
                ));
            }
            if id_to_idx.insert(node.id.clone(), idx).is_some() {
                return Err(AgentError::schema_invalid(
                    format!("duplicate DAG node id `{}`", node.id),
                    Some(node.id.clone()),
                    Some("Use distinct `id` strings for every node in `nodes`.".to_owned()),
                ));
            }
        }

        // Resolve dependency edges (`inputs`) and detect cycles before op validation or topological order.
        let all_inputs_empty = self.nodes.iter().all(|n| n.inputs.is_empty());
        let mut resolved_inputs: Vec<Vec<usize>> = Vec::with_capacity(self.nodes.len());
        let mut effective_input_ids: Vec<Vec<String>> = Vec::with_capacity(self.nodes.len());

        if all_inputs_empty {
            for (i, _) in self.nodes.iter().enumerate() {
                if i == 0 {
                    resolved_inputs.push(Vec::new());
                    effective_input_ids.push(vec!["source".to_owned()]);
                } else {
                    resolved_inputs.push(vec![i - 1]);
                    effective_input_ids.push(vec![self.nodes[i - 1].id.clone()]);
                }
            }
        } else {
            for node in &self.nodes {
                if node.inputs.is_empty() {
                    resolved_inputs.push(Vec::new());
                    effective_input_ids.push(vec!["source".to_owned()]);
                    continue;
                }
                let mut deps = Vec::with_capacity(node.inputs.len());
                for inp in &node.inputs {
                    if inp == "source" {
                        continue;
                    }
                    let Some(&dep_idx) = id_to_idx.get(inp) else {
                        return Err(AgentError::schema_invalid(
                            format!("node `{}` references unknown input `{inp}`", node.id),
                            Some(node.id.clone()),
                            Some("Reference `source` or an existing node `id`.".to_owned()),
                        ));
                    };
                    deps.push(dep_idx);
                }
                resolved_inputs.push(deps);
                effective_input_ids.push(node.inputs.clone());
            }
        }

        let topo_order = topological_sort_or_cycle(&self.nodes, &resolved_inputs)?;

        // Compute out-degrees across original node indices so branching/multi-sink topologies are explicit.
        let mut out_degree = vec![0usize; self.nodes.len()];
        for deps in &resolved_inputs {
            for &dep_idx in deps {
                out_degree[dep_idx] += 1;
            }
        }
        let terminal_nodes: Vec<&str> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|&(i, _)| out_degree[i] == 0)
            .map(|(_, n)| n.id.as_str())
            .collect();
        let terminal_count = terminal_nodes.len();
        let default_terminal = (terminal_count == 1).then(|| terminal_nodes[0]);
        let export_branches = validate_export_specs(
            &self.sinks,
            self.srcset.as_ref(),
            &id_to_idx,
            default_terminal,
            !self.nodes.is_empty(),
        )?;
        if export_branches.is_empty() {
            if self.nodes.len() > 1 && terminal_nodes.len() > 1 {
                return Err(AgentError::schema_invalid(
                    format!(
                        "DAG has multiple disconnected sink nodes ({}); expected a single terminal output",
                        terminal_nodes.join(", ")
                    ),
                    Some(terminal_nodes[0].to_owned()),
                    Some("Wire all branches into a single downstream binary node or remove unused sink nodes.".to_owned()),
                ));
            }
        } else {
            if terminal_nodes.len() > 1 {
                if self.sink.is_some() {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "DAG `sink` is ambiguous with multiple terminal nodes ({}); use `sinks` with explicit `from`",
                            terminal_nodes.join(", ")
                        ),
                        Some(terminal_nodes[0].to_owned()),
                        Some(
                            "Remove top-level `sink` and list every output branch in `sinks`."
                                .to_owned(),
                        ),
                    ));
                }
                let tapped: BTreeSet<&str> =
                    export_branches.iter().map(|b| b.from.as_str()).collect();
                let dangling: Vec<&str> = terminal_nodes
                    .iter()
                    .copied()
                    .filter(|id| !tapped.contains(id))
                    .collect();
                if !dangling.is_empty() {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "DAG has disconnected terminal node(s) not referenced by `sinks`/`srcset` ({})",
                            dangling.join(", ")
                        ),
                        Some(dangling[0].to_owned()),
                        Some(
                            "Reference every terminal branch in `sinks` or remove unused nodes."
                                .to_owned(),
                        ),
                    ));
                }
            }
            // Count each export-tapped node as an extra consumer so point-op
            // fusion stops at tapped intermediates and runner/planner retain them.
            let tapped_unique: BTreeSet<&str> =
                export_branches.iter().map(|b| b.from.as_str()).collect();
            for id in tapped_unique {
                if let Some(&idx) = id_to_idx.get(id) {
                    out_degree[idx] += 1;
                }
            }
        }

        // Validate every node against `OpRegistry`, parse typed parameters, and enforce input arity.
        let mut parsed_nodes = Vec::with_capacity(self.nodes.len());
        for &idx in &topo_order {
            let node = &self.nodes[idx];
            let Some(desc) = ctx.ops().get(&node.op) else {
                return Err(AgentError::unknown_op(&node.id, &node.op));
            };
            let parsed_op = parse_node_op(node)?;
            validate_descriptor_params(node, desc)?;
            let eff_inputs = &effective_input_ids[idx];
            match &parsed_op {
                ParsedDagOp::PorterDuff(_, _) => {
                    if eff_inputs.len() != 2 {
                        return Err(AgentError::schema_invalid(
                            format!(
                                "Porter-Duff node `{}` requires exactly 2 inputs [fg, bg], got {}",
                                node.id,
                                eff_inputs.len()
                            ),
                            Some(node.id.clone()),
                            Some(
                                "Set `inputs: [\"<fg_node_or_source>\", \"<bg_node_or_source>\"]`."
                                    .to_owned(),
                            ),
                        ));
                    }
                }
                ParsedDagOp::Point(_)
                | ParsedDagOp::Stencil(_)
                | ParsedDagOp::Spatial(_)
                | ParsedDagOp::Geometry(_)
                | ParsedDagOp::ApplyStyle(_) => {
                    if eff_inputs.len() != 1 {
                        return Err(AgentError::schema_invalid(
                            format!(
                                "unary node `{}` (`{}`) accepts exactly 1 input, got {}",
                                node.id,
                                node.op,
                                eff_inputs.len()
                            ),
                            Some(node.id.clone()),
                            Some("Pass a single input ID (or `source`) in `inputs`.".to_owned()),
                        ));
                    }
                }
            }
            parsed_nodes.push(ValidatedDagNode {
                id: node.id.clone(),
                inputs: eff_inputs.clone(),
                op_id: node.op.clone(),
                parsed: parsed_op,
                out_degree: out_degree[idx],
            });
        }

        let ir_dag = build_ir_dag(&parsed_nodes);
        let content_hash = self.content_hash()?;

        Ok(ValidatedDag {
            content_hash,
            ordered_nodes: parsed_nodes,
            ir_dag,
            export_branches,
            terminal_count,
        })
    }
}

/// Typed parsed operation for a single DAG node.
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedDagOp {
    Point(Op),
    Stencil(StencilSpec),
    Spatial(SpatialOp),
    Geometry(Box<GeometryTransform>),
    ApplyStyle(Box<DagApplyStyleOp>),
    PorterDuff(PorterDuff, f32),
}

impl ParsedDagOp {
    pub fn halo_radius(&self) -> (u32, u32) {
        match self {
            Self::Point(op) => op.halo_radius(),
            Self::Stencil(spec) => spec.halo_radius(),
            Self::Spatial(sp) => sp.halo_radius(),
            Self::Geometry(tf) => {
                let r = match tf.filter {
                    ResampleFilter::Bilinear => 1,
                    ResampleFilter::Bicubic => 2,
                    ResampleFilter::Lanczos3 => 3,
                };
                (r, r)
            }
            Self::ApplyStyle(_) => (0, 0),
            Self::PorterDuff(pd, _) => pd.halo_radius(),
        }
    }
}

/// Validated node in topological execution order.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedDagNode {
    pub id: String,
    pub inputs: Vec<String>,
    pub op_id: String,
    pub parsed: ParsedDagOp,
    pub out_degree: usize,
}

/// Validated, cycle-free DAG paired with its canonical SHA-256 hash and compiled IR [`DagGraph`].
#[derive(Debug, Clone)]
pub struct ValidatedDag {
    pub content_hash: String,
    pub ordered_nodes: Vec<ValidatedDagNode>,
    pub ir_dag: DagGraph,
    pub(crate) export_branches: Vec<ValidatedExportBranch>,
    pub(crate) terminal_count: usize,
}

fn build_ir_dag(nodes: &[ValidatedDagNode]) -> DagGraph {
    let mut dag = DagGraph::new();
    let mut pending_chain: Option<OpChain> = None;
    let mut prev_node_id: Option<&str> = None;
    let mut prev_out_degree: usize = 0;

    for node in nodes {
        match &node.parsed {
            ParsedDagOp::Point(op) => {
                let can_fuse_with_prev = match &pending_chain {
                    None => true,
                    Some(_) => {
                        prev_out_degree == 1
                            && prev_node_id
                                .is_some_and(|pid| node.inputs.len() == 1 && node.inputs[0] == pid)
                    }
                };
                if !can_fuse_with_prev && let Some(chain) = pending_chain.take() {
                    dag = dag.push(DagNode::OpChain(chain));
                }
                let chain = pending_chain.get_or_insert_with(OpChain::new);
                chain.ops.push(op.clone());
            }
            ParsedDagOp::Stencil(spec) => {
                if let Some(chain) = pending_chain.take() {
                    dag = dag.push(DagNode::OpChain(chain));
                }
                dag = dag.push(DagNode::Stencil(spec.clone()));
            }
            ParsedDagOp::Spatial(_)
            | ParsedDagOp::Geometry(_)
            | ParsedDagOp::ApplyStyle(_)
            | ParsedDagOp::PorterDuff(_, _) => {
                if let Some(chain) = pending_chain.take() {
                    dag = dag.push(DagNode::OpChain(chain));
                }
                let (hx, hy) = node.parsed.halo_radius();
                dag = dag.push(DagNode::HostSpanHook {
                    name: node.op_id.clone(),
                    halo_x: hx,
                    halo_y: hy,
                });
            }
        }
        prev_node_id = Some(node.id.as_str());
        prev_out_degree = node.out_degree;
    }
    if let Some(chain) = pending_chain.take() {
        dag = dag.push(DagNode::OpChain(chain));
    }
    dag
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisitState {
    Unvisited,
    Visiting,
    Visited,
}

fn topological_sort_or_cycle(
    nodes: &[DagNodeSpec],
    deps: &[Vec<usize>],
) -> AgentResult<Vec<usize>> {
    let mut state = vec![VisitState::Unvisited; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());

    fn dfs(
        idx: usize,
        nodes: &[DagNodeSpec],
        deps: &[Vec<usize>],
        state: &mut [VisitState],
        order: &mut Vec<usize>,
    ) -> AgentResult<()> {
        match state[idx] {
            VisitState::Visited => return Ok(()),
            VisitState::Visiting => {
                return Err(AgentError::dag_cycle(
                    &nodes[idx].id,
                    format!("cycle detected involving DAG node `{}`", nodes[idx].id),
                ));
            }
            VisitState::Unvisited => {}
        }
        state[idx] = VisitState::Visiting;
        for &dep in &deps[idx] {
            dfs(dep, nodes, deps, state, order)?;
        }
        state[idx] = VisitState::Visited;
        order.push(idx);
        Ok(())
    }

    for idx in 0..nodes.len() {
        if state[idx] == VisitState::Unvisited {
            dfs(idx, nodes, deps, &mut state, &mut order)?;
        }
    }
    Ok(order)
}

fn parse_node_op(node: &DagNodeSpec) -> AgentResult<ParsedDagOp> {
    let id = &node.id;
    let p = &node.params;
    let parsed = match node.op.as_str() {
        "add" => {
            reject_unknown_keys(id, p, &["value"])?;
            let value = req_vec4_or_scalar(id, p, "value")?;
            ParsedDagOp::Point(Op::Add { value })
        }
        "mul" => {
            reject_unknown_keys(id, p, &["value"])?;
            let value = req_vec4_or_scalar(id, p, "value")?;
            ParsedDagOp::Point(Op::Mul { value })
        }
        "fma" => {
            reject_unknown_keys(id, p, &["mul", "add"])?;
            let mul = req_vec4_or_scalar(id, p, "mul")?;
            let add = req_vec4_or_scalar(id, p, "add")?;
            ParsedDagOp::Point(Op::Fma { mul, add })
        }
        "clamp" => {
            reject_unknown_keys(id, p, &["min", "max"])?;
            let min = opt_vec4_or_scalar(id, p, "min")?.unwrap_or([0.0; 4]);
            let max = opt_vec4_or_scalar(id, p, "max")?.unwrap_or([1.0; 4]);
            ParsedDagOp::Point(Op::Clamp { min, max })
        }
        "gamma" => {
            reject_unknown_keys(id, p, &["gamma"])?;
            let gamma = req_vec4_or_scalar(id, p, "gamma")?;
            ParsedDagOp::Point(Op::Gamma { gamma })
        }
        "levels" => {
            reject_unknown_keys(id, p, &["in_min", "in_max", "gamma", "out_min", "out_max"])?;
            let in_min = opt_vec4_or_scalar(id, p, "in_min")?.unwrap_or([0.0; 4]);
            let in_max = opt_vec4_or_scalar(id, p, "in_max")?.unwrap_or([1.0; 4]);
            let gamma = opt_vec4_or_scalar(id, p, "gamma")?.unwrap_or([1.0; 4]);
            let out_min = opt_vec4_or_scalar(id, p, "out_min")?.unwrap_or([0.0; 4]);
            let out_max = opt_vec4_or_scalar(id, p, "out_max")?.unwrap_or([1.0; 4]);
            ParsedDagOp::Point(Op::Levels {
                in_min,
                in_max,
                gamma,
                out_min,
                out_max,
            })
        }
        "exposure" => {
            reject_unknown_keys(id, p, &["ev"])?;
            let ev = req_f32(id, p, "ev")?;
            ParsedDagOp::Point(Op::Exposure { ev })
        }
        "white_balance" => {
            reject_unknown_keys(id, p, &["scales"])?;
            let scales = req_vec3(id, p, "scales")?;
            ParsedDagOp::Point(Op::WhiteBalance { scales })
        }
        "color_matrix_3x3" => {
            reject_unknown_keys(id, p, &["matrix"])?;
            let matrix = req_mat3(id, p, "matrix")?;
            ParsedDagOp::Point(Op::ColorMatrix3x3 { matrix })
        }
        "color_matrix_4x4" => {
            reject_unknown_keys(id, p, &["matrix"])?;
            let matrix = req_mat4(id, p, "matrix")?;
            ParsedDagOp::Point(Op::ColorMatrix4x4 { matrix })
        }
        "invert" => {
            reject_unknown_keys(id, p, &[])?;
            ParsedDagOp::Point(Op::Invert)
        }
        "threshold" => {
            reject_unknown_keys(id, p, &["threshold", "low", "high", "preserve_alpha"])?;
            let threshold = req_vec4_or_scalar(id, p, "threshold")?;
            let low = opt_vec4_or_scalar(id, p, "low")?.unwrap_or([0.0; 4]);
            let high = opt_vec4_or_scalar(id, p, "high")?.unwrap_or([1.0; 4]);
            let preserve_alpha = opt_bool(id, p, "preserve_alpha")?.unwrap_or(true);
            ParsedDagOp::Point(Op::Threshold {
                threshold,
                low,
                high,
                preserve_alpha,
            })
        }
        "lut_1d" => {
            reject_unknown_keys(id, p, &["table"])?;
            let table = req_vec_f32(id, p, "table")?;
            ParsedDagOp::Point(Op::Lut1D { table })
        }
        "srgb_to_linear" => {
            reject_unknown_keys(id, p, &[])?;
            ParsedDagOp::Point(Op::SrgbToLinear)
        }
        "linear_to_srgb" => {
            reject_unknown_keys(id, p, &[])?;
            ParsedDagOp::Point(Op::LinearToSrgb)
        }
        "rgb_to_luma" => {
            reject_unknown_keys(id, p, &[])?;
            ParsedDagOp::Point(Op::RgbToLuma)
        }
        "premul" => {
            reject_unknown_keys(id, p, &[])?;
            ParsedDagOp::Point(Op::Premul)
        }
        "unpremul" => {
            reject_unknown_keys(id, p, &[])?;
            ParsedDagOp::Point(Op::Unpremul)
        }
        "swizzle" => {
            reject_unknown_keys(id, p, &["order"])?;
            let order = req_u8_4(id, p, "order")?;
            ParsedDagOp::Point(Op::Swizzle { order })
        }
        "depth_convert" => {
            reject_unknown_keys(id, p, &["from", "to"])?;
            let from = req_sample_type(id, p, "from")?;
            let to = req_sample_type(id, p, "to")?;
            ParsedDagOp::Point(Op::DepthConvert { from, to })
        }
        "dither" => {
            reject_unknown_keys(id, p, &["levels", "seed"])?;
            let levels = req_u16(id, p, "levels")?;
            let seed = opt_u64(id, p, "seed")?.unwrap_or(0);
            ParsedDagOp::Point(Op::Dither { levels, seed })
        }
        "tone_map" => {
            reject_unknown_keys(
                id,
                p,
                &["curve", "exposure_ev", "white_point", "chroma_preserve"],
            )?;
            let curve = opt_tone_map_curve(id, p, "curve")?;
            let exposure_ev = opt_f32(id, p, "exposure_ev")?.unwrap_or(0.0);
            let white_point =
                opt_f32(id, p, "white_point")?.unwrap_or(libimg_ops::DEFAULT_TONE_MAP_WHITE_POINT);
            let chroma_preserve = opt_f32(id, p, "chroma_preserve")?
                .unwrap_or(libimg_ops::DEFAULT_TONE_MAP_CHROMA_PRESERVE);
            ParsedDagOp::Point(Op::ToneMap {
                curve,
                exposure_ev,
                white_point,
                chroma_preserve,
            })
        }
        "mask_lerp" => {
            reject_unknown_keys(id, p, &["target", "amount"])?;
            let target = req_vec4_or_scalar(id, p, "target")?;
            let amount = req_f32(id, p, "amount")?;
            ParsedDagOp::Point(Op::MaskLerp { target, amount })
        }
        "gaussian_blur" => {
            reject_unknown_keys(id, p, &["sigma", "mode"])?;
            let sigma = req_f32(id, p, "sigma")?;
            let mode = opt_stencil_mode(id, p, "mode")?.unwrap_or(StencilMode::ReadThrough);
            ParsedDagOp::Stencil(StencilSpec::GaussianBlur { sigma, mode })
        }
        "box_blur" => {
            reject_unknown_keys(id, p, &["radius", "border"])?;
            let radius = req_u32(id, p, "radius")?;
            let border = opt_border_mode(id, p, "border")?.unwrap_or(BorderMode::Clamp);
            ParsedDagOp::Spatial(SpatialOp::BoxBlur { radius, border })
        }
        "sobel" => {
            reject_unknown_keys(id, p, &["border"])?;
            let border = opt_border_mode(id, p, "border")?.unwrap_or(BorderMode::Clamp);
            ParsedDagOp::Spatial(SpatialOp::Sobel { border })
        }
        "convolve_3x3" => {
            reject_unknown_keys(id, p, &["kernel", "border"])?;
            let kernel = req_mat3(id, p, "kernel")?;
            let border = opt_border_mode(id, p, "border")?.unwrap_or(BorderMode::Clamp);
            ParsedDagOp::Spatial(SpatialOp::Convolve3x3 { kernel, border })
        }
        "flip" => {
            reject_unknown_keys(id, p, &["horizontal", "vertical"])?;
            let horizontal = opt_bool(id, p, "horizontal")?.unwrap_or(false);
            let vertical = opt_bool(id, p, "vertical")?.unwrap_or(false);
            ParsedDagOp::Spatial(SpatialOp::Flip {
                horizontal,
                vertical,
            })
        }
        "rotate90" => {
            reject_unknown_keys(id, p, &["quarter_turns"])?;
            let quarter_turns = opt_u32(id, p, "quarter_turns")?.unwrap_or(1);
            ParsedDagOp::Spatial(SpatialOp::Rotate90 { quarter_turns })
        }
        "crop" => {
            reject_unknown_keys(id, p, &["x", "y", "width", "height"])?;
            let x = opt_u32(id, p, "x")?.unwrap_or(0);
            let y = opt_u32(id, p, "y")?.unwrap_or(0);
            let width = req_u32(id, p, "width")?;
            let height = req_u32(id, p, "height")?;
            ParsedDagOp::Spatial(SpatialOp::Crop {
                x,
                y,
                width,
                height,
            })
        }
        op_name @ ("bilinear_resize" | "bicubic_resize" | "lanczos3_resize") => {
            reject_unknown_keys(id, p, &["dst_width", "dst_height", "border"])?;
            let dst_width = req_u32(id, p, "dst_width")?;
            let dst_height = req_u32(id, p, "dst_height")?;
            let border = opt_border_mode(id, p, "border")?.unwrap_or(BorderMode::Clamp);
            let op = match op_name {
                "bilinear_resize" => SpatialOp::BilinearResize {
                    dst_width,
                    dst_height,
                    border,
                },
                "bicubic_resize" => SpatialOp::BicubicResize {
                    dst_width,
                    dst_height,
                    border,
                },
                _ => SpatialOp::Lanczos3Resize {
                    dst_width,
                    dst_height,
                    border,
                },
            };
            ParsedDagOp::Spatial(op)
        }
        "geometry" => {
            reject_unknown_keys(id, p, GeometrySpec::FIELD_NAMES)?;
            let tf = parse_geometry_dag_params(id, p)?;
            ParsedDagOp::Geometry(Box::new(tf))
        }
        "apply_style" => {
            reject_unknown_keys(id, p, DagApplyStyleOp::FIELD_NAMES)?;
            let op = DagApplyStyleOp::from_dag_params(id, p)?;
            ParsedDagOp::ApplyStyle(Box::new(op))
        }
        "porter_duff_over" => {
            reject_unknown_keys(id, p, &["coverage"])?;
            let coverage = opt_f32(id, p, "coverage")?.unwrap_or(1.0);
            ParsedDagOp::PorterDuff(PorterDuff::Over, coverage)
        }
        "porter_duff_in" => {
            reject_unknown_keys(id, p, &["coverage"])?;
            let coverage = opt_f32(id, p, "coverage")?.unwrap_or(1.0);
            ParsedDagOp::PorterDuff(PorterDuff::In, coverage)
        }
        "porter_duff_out" => {
            reject_unknown_keys(id, p, &["coverage"])?;
            let coverage = opt_f32(id, p, "coverage")?.unwrap_or(1.0);
            ParsedDagOp::PorterDuff(PorterDuff::Out, coverage)
        }
        "porter_duff_screen" => {
            reject_unknown_keys(id, p, &["coverage"])?;
            let coverage = opt_f32(id, p, "coverage")?.unwrap_or(1.0);
            ParsedDagOp::PorterDuff(PorterDuff::Screen, coverage)
        }
        "porter_duff_multiply" => {
            reject_unknown_keys(id, p, &["coverage"])?;
            let coverage = opt_f32(id, p, "coverage")?.unwrap_or(1.0);
            ParsedDagOp::PorterDuff(PorterDuff::Multiply, coverage)
        }
        other => return Err(AgentError::unknown_op(id, other)),
    };

    match &parsed {
        ParsedDagOp::Point(op) => op
            .validate()
            .map_err(|e| AgentError::from(e).with_node_id(id)),
        ParsedDagOp::Stencil(spec) => spec
            .validate()
            .map_err(|e| AgentError::from(e).with_node_id(id)),
        ParsedDagOp::Spatial(sp) => sp
            .validate()
            .map_err(|e| AgentError::from(e).with_node_id(id)),
        ParsedDagOp::Geometry(tf) => tf
            .validate()
            .map_err(|e| AgentError::from(e).with_node_id(id)),
        ParsedDagOp::ApplyStyle(_) => Ok(()),
        ParsedDagOp::PorterDuff(_, cov) => {
            if !cov.is_finite() || *cov < 0.0 || *cov > 1.0 {
                return Err(AgentError::schema_invalid(
                    "porter_duff coverage must be finite in [0.0, 1.0]",
                    Some(id.clone()),
                    None,
                ));
            }
            Ok(())
        }
    }?;

    Ok(parsed)
}

/// Enforce parameter bounds advertised by `OpRegistry::to_json_schema` so the
/// DAG/MCP validation boundary stays consistent with published `OpDescriptor` schemas
/// (e.g. `exposure.ev` in `[-20.0, 20.0]`).
fn validate_descriptor_params(node: &DagNodeSpec, desc: &OpDescriptor) -> AgentResult<()> {
    for param in &desc.parameters {
        let Some(val) = node.params.get(&param.name) else {
            if param.required {
                return Err(AgentError::schema_invalid(
                    format!(
                        "node `{}` missing required parameter `{}`",
                        node.id, param.name
                    ),
                    Some(node.id.clone()),
                    None,
                ));
            }
            continue;
        };
        match &param.kind {
            OpParameterKind::Float { min, max, .. } => {
                let Some(f) = val.as_f64() else {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "node `{}` parameter `{}` must be a finite number",
                            node.id, param.name
                        ),
                        Some(node.id.clone()),
                        None,
                    ));
                };
                if !f.is_finite() || f < *min || f > *max {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "node `{}` parameter `{}` ({f}) is outside schema range [{min}, {max}]",
                            node.id, param.name
                        ),
                        Some(node.id.clone()),
                        Some(format!("Provide `{}` within [{min}, {max}].", param.name)),
                    ));
                }
            }
            OpParameterKind::Int { min, max, .. } => {
                let Some(n) = val.as_i64() else {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "node `{}` parameter `{}` must be an integer in [{min}, {max}]",
                            node.id, param.name
                        ),
                        Some(node.id.clone()),
                        None,
                    ));
                };
                if n < *min || n > *max {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "node `{}` parameter `{}` ({n}) is outside schema range [{min}, {max}]",
                            node.id, param.name
                        ),
                        Some(node.id.clone()),
                        Some(format!("Provide `{}` within [{min}, {max}].", param.name)),
                    ));
                }
            }
            OpParameterKind::Bool { .. } => {
                if !val.is_boolean() {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "node `{}` parameter `{}` must be a boolean",
                            node.id, param.name
                        ),
                        Some(node.id.clone()),
                        None,
                    ));
                }
            }
            OpParameterKind::Enum { variants, .. } => {
                let Some(s) = val.as_str() else {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "node `{}` parameter `{}` must be a string",
                            node.id, param.name
                        ),
                        Some(node.id.clone()),
                        None,
                    ));
                };
                if !variants.iter().any(|v| v == s) {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "node `{}` parameter `{}` (`{s}`) is not one of: {}",
                            node.id,
                            param.name,
                            variants.join(", ")
                        ),
                        Some(node.id.clone()),
                        None,
                    ));
                }
            }
            OpParameterKind::String { .. } => {
                if !val.is_string() {
                    return Err(AgentError::schema_invalid(
                        format!(
                            "node `{}` parameter `{}` must be a string",
                            node.id, param.name
                        ),
                        Some(node.id.clone()),
                        None,
                    ));
                }
            }
        }
    }
    Ok(())
}

fn reject_unknown_keys(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    allowed: &[&str],
) -> AgentResult<()> {
    let allowed_set: BTreeSet<&str> = allowed.iter().copied().collect();
    for key in params.keys() {
        if !allowed_set.contains(key.as_str()) {
            return Err(AgentError::schema_invalid(
                format!("node `{node_id}` contains unexpected parameter `{key}`"),
                Some(node_id.to_owned()),
                Some(format!("Allowed parameters: {}", allowed.join(", "))),
            ));
        }
    }
    Ok(())
}

fn req_val<'a>(
    node_id: &str,
    params: &'a BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<&'a Value> {
    params.get(key).ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` missing required parameter `{key}`"),
            Some(node_id.to_owned()),
            None,
        )
    })
}

fn as_f32(node_id: &str, key: &str, val: &Value) -> AgentResult<f32> {
    let f = val.as_f64().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be a finite number"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    let v = f as f32;
    if !v.is_finite() {
        return Err(AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be finite"),
            Some(node_id.to_owned()),
            None,
        ));
    }
    Ok(v)
}

fn req_f32(node_id: &str, params: &BTreeMap<String, Value>, key: &str) -> AgentResult<f32> {
    let v = req_val(node_id, params, key)?;
    as_f32(node_id, key, v)
}

fn opt_f32(node_id: &str, params: &BTreeMap<String, Value>, key: &str) -> AgentResult<Option<f32>> {
    params.get(key).map(|v| as_f32(node_id, key, v)).transpose()
}

fn opt_bool(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<Option<bool>> {
    params
        .get(key)
        .map(|v| {
            v.as_bool().ok_or_else(|| {
                AgentError::schema_invalid(
                    format!("node `{node_id}` parameter `{key}` must be a boolean"),
                    Some(node_id.to_owned()),
                    None,
                )
            })
        })
        .transpose()
}

fn as_u32(node_id: &str, key: &str, val: &Value) -> AgentResult<u32> {
    let u = val.as_u64().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be a non-negative integer"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    u32::try_from(u).map_err(|_| {
        AgentError::from(ImgError::overflow("dag_param_u32", Some(u), None)).with_node_id(node_id)
    })
}

fn req_u32(node_id: &str, params: &BTreeMap<String, Value>, key: &str) -> AgentResult<u32> {
    let v = req_val(node_id, params, key)?;
    as_u32(node_id, key, v)
}

fn opt_u32(node_id: &str, params: &BTreeMap<String, Value>, key: &str) -> AgentResult<Option<u32>> {
    params.get(key).map(|v| as_u32(node_id, key, v)).transpose()
}

fn req_u16(node_id: &str, params: &BTreeMap<String, Value>, key: &str) -> AgentResult<u16> {
    let u = req_val(node_id, params, key)?.as_u64().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be an unsigned integer"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    u16::try_from(u).map_err(|_| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}`={u} out of u16 range"),
            Some(node_id.to_owned()),
            None,
        )
    })
}

fn opt_u64(node_id: &str, params: &BTreeMap<String, Value>, key: &str) -> AgentResult<Option<u64>> {
    params
        .get(key)
        .map(|v| {
            v.as_u64().ok_or_else(|| {
                AgentError::schema_invalid(
                    format!("node `{node_id}` parameter `{key}` must be an unsigned integer"),
                    Some(node_id.to_owned()),
                    None,
                )
            })
        })
        .transpose()
}

fn parse_vec4_or_scalar(node_id: &str, key: &str, val: &Value) -> AgentResult<[f32; 4]> {
    if let Some(f) = val.as_f64() {
        let s = f as f32;
        if !s.is_finite() {
            return Err(AgentError::schema_invalid(
                format!("node `{node_id}` parameter `{key}` must be finite"),
                Some(node_id.to_owned()),
                None,
            ));
        }
        return Ok([s; 4]);
    }
    let arr = val.as_array().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be a number or [f32; 4]"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    if arr.len() != 4 {
        return Err(AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must have length 4"),
            Some(node_id.to_owned()),
            None,
        ));
    }
    Ok([
        as_f32(node_id, key, &arr[0])?,
        as_f32(node_id, key, &arr[1])?,
        as_f32(node_id, key, &arr[2])?,
        as_f32(node_id, key, &arr[3])?,
    ])
}

fn req_vec4_or_scalar(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<[f32; 4]> {
    let v = req_val(node_id, params, key)?;
    parse_vec4_or_scalar(node_id, key, v)
}

fn opt_vec4_or_scalar(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<Option<[f32; 4]>> {
    params
        .get(key)
        .map(|v| parse_vec4_or_scalar(node_id, key, v))
        .transpose()
}

fn req_vec3(node_id: &str, params: &BTreeMap<String, Value>, key: &str) -> AgentResult<[f32; 3]> {
    let arr = req_val(node_id, params, key)?.as_array().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be [f32; 3]"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    if arr.len() != 3 {
        return Err(AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must have length 3"),
            Some(node_id.to_owned()),
            None,
        ));
    }
    Ok([
        as_f32(node_id, key, &arr[0])?,
        as_f32(node_id, key, &arr[1])?,
        as_f32(node_id, key, &arr[2])?,
    ])
}

fn req_vec_f32(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<Vec<f32>> {
    let arr = req_val(node_id, params, key)?.as_array().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be an array of numbers"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(as_f32(node_id, key, item)?);
    }
    Ok(out)
}

fn req_u8_4(node_id: &str, params: &BTreeMap<String, Value>, key: &str) -> AgentResult<[u8; 4]> {
    let arr = req_val(node_id, params, key)?.as_array().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be [u8; 4]"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    if arr.len() != 4 {
        return Err(AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must have length 4"),
            Some(node_id.to_owned()),
            None,
        ));
    }
    let mut out = [0u8; 4];
    for (i, v) in arr.iter().enumerate() {
        let u = v.as_u64().ok_or_else(|| {
            AgentError::schema_invalid(
                format!("node `{node_id}` parameter `{key}[{i}]` must be 0..=3"),
                Some(node_id.to_owned()),
                None,
            )
        })?;
        out[i] = u8::try_from(u).map_err(|_| {
            AgentError::schema_invalid(
                format!("node `{node_id}` parameter `{key}[{i}]` out of u8 range"),
                Some(node_id.to_owned()),
                None,
            )
        })?;
    }
    Ok(out)
}

fn req_mat3(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<[[f32; 3]; 3]> {
    let rows = req_val(node_id, params, key)?.as_array().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be [[f32; 3]; 3]"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    if rows.len() != 3 {
        return Err(AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must have 3 rows"),
            Some(node_id.to_owned()),
            None,
        ));
    }
    let mut out = [[0.0f32; 3]; 3];
    for (r, row_val) in rows.iter().enumerate() {
        let cols = row_val.as_array().ok_or_else(|| {
            AgentError::schema_invalid(
                format!("node `{node_id}` parameter `{key}[{r}]` must be [f32; 3]"),
                Some(node_id.to_owned()),
                None,
            )
        })?;
        if cols.len() != 3 {
            return Err(AgentError::schema_invalid(
                format!("node `{node_id}` parameter `{key}[{r}]` must have 3 columns"),
                Some(node_id.to_owned()),
                None,
            ));
        }
        for (c, v) in cols.iter().enumerate() {
            out[r][c] = as_f32(node_id, key, v)?;
        }
    }
    Ok(out)
}

fn req_mat4(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<[[f32; 4]; 4]> {
    let rows = req_val(node_id, params, key)?.as_array().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be [[f32; 4]; 4]"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    if rows.len() != 4 {
        return Err(AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must have 4 rows"),
            Some(node_id.to_owned()),
            None,
        ));
    }
    let mut out = [[0.0f32; 4]; 4];
    for (r, row_val) in rows.iter().enumerate() {
        let cols = row_val.as_array().ok_or_else(|| {
            AgentError::schema_invalid(
                format!("node `{node_id}` parameter `{key}` row {r} must be [f32; 4]"),
                Some(node_id.to_owned()),
                None,
            )
        })?;
        if cols.len() != 4 {
            return Err(AgentError::schema_invalid(
                format!("node `{node_id}` parameter `{key}` row {r} must have 4 columns"),
                Some(node_id.to_owned()),
                None,
            ));
        }
        for (c, cell) in cols.iter().enumerate() {
            let v = cell.as_f64().ok_or_else(|| {
                AgentError::schema_invalid(
                    format!("node `{node_id}` parameter `{key}`[{r}][{c}] must be numeric"),
                    Some(node_id.to_owned()),
                    None,
                )
            })?;
            if !v.is_finite() {
                return Err(AgentError::schema_invalid(
                    format!("node `{node_id}` parameter `{key}`[{r}][{c}] must be finite"),
                    Some(node_id.to_owned()),
                    None,
                ));
            }
            out[r][c] = v as f32;
        }
    }
    Ok(out)
}

fn opt_tone_map_curve(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<libimg_ops::ToneMapCurve> {
    let Some(val) = params.get(key) else {
        return Ok(libimg_ops::ToneMapCurve::default());
    };
    let s = val.as_str().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be a tone_map curve string"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    libimg_ops::ToneMapCurve::from_id(s).ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` unknown tone_map curve `{s}`"),
            Some(node_id.to_owned()),
            Some("Expected one of: reinhard, aces, agx, filmic.".to_owned()),
        )
    })
}

fn req_sample_type(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<SampleType> {
    let s = req_val(node_id, params, key)?.as_str().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be sample type string"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    match s {
        "u8" => Ok(SampleType::U8),
        "u16" => Ok(SampleType::U16),
        "f16" => Ok(SampleType::F16),
        "f32" => Ok(SampleType::F32),
        other => Err(AgentError::schema_invalid(
            format!("node `{node_id}` unknown sample type `{other}`"),
            Some(node_id.to_owned()),
            Some("Expected one of: u8, u16, f16, f32.".to_owned()),
        )),
    }
}

fn opt_border_mode(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<Option<BorderMode>> {
    let Some(v) = params.get(key) else {
        return Ok(None);
    };
    let s = v.as_str().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be string"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    match s {
        "clamp" => Ok(Some(BorderMode::Clamp)),
        "zero" => Ok(Some(BorderMode::Zero)),
        "reflect" => Ok(Some(BorderMode::Reflect)),
        other => Err(AgentError::schema_invalid(
            format!("node `{node_id}` unknown border mode `{other}`"),
            Some(node_id.to_owned()),
            Some("Expected one of: clamp, zero, reflect.".to_owned()),
        )),
    }
}

fn opt_stencil_mode(
    node_id: &str,
    params: &BTreeMap<String, Value>,
    key: &str,
) -> AgentResult<Option<StencilMode>> {
    let Some(v) = params.get(key) else {
        return Ok(None);
    };
    let s = v.as_str().ok_or_else(|| {
        AgentError::schema_invalid(
            format!("node `{node_id}` parameter `{key}` must be string"),
            Some(node_id.to_owned()),
            None,
        )
    })?;
    match s {
        "read_through" => Ok(Some(StencilMode::ReadThrough)),
        "domain_restricted" => Ok(Some(StencilMode::DomainRestricted)),
        other => Err(AgentError::schema_invalid(
            format!("node `{node_id}` unknown stencil mode `{other}`"),
            Some(node_id.to_owned()),
            Some("Expected one of: read_through, domain_restricted.".to_owned()),
        )),
    }
}

fn write_canonical_value(val: &Value, out: &mut String, path: &str) -> AgentResult<()> {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(AgentError::schema_invalid(
                        format!("non-finite number at `{path}`"),
                        None,
                        None,
                    ));
                }
                if f == 0.0 {
                    out.push('0');
                } else {
                    out.push_str(&f.to_string());
                }
            } else {
                return Err(AgentError::schema_invalid(
                    format!("unsupported non-finite number at `{path}`"),
                    None,
                    None,
                ));
            }
        }
        Value::String(s) => write_canonical_string(s, out),
        Value::Array(arr) => {
            out.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_value(item, out, &format!("{path}[{idx}]"))?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_string(k, out);
                out.push(':');
                write_canonical_value(v, out, &format!("{path}.{k}"))?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_canonical_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
