use libimg_core::{BudgetKind, DecodeCapabilities, ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::{ByteRange, CoalescedSpan, RangeCoalescer};
use serde::{Deserialize, Serialize};

use crate::mask::{MASK_TILE_EDGE, Mask};
use crate::mask_ops::{StencilMode, gaussian_kernel_1d, halo_expand};
use crate::opchain::{CompiledOpChain, OpChain};

/// Stencil kernel specification in a [`DagNode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "stencil", rename_all = "snake_case")]
pub enum StencilSpec {
    GaussianBlur {
        sigma: f32,
        mode: StencilMode,
    },
    Unsharp {
        sigma: f32,
        amount: f32,
        threshold: f32,
        mode: StencilMode,
    },
    Separable {
        kernel_x: Vec<f32>,
        kernel_y: Vec<f32>,
        mode: StencilMode,
    },
}

impl StencilSpec {
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::GaussianBlur { sigma, .. } => {
                if !sigma.is_finite() || *sigma < 0.0 || *sigma > 256.0 {
                    return Err(ImgError::malformed(
                        "gaussian blur sigma out of supported range [0, 256]",
                        None,
                    ));
                }
            }
            Self::Unsharp {
                sigma,
                amount,
                threshold,
                ..
            } => {
                if !sigma.is_finite()
                    || *sigma < 0.0
                    || *sigma > 256.0
                    || !amount.is_finite()
                    || !threshold.is_finite()
                    || *threshold < 0.0
                {
                    return Err(ImgError::malformed(
                        "invalid unsharp parameters in DagNode",
                        None,
                    ));
                }
            }
            Self::Separable {
                kernel_x, kernel_y, ..
            } => {
                if kernel_x.is_empty()
                    || kernel_x.len().is_multiple_of(2)
                    || kernel_y.is_empty()
                    || kernel_y.len().is_multiple_of(2)
                {
                    return Err(ImgError::malformed(
                        "separable kernel lengths must be non-zero odd integers",
                        None,
                    ));
                }
                if kernel_x.len() > 513 || kernel_y.len() > 513 {
                    return Err(ImgError::malformed_bounds(
                        "separable kernel length exceeds max 513",
                        None,
                        513,
                        kernel_x.len().max(kernel_y.len()) as u64,
                    ));
                }
                for &k in kernel_x.iter().chain(kernel_y.iter()) {
                    if !k.is_finite() {
                        return Err(ImgError::malformed(
                            "separable kernel contains non-finite value",
                            None,
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Spatial halo radius `(rx, ry)` required by this stencil.
    pub fn halo_radius(&self) -> (u32, u32) {
        match self {
            Self::GaussianBlur { sigma, .. } | Self::Unsharp { sigma, .. } => {
                if *sigma <= 0.0 {
                    (0, 0)
                } else {
                    let k = gaussian_kernel_1d(*sigma);
                    let r = ((k.len() - 1) / 2) as u32;
                    (r, r)
                }
            }
            Self::Separable {
                kernel_x, kernel_y, ..
            } => (
                ((kernel_x.len() - 1) / 2) as u32,
                ((kernel_y.len() - 1) / 2) as u32,
            ),
        }
    }
}

/// Typed stage in a linear or branched image processing DAG (`libimg.dag@v1`, zero mini-DSL).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DagNode {
    /// Fusible pointwise/color [`OpChain`] (`halo = (0, 0)`).
    OpChain(OpChain),
    /// 2D spatial stencil (`halo = (rx, ry)`).
    Stencil(StencilSpec),
    /// Native Rust span closure fusion barrier (`halo = (rx, ry)`, default `(0, 0)`).
    HostSpanHook {
        name: String,
        halo_x: u32,
        halo_y: u32,
    },
}

impl DagNode {
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::OpChain(chain) => {
                for op in &chain.ops {
                    op.validate()?;
                }
                Ok(())
            }
            Self::Stencil(spec) => spec.validate(),
            Self::HostSpanHook {
                name,
                halo_x,
                halo_y,
            } => {
                if name.trim().is_empty() {
                    return Err(ImgError::malformed(
                        "HostSpanHook name cannot be empty",
                        None,
                    ));
                }
                if *halo_x > 512 || *halo_y > 512 {
                    return Err(ImgError::malformed_bounds(
                        "HostSpanHook halo radius exceeds 512",
                        None,
                        512,
                        u64::from((*halo_x).max(*halo_y)),
                    ));
                }
                Ok(())
            }
        }
    }

    #[inline]
    pub fn halo_radius(&self) -> (u32, u32) {
        match self {
            Self::OpChain(_) => (0, 0),
            Self::Stencil(spec) => spec.halo_radius(),
            Self::HostSpanHook { halo_x, halo_y, .. } => (*halo_x, *halo_y),
        }
    }
}

/// Mapping from canonical `64x64` source tiles (or strips) to encoded [`ByteRange`]s.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileByteMap {
    pub grid: (u32, u32),
    pub ranges: Vec<Option<ByteRange>>,
}

impl TileByteMap {
    /// Construct a validated [`TileByteMap`] matching `grid = (cols, rows)` and budget bounds.
    pub fn new(
        grid: (u32, u32),
        ranges: Vec<Option<ByteRange>>,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        let (cols, rows) = grid;
        let expected = u64::from(cols)
            .checked_mul(u64::from(rows))
            .ok_or_else(|| {
                ImgError::overflow(
                    "tile_byte_map_len",
                    Some(u64::from(cols)),
                    Some(u64::from(rows)),
                )
            })?;
        if expected > budget.max_tile_count {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TileCount,
                budget.max_tile_count,
                expected,
            ));
        }
        if ranges.len() as u64 != expected {
            return Err(ImgError::malformed_bounds(
                "TileByteMap ranges length does not match grid",
                None,
                expected,
                ranges.len() as u64,
            ));
        }
        for r in ranges.iter().flatten() {
            let _ = r.end()?;
        }
        Ok(Self { grid, ranges })
    }

    /// Lookup [`ByteRange`] for tile `(tx, ty)`.
    #[inline]
    pub fn get(&self, tx: u32, ty: u32) -> Option<ByteRange> {
        if tx >= self.grid.0 || ty >= self.grid.1 {
            return None;
        }
        self.ranges[(ty as usize) * (self.grid.0 as usize) + (tx as usize)]
    }
}

/// Validated, fusible pipeline graph (`libimg.dag@v1`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DagGraph {
    pub version: String,
    pub nodes: Vec<DagNode>,
}

impl DagGraph {
    pub const SCHEMA_VERSION: &'static str = "libimg.dag@v1";

    pub fn new() -> Self {
        Self {
            version: Self::SCHEMA_VERSION.to_owned(),
            nodes: Vec::new(),
        }
    }

    #[must_use]
    pub fn push(mut self, node: DagNode) -> Self {
        self.nodes.push(node);
        self
    }

    /// Validate graph structure, depth limits, and compile adjacent `OpChain` nodes.
    pub fn compile(&self, budget: &ResourceBudget) -> ImgResult<CompiledDag> {
        budget.validate()?;
        if !self.version.is_empty() && self.version != Self::SCHEMA_VERSION {
            return Err(ImgError::unsupported(
                format!("unsupported DAG schema version: {}", self.version),
                None,
            ));
        }
        if self.nodes.len() > budget.max_recursion_depth as usize {
            return Err(ImgError::budget_exceeded(
                BudgetKind::RecursionDepth,
                u64::from(budget.max_recursion_depth),
                self.nodes.len() as u64,
            ));
        }

        let mut stages: Vec<CompiledDagStage> = Vec::new();
        for node in &self.nodes {
            node.validate()?;
            match node {
                DagNode::OpChain(chain) => {
                    // Merge adjacent OpChain nodes before algebraic compilation!
                    if let Some(CompiledDagStage::OpChain { raw_ops, .. }) = stages.last_mut() {
                        raw_ops.ops.extend(chain.ops.iter().cloned());
                    } else {
                        stages.push(CompiledDagStage::OpChain {
                            raw_ops: chain.clone(),
                            compiled: chain.compile_with_budget(budget)?,
                        });
                    }
                }
                DagNode::Stencil(spec) => {
                    stages.push(CompiledDagStage::Stencil(spec.clone()));
                }
                DagNode::HostSpanHook {
                    name,
                    halo_x,
                    halo_y,
                } => {
                    stages.push(CompiledDagStage::HostSpanHook {
                        name: name.clone(),
                        halo_x: *halo_x,
                        halo_y: *halo_y,
                    });
                }
            }
        }

        for stage in &mut stages {
            if let CompiledDagStage::OpChain { raw_ops, compiled } = stage {
                *compiled = raw_ops.compile_with_budget(budget)?;
            }
        }

        Ok(CompiledDag { stages })
    }
}

/// Fused stage in a [`CompiledDag`].
#[derive(Debug, Clone, PartialEq)]
pub enum CompiledDagStage {
    OpChain {
        raw_ops: OpChain,
        compiled: CompiledOpChain,
    },
    Stencil(StencilSpec),
    HostSpanHook {
        name: String,
        halo_x: u32,
        halo_y: u32,
    },
}

impl CompiledDagStage {
    #[inline]
    pub fn halo_radius(&self) -> (u32, u32) {
        match self {
            Self::OpChain { .. } => (0, 0),
            Self::Stencil(spec) => spec.halo_radius(),
            Self::HostSpanHook { halo_x, halo_y, .. } => (*halo_x, *halo_y),
        }
    }
}

/// Output of backward stencil-halo propagation across a [`CompiledDag`].
#[derive(Debug, Clone, PartialEq)]
pub struct DagPlan {
    /// Per-stage required support masks `[M_0, M_1, ..., M_out]` (`len == stages.len() + 1`).
    pub stage_masks: Vec<Mask>,
    /// Exact `(tx, ty)` source tiles required by `M_0` after intersecting with `DecodeCapabilities`.
    pub required_source_tiles: Vec<(u32, u32)>,
    /// Exact uncoalesced source [`ByteRange`]s for required tiles.
    pub required_byte_ranges: Vec<ByteRange>,
    /// Coalesced spans planned by [`RangeCoalescer`].
    pub coalesced_spans: Vec<CoalescedSpan>,
    pub total_source_tiles: usize,
    pub skipped_source_tiles: usize,
}

impl DagPlan {
    /// Source tile fetch ratio in `[0.0, 1.0]`.
    pub fn active_tile_fraction(&self) -> f64 {
        if self.total_source_tiles == 0 {
            0.0
        } else {
            (self.required_source_tiles.len() as f64) / (self.total_source_tiles as f64)
        }
    }
}

/// Compiled DAG capable of backward stencil-halo propagation (`M_{k-1} = support(M_k) ⊕ B(rx, ry)`).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledDag {
    pub stages: Vec<CompiledDagStage>,
}

impl CompiledDag {
    /// Backward stencil-halo propagation from output mask `output_mask` to source tiles and byte ranges.
    pub fn plan_backward(
        &self,
        output_mask: &Mask,
        capabilities: &DecodeCapabilities,
        tile_bytes: Option<&TileByteMap>,
        coalescer: RangeCoalescer,
        source_len: Option<u64>,
        budget: &ResourceBudget,
    ) -> ImgResult<DagPlan> {
        budget.validate()?;
        let n = self.stages.len();
        let mut masks_rev = Vec::with_capacity(n + 1);
        masks_rev.push(output_mask.clone());

        for stage in self.stages.iter().rev() {
            let cur = masks_rev.last().expect("output_mask pushed");
            let (rx, ry) = stage.halo_radius();
            let prev = if rx == 0 && ry == 0 {
                cur.clone()
            } else {
                halo_expand(cur, rx, ry, budget)?
            };
            masks_rev.push(prev);
        }
        masks_rev.reverse();

        let m0 = &masks_rev[0];
        let (cols, rows) = m0.grid_dims();
        let total_source_tiles = (cols as usize) * (rows as usize);

        if let Some(tmap) = tile_bytes
            && tmap.grid != (cols, rows)
        {
            return Err(ImgError::malformed(
                format!(
                    "TileByteMap grid {:?} does not match mask grid {:?}",
                    tmap.grid,
                    (cols, rows)
                ),
                None,
            ));
        }

        // Intersect M_0 with DecodeCapabilities to derive exact required source tiles.
        let required_source_tiles = collect_required_tiles(m0, capabilities);
        let skipped_source_tiles = total_source_tiles.saturating_sub(required_source_tiles.len());

        let mut required_byte_ranges = Vec::new();
        if let Some(tmap) = tile_bytes {
            for &(tx, ty) in &required_source_tiles {
                if let Some(range) = tmap.get(tx, ty)
                    && !range.is_empty()
                {
                    required_byte_ranges.push(range);
                }
            }
        }

        if (required_byte_ranges.len() as u64) > budget.max_range_requests {
            return Err(ImgError::budget_exceeded(
                BudgetKind::RangeRequests,
                budget.max_range_requests,
                required_byte_ranges.len() as u64,
            ));
        }

        let total_req_bytes: u64 = required_byte_ranges
            .iter()
            .try_fold(0u64, |acc, r| acc.checked_add(r.len))
            .ok_or_else(|| ImgError::overflow("dag_required_bytes", None, None))?;
        if total_req_bytes > budget.max_bytes_read {
            return Err(ImgError::budget_exceeded(
                BudgetKind::BytesRead,
                budget.max_bytes_read,
                total_req_bytes,
            ));
        }

        let coalesced_spans = if required_byte_ranges.is_empty() {
            Vec::new()
        } else {
            coalescer.plan(&required_byte_ranges, source_len)?
        };

        Ok(DagPlan {
            stage_masks: masks_rev,
            required_source_tiles,
            required_byte_ranges,
            coalesced_spans,
            total_source_tiles,
            skipped_source_tiles,
        })
    }
}

fn collect_required_tiles(m0: &Mask, caps: &DecodeCapabilities) -> Vec<(u32, u32)> {
    if m0.is_empty() {
        return Vec::new();
    }
    let (cols, rows) = m0.grid_dims();
    match caps.seek_tier {
        SeekTier::TierATile2D | SeekTier::TierAMinusGroup2D => {
            if caps.tile_grid.is_some() {
                m0.active_tiles()
                    .into_iter()
                    .map(|(tx, ty, _)| (tx, ty))
                    .collect()
            } else {
                // Single-tile bitstream: all tiles in image must be decoded if any pixel is active.
                all_tiles(cols, rows)
            }
        }
        SeekTier::TierBStrip1D | SeekTier::TierBMinusRestartScan => {
            // Strip/restart-scan: full tile rows containing any active tile.
            let mut out = Vec::new();
            for ty in 0..rows {
                let row_active = (0..cols).any(|tx| m0.tile_tag(tx, ty).is_active());
                if row_active {
                    for tx in 0..cols {
                        out.push((tx, ty));
                    }
                }
            }
            out
        }
        SeekTier::TierCSequential => {
            if caps.early_abort_scanline {
                let max_ty = (m0.active_bbox().bottom_saturating() - 1) / MASK_TILE_EDGE;
                let mut out = Vec::new();
                for ty in 0..=max_ty.min(rows.saturating_sub(1)) {
                    for tx in 0..cols {
                        out.push((tx, ty));
                    }
                }
                out
            } else {
                all_tiles(cols, rows)
            }
        }
        SeekTier::TierCMinusMultiPass => all_tiles(cols, rows),
    }
}

fn all_tiles(cols: u32, rows: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity((cols as usize) * (rows as usize));
    for ty in 0..rows {
        for tx in 0..cols {
            out.push((tx, ty));
        }
    }
    out
}
