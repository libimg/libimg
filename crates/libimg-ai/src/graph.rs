//! Stateless, pure-Rust `TensorOp` / `VisionGraph` DAG representation,
//! BatchNorm folding helpers, [`WeightStore`], and deterministic `<= 12`-worker
//! CPU executor ([`CpuVisionBackend`]).
//!
//! All arithmetic is strictly FMA-free (separate IEEE-754 multiply and add; no
//! fused multiply-add intrinsics) and every output element executes the same
//! accumulation order regardless of worker count, guaranteeing 0-ULP determinism
//! between `1T` and `12T` as well as between portable safe and `libimg-simd`
//! dispatch.

use std::collections::{BTreeMap, BTreeSet};

use libimg_core::{BudgetTracker, ImgError, ImgResult, ResourceBudget};
use libimg_hal::CpuBackend;
use serde::{Deserialize, Serialize};

use crate::align::canon_zero_f32;
use crate::parallel::{DEFAULT_AI_PARALLEL_WORK, for_each_row_group_parallel, resolve_workers};
use crate::safetensors::SafeTensorsFile;
use crate::tensor::{
    AiTensor, MAX_EXACT_F32_INDEX, MAX_TENSOR_RANK, ModelManifest, TensorDType, TensorShape,
    decode_exact_f32_index,
};
use crate::vector::{cosine_dot_f32_batch, dot_f32, simd_compiled};

/// Maximum number of compute nodes allowed in a single [`VisionGraph`].
pub const MAX_GRAPH_NODES: usize = 4_096;

/// `sqrt(2 / pi)` used by the standard tanh-approximated GELU activation.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

/// Cubic coefficient in the Hendrycks & Gimpel tanh GELU approximation.
const GELU_CUBIC: f64 = 0.044_715;

/// Typed handle referencing a graph input or prior node output in [`VisionGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TensorId(pub usize);

/// Spatial parameters for [`TensorOp::Conv2d`] and [`TensorOp::DepthwiseConv2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conv2dParams {
    /// `[stride_h, stride_w]` (each `>= 1`).
    pub stride: [usize; 2],
    /// Symmetric zero padding `[pad_h, pad_w]`.
    pub padding: [usize; 2],
    /// Kernel dilation `[dilation_h, dilation_w]` (each `>= 1`).
    pub dilation: [usize; 2],
}

impl Default for Conv2dParams {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
        }
    }
}

impl Conv2dParams {
    /// Validate strictly positive stride and dilation.
    pub fn validate(&self) -> ImgResult<()> {
        if self.stride[0] == 0 || self.stride[1] == 0 {
            return Err(ImgError::malformed(
                "Conv2d stride must be strictly positive",
                None,
            ));
        }
        if self.dilation[0] == 0 || self.dilation[1] == 0 {
            return Err(ImgError::malformed(
                "Conv2d dilation must be strictly positive",
                None,
            ));
        }
        Ok(())
    }

    /// Compute checked output spatial dimensions `(out_h, out_w)`.
    pub fn output_hw(
        &self,
        in_h: usize,
        in_w: usize,
        kh: usize,
        kw: usize,
    ) -> ImgResult<[usize; 2]> {
        self.validate()?;
        let oh = conv_out_dim(
            in_h,
            kh,
            self.stride[0],
            self.padding[0],
            self.dilation[0],
            "height",
        )?;
        let ow = conv_out_dim(
            in_w,
            kw,
            self.stride[1],
            self.padding[1],
            self.dilation[1],
            "width",
        )?;
        Ok([oh, ow])
    }
}

/// Spatial parameters for [`TensorOp::MaxPool2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pool2dParams {
    /// Window size `[kernel_h, kernel_w]` (each `>= 1`).
    pub kernel: [usize; 2],
    /// `[stride_h, stride_w]` (each `>= 1`).
    pub stride: [usize; 2],
    /// Symmetric padding `[pad_h, pad_w]` (each strictly `< kernel` so every
    /// output window overlaps at least one valid input pixel).
    pub padding: [usize; 2],
}

impl Pool2dParams {
    /// Validate kernel, stride, and `padding < kernel`.
    pub fn validate(&self) -> ImgResult<()> {
        if self.kernel[0] == 0 || self.kernel[1] == 0 {
            return Err(ImgError::malformed(
                "MaxPool2d kernel must be strictly positive",
                None,
            ));
        }
        if self.stride[0] == 0 || self.stride[1] == 0 {
            return Err(ImgError::malformed(
                "MaxPool2d stride must be strictly positive",
                None,
            ));
        }
        if self.padding[0] >= self.kernel[0] || self.padding[1] >= self.kernel[1] {
            return Err(ImgError::malformed(
                format!(
                    "MaxPool2d padding {:?} must be strictly smaller than kernel {:?}",
                    self.padding, self.kernel
                ),
                None,
            ));
        }
        Ok(())
    }

    /// Compute checked output spatial dimensions `(out_h, out_w)`.
    pub fn output_hw(&self, in_h: usize, in_w: usize) -> ImgResult<[usize; 2]> {
        self.validate()?;
        let oh = conv_out_dim(
            in_h,
            self.kernel[0],
            self.stride[0],
            self.padding[0],
            1,
            "height",
        )?;
        let ow = conv_out_dim(
            in_w,
            self.kernel[1],
            self.stride[1],
            self.padding[1],
            1,
            "width",
        )?;
        Ok([oh, ow])
    }
}

fn conv_out_dim(
    in_d: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    axis: &str,
) -> ImgResult<usize> {
    if in_d == 0 || k == 0 {
        return Err(ImgError::malformed(
            format!("spatial {axis} and kernel size must be strictly positive"),
            None,
        ));
    }
    let eff_k = (k - 1)
        .checked_mul(dilation)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            ImgError::overflow(
                "conv_effective_kernel",
                Some(k as u64),
                Some(dilation as u64),
            )
        })?;
    let padded = pad
        .checked_mul(2)
        .and_then(|v| v.checked_add(in_d))
        .ok_or_else(|| {
            ImgError::overflow("conv_padded_dim", Some(in_d as u64), Some(pad as u64))
        })?;
    if padded < eff_k {
        return Err(ImgError::malformed_bounds(
            format!("padded {axis} ({padded}) is smaller than effective kernel ({eff_k})"),
            None,
            eff_k as u64,
            padded as u64,
        ));
    }
    Ok((padded - eff_k) / stride + 1)
}

/// Borrowed inference-time BatchNorm parameters for folding helpers.
#[derive(Debug, Clone, Copy)]
pub struct BatchNormStats<'a> {
    /// Per-channel learned scale (`[C]`).
    pub gamma: &'a [f32],
    /// Per-channel learned shift (`[C]`).
    pub beta: &'a [f32],
    /// Per-channel running mean (`[C]`).
    pub running_mean: &'a [f32],
    /// Per-channel non-negative running variance (`[C]`).
    pub running_var: &'a [f32],
    /// Strictly positive variance epsilon.
    pub eps: f32,
}

/// Fold inference-time BatchNorm `(gamma, beta, mean, var, eps)` into
/// per-channel affine `(scale, shift)` such that `y = x * scale + shift`.
pub fn fold_batch_norm(stats: BatchNormStats<'_>) -> ImgResult<(Vec<f32>, Vec<f32>)> {
    let c = stats.gamma.len();
    if c == 0 {
        return Err(ImgError::malformed(
            "BatchNorm channel count must be non-zero",
            None,
        ));
    }
    if stats.beta.len() != c || stats.running_mean.len() != c || stats.running_var.len() != c {
        return Err(ImgError::malformed(
            "BatchNorm gamma/beta/running_mean/running_var lengths must match",
            None,
        ));
    }
    if !stats.eps.is_finite() || stats.eps <= 0.0 {
        return Err(ImgError::malformed(
            format!("BatchNorm eps must be finite and > 0, got {}", stats.eps),
            None,
        ));
    }
    let eps = f64::from(stats.eps);
    let mut scale = Vec::with_capacity(c);
    let mut shift = Vec::with_capacity(c);
    for i in 0..c {
        let g = stats.gamma[i];
        let b = stats.beta[i];
        let m = stats.running_mean[i];
        let v = stats.running_var[i];
        if !(g.is_finite() && b.is_finite() && m.is_finite() && v.is_finite()) || v < 0.0 {
            return Err(ImgError::malformed(
                format!("invalid BatchNorm parameter at channel {i} (var must be finite >= 0)"),
                Some(i as u64),
            ));
        }
        let inv_std = 1.0 / (f64::from(v) + eps).sqrt();
        let sc = f64::from(g) * inv_std;
        let sh = f64::from(b) - f64::from(m) * sc;
        let sc_f = sc as f32;
        let sh_f = sh as f32;
        if !sc_f.is_finite() || !sh_f.is_finite() {
            return Err(ImgError::malformed(
                format!("folded BatchNorm overflowed f32 at channel {i}"),
                Some(i as u64),
            ));
        }
        scale.push(canon_zero_f32(sc_f));
        shift.push(canon_zero_f32(sh_f));
    }
    Ok((scale, shift))
}

/// Fold inference-time BatchNorm directly into a `Conv2d` or `DepthwiseConv2d`
/// weight `[Cout, Cin_or_1, Kh, Kw]` and optional bias `[Cout]`.
pub fn fold_batch_norm_into_conv(
    weight: &AiTensor,
    bias: Option<&AiTensor>,
    stats: BatchNormStats<'_>,
    budget: &ResourceBudget,
) -> ImgResult<(AiTensor, AiTensor)> {
    let [cout, cin, kh, kw] = weight.shape().as_nchw("fold_batch_norm_into_conv weight")?;
    weight.check_finite("conv_weight")?;
    if stats.gamma.len() != cout {
        return Err(ImgError::malformed_bounds(
            "BatchNorm channel count does not match conv output channels",
            None,
            cout as u64,
            stats.gamma.len() as u64,
        ));
    }
    if let Some(b) = bias {
        let bl = b.shape().as_1d("fold_batch_norm_into_conv bias")?;
        if bl != cout {
            return Err(ImgError::malformed_bounds(
                "conv bias length does not match output channels",
                None,
                cout as u64,
                bl as u64,
            ));
        }
        b.check_finite("conv_bias")?;
    }

    budget.validate()?;
    let (scale, shift) = fold_batch_norm(stats)?;
    let b_shape = TensorShape::new(vec![cout])?;
    let tracker = BudgetTracker::new(budget.clone());
    tracker.try_alloc(weight.shape().check_budget(TensorDType::F32, budget)?)?;
    tracker.try_alloc(b_shape.check_budget(TensorDType::F32, budget)?)?;
    let mut out_w = AiTensor::zeros_budgeted(weight.shape().clone(), budget)?;
    let mut out_b = AiTensor::zeros_budgeted(b_shape, budget)?;
    let per_oc = if cout == 0 || cin == 0 || kh == 0 || kw == 0 {
        0
    } else {
        cin.checked_mul(kh)
            .and_then(|v| v.checked_mul(kw))
            .ok_or_else(|| ImgError::overflow("fold_bn_per_oc", None, None))?
    };
    let ws = weight.as_slice();
    let wd = out_w.as_mut_slice();
    let bd = out_b.as_mut_slice();

    for oc in 0..cout {
        let sc = f64::from(scale[oc]);
        let sh = f64::from(shift[oc]);
        let base = oc * per_oc;
        for j in 0..per_oc {
            let v = (f64::from(ws[base + j]) * sc) as f32;
            if !v.is_finite() {
                return Err(ImgError::malformed(
                    format!("folded conv weight overflowed f32 at channel {oc}"),
                    None,
                ));
            }
            wd[base + j] = canon_zero_f32(v);
        }
        let b0 = bias.map_or(0.0f64, |b| f64::from(b.as_slice()[oc]));
        let bv = (b0 * sc + sh) as f32;
        if !bv.is_finite() {
            return Err(ImgError::malformed(
                format!("folded conv bias overflowed f32 at channel {oc}"),
                None,
            ));
        }
        bd[oc] = canon_zero_f32(bv);
    }
    Ok((out_w, out_b))
}

/// Stateless pure-Rust tensor operator executed inside a [`VisionGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TensorOp {
    /// 2D convolution over `NCHW` `[N, Cin, H, W]` with weight
    /// `[Cout, Cin, Kh, Kw]` and optional bias `[Cout]`.
    Conv2d {
        /// Weight tensor name in [`WeightStore`].
        weight: String,
        /// Optional bias tensor name in [`WeightStore`].
        bias: Option<String>,
        /// Stride, padding, and dilation.
        params: Conv2dParams,
    },
    /// Depthwise 2D convolution over `NCHW` `[N, C, H, W]` with weight
    /// `[C, 1, Kh, Kw]` and optional bias `[C]`.
    DepthwiseConv2d {
        /// Weight tensor name in [`WeightStore`].
        weight: String,
        /// Optional bias tensor name in [`WeightStore`].
        bias: Option<String>,
        /// Stride, padding, and dilation.
        params: Conv2dParams,
    },
    /// Affine projection `x @ W^T + b` over `[..., K]` with weight `[M, K]`
    /// and optional bias `[M]`, producing `[..., M]`.
    Linear {
        /// Weight tensor name in [`WeightStore`].
        weight: String,
        /// Optional bias tensor name in [`WeightStore`].
        bias: Option<String>,
    },
    /// Matrix multiplication of two runtime tensors: `[M, K] × [K, N] -> [M, N]`
    /// or batched `[B, M, K] × [B, K, N] -> [B, M, N]`.
    MatMul,
    /// Pre-folded per-channel BatchNorm `x * scale[c] + shift[c]` over
    /// `[N, C, H, W]` or `[N, C]`.
    FoldedBatchNorm {
        /// Per-channel scale tensor name (`[C]`).
        scale: String,
        /// Per-channel shift tensor name (`[C]`).
        shift: String,
    },
    /// Layer normalization over the final axis (`f64` mean/variance) with
    /// optional affine `weight` and `bias` of shape `[D]`.
    LayerNorm {
        /// Optional scale tensor name (`[D]`).
        weight: Option<String>,
        /// Optional bias tensor name (`[D]`).
        bias: Option<String>,
        /// Strictly positive variance epsilon.
        eps: f32,
    },
    /// Elementwise `max(0, x)` (`-0.0 -> +0.0`, preserving `NaN`).
    #[serde(rename = "relu")]
    ReLU,
    /// Elementwise `x * sigmoid(x)`.
    #[serde(rename = "silu")]
    SiLU,
    /// Elementwise tanh-approximated GELU.
    #[serde(rename = "gelu")]
    GELU,
    /// 2D max pooling over `NCHW` `[N, C, H, W]`.
    MaxPool2d {
        /// Kernel, stride, and padding (`padding < kernel`).
        params: Pool2dParams,
    },
    /// Exact `2×` nearest-neighbor spatial upsampling `[N, C, H, W] -> [N, C, 2H, 2W]`.
    UpsampleNearest2x,
    /// Global spatial average pooling over `NCHW` `[N, C, H, W]`, yielding
    /// `[N, C, 1, 1]` when `keepdims` is `true` or `[N, C]` when `false`.
    GlobalAvgPool {
        /// Retain trailing `1 × 1` spatial axes when `true`.
        keepdims: bool,
    },
    /// Numerically stable max-shifted softmax along `axis`.
    Softmax {
        /// Zero-based axis index (`< rank`).
        axis: usize,
    },
    /// Elementwise addition of two identically shaped tensors.
    Add,
    /// Concatenate one or more tensors along `axis` (all other dims equal).
    Concat {
        /// Zero-based axis index (`< rank`).
        axis: usize,
    },
    /// Gather rows from a 2D embedding table `weight` (`[V, D]`) using exact
    /// non-negative integer indices stored in `f32` (`[..., L]`, rank
    /// `1..MAX_TENSOR_RANK`), producing `[..., L, D]`.
    ///
    /// When `position_weight` (`[P, D]`) is provided, adds
    /// `position_weight[pos]` along the trailing input axis (`pos in 0..L`,
    /// requiring `L <= P`). Any negative (other than `-0.0`), fractional,
    /// non-finite, `>= 2^24`, or `>= V` index fails closed.
    EmbeddingLookup {
        /// Lookup table tensor name in [`WeightStore`] (`[V, D]`,
        /// `1 <= V <= MAX_EXACT_F32_INDEX`, `D >= 1`).
        weight: String,
        /// Optional positional embedding table name in [`WeightStore`]
        /// (`[P, D]`, `P >= 1`, matching `D`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        position_weight: Option<String>,
    },
    /// Single- or multi-head scaled dot-product attention over three inputs
    /// `[Q, K, V]`: `softmax(Q @ K^T * scale + mask) @ V`, where `scale`
    /// defaults to `1 / sqrt(d_k)` when `None`.
    ///
    /// Accepts either packed rank-3 `[B, Lq, H * Dk]`, `[B, Lk, H * Dk]`,
    /// `[B, Lk, H * Dv] -> [B, Lq, H * Dv]` (directly composable with
    /// [`TensorOp::Linear`]) or head-major rank-4 `[B, H, Lq, Dk]`,
    /// `[B, H, Lk, Dk]`, `[B, H, Lk, Dv] -> [B, H, Lq, Dv]`.
    ///
    /// Dot products are accumulated in `f32`; on CPU, `f32`-finite scaled
    /// scores retain `f64` precision for softmax, while extreme finite scores
    /// whose `dot * scale` overflows `f32` (`|dot * scale|` rounding past
    /// `f32::MAX`) are mapped to `±Inf` to match WGSL `f32` score overflow
    /// (producing `NaN` for the row on `+Inf` or all-`-Inf`, and zero weight
    /// for `-Inf` alongside a finite key).
    ScaledDotProductAttention {
        /// Number of attention heads `H` (`>= 1`).
        num_heads: usize,
        /// When `true`, query position `qi` attends only to keys `ki <= qi`
        /// (masked positions `ki > qi` are skipped without reading `K`/`V`).
        causal: bool,
        /// Optional explicit finite strictly positive score scale (`None` uses
        /// `1.0 / sqrt(d_k)`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scale: Option<f32>,
    },
}

/// One topologically ordered node in a [`VisionGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphNode {
    /// Non-empty node name (unique within the graph).
    pub name: String,
    /// Operator and parameter/weight references.
    pub op: TensorOp,
    /// Input [`TensorId`]s (must strictly precede this node's own ID).
    pub inputs: Vec<TensorId>,
}

/// Acyclic, topologically ordered vision computation graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionGraph {
    inputs: Vec<String>,
    nodes: Vec<GraphNode>,
    outputs: Vec<TensorId>,
}

/// Alias for [`VisionGraph`].
pub type TensorGraph = VisionGraph;

impl VisionGraph {
    /// Create an empty [`VisionGraph`] ready for [`Self::add_input`],
    /// [`Self::add_node`], and [`Self::set_outputs`].
    pub const fn new() -> Self {
        Self {
            inputs: Vec::new(),
            nodes: Vec::new(),
            outputs: Vec::new(),
        }
    }

    /// Declare a named graph input (must be called before adding any nodes).
    pub fn add_input(&mut self, name: impl Into<String>) -> ImgResult<TensorId> {
        if !self.nodes.is_empty() {
            return Err(ImgError::malformed(
                "all VisionGraph inputs must be declared before adding nodes",
                None,
            ));
        }
        let name = name.into();
        if name.trim().is_empty() {
            return Err(ImgError::malformed(
                "VisionGraph input name must be non-empty",
                None,
            ));
        }
        if self.inputs.iter().any(|n| n == &name) {
            return Err(ImgError::malformed(
                format!("duplicate VisionGraph input name '{name}'"),
                None,
            ));
        }
        let id = TensorId(self.inputs.len());
        self.inputs.push(name);
        Ok(id)
    }

    /// Append a compute node referencing strictly earlier [`TensorId`]s.
    pub fn add_node(
        &mut self,
        name: impl Into<String>,
        op: TensorOp,
        inputs: Vec<TensorId>,
    ) -> ImgResult<TensorId> {
        if self.nodes.len() >= MAX_GRAPH_NODES {
            return Err(ImgError::malformed_bounds(
                "VisionGraph exceeds MAX_GRAPH_NODES",
                None,
                MAX_GRAPH_NODES as u64,
                (self.nodes.len() + 1) as u64,
            ));
        }
        let name = name.into();
        if name.trim().is_empty() {
            return Err(ImgError::malformed(
                "VisionGraph node name must be non-empty",
                None,
            ));
        }
        let next_id = self.inputs.len() + self.nodes.len();
        for &tid in &inputs {
            if tid.0 >= next_id {
                return Err(ImgError::malformed(
                    format!(
                        "node '{name}' references forward or out-of-range TensorId({}) (max < {next_id})",
                        tid.0
                    ),
                    None,
                ));
            }
        }
        self.nodes.push(GraphNode { name, op, inputs });
        Ok(TensorId(next_id))
    }

    /// Set the ordered list of graph output [`TensorId`]s (non-empty).
    pub fn set_outputs(&mut self, outputs: Vec<TensorId>) -> ImgResult<()> {
        if outputs.is_empty() {
            return Err(ImgError::malformed(
                "VisionGraph must declare at least one output",
                None,
            ));
        }
        let total = self.inputs.len() + self.nodes.len();
        for &tid in &outputs {
            if tid.0 >= total {
                return Err(ImgError::malformed(
                    format!("output TensorId({}) out of range (total {total})", tid.0),
                    None,
                ));
            }
        }
        self.outputs = outputs;
        Ok(())
    }

    /// Ordered input port names.
    #[inline]
    pub fn inputs(&self) -> &[String] {
        &self.inputs
    }

    /// Ordered compute nodes.
    #[inline]
    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    /// Ordered output [`TensorId`]s.
    #[inline]
    pub fn outputs(&self) -> &[TensorId] {
        &self.outputs
    }

    /// Validate topology, uniqueness, operator arity, parameters, and all
    /// referenced weight tensors in `weights`.
    pub fn validate(&self, weights: &WeightStore) -> ImgResult<()> {
        if self.inputs.is_empty() {
            return Err(ImgError::malformed(
                "VisionGraph must declare at least one input",
                None,
            ));
        }
        if self.outputs.is_empty() {
            return Err(ImgError::malformed(
                "VisionGraph must declare at least one output",
                None,
            ));
        }
        if self.nodes.len() > MAX_GRAPH_NODES {
            return Err(ImgError::malformed_bounds(
                "VisionGraph exceeds MAX_GRAPH_NODES",
                None,
                MAX_GRAPH_NODES as u64,
                self.nodes.len() as u64,
            ));
        }

        let mut seen_inputs = BTreeSet::new();
        for name in &self.inputs {
            if name.trim().is_empty() || !seen_inputs.insert(name.as_str()) {
                return Err(ImgError::malformed(
                    format!("invalid or duplicate VisionGraph input '{name}'"),
                    None,
                ));
            }
        }

        let mut seen_nodes = BTreeSet::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.name.trim().is_empty() || !seen_nodes.insert(node.name.as_str()) {
                return Err(ImgError::malformed(
                    format!("invalid or duplicate VisionGraph node '{}'", node.name),
                    None,
                ));
            }
            let cur_id = self.inputs.len() + idx;
            for &tid in &node.inputs {
                if tid.0 >= cur_id {
                    return Err(ImgError::malformed(
                        format!(
                            "node '{}' references non-preceding TensorId({}) (expected < {cur_id})",
                            node.name, tid.0
                        ),
                        None,
                    ));
                }
            }
            validate_node_op(node, weights)?;
        }

        let total = self.inputs.len() + self.nodes.len();
        for &tid in &self.outputs {
            if tid.0 >= total {
                return Err(ImgError::malformed(
                    format!("output TensorId({}) out of range (total {total})", tid.0),
                    None,
                ));
            }
        }
        Ok(())
    }

    /// Validate `self` against `weights` and statically infer the ordered
    /// output [`TensorShape`]s for `input_shapes` without allocating
    /// activation buffers.
    pub fn infer_output_shapes(
        &self,
        weights: &WeightStore,
        input_shapes: &[TensorShape],
    ) -> ImgResult<Vec<TensorShape>> {
        let node_shapes = self.infer_all_node_shapes(weights, input_shapes)?;
        Ok(self.collect_output_shapes(input_shapes, &node_shapes))
    }

    fn infer_all_node_shapes(
        &self,
        weights: &WeightStore,
        input_shapes: &[TensorShape],
    ) -> ImgResult<Vec<TensorShape>> {
        self.validate(weights)?;
        let num_inputs = self.inputs.len();
        if input_shapes.len() != num_inputs {
            return Err(ImgError::malformed_bounds(
                "VisionGraph input shape count mismatch",
                None,
                num_inputs as u64,
                input_shapes.len() as u64,
            ));
        }
        let mut node_shapes: Vec<TensorShape> = Vec::with_capacity(self.nodes.len());
        let mut in_buf: Vec<TensorShape> = Vec::new();
        for node in &self.nodes {
            in_buf.clear();
            for &tid in &node.inputs {
                let shape = if tid.0 < num_inputs {
                    &input_shapes[tid.0]
                } else {
                    &node_shapes[tid.0 - num_inputs]
                };
                in_buf.push(shape.clone());
            }
            node_shapes.push(infer_node_output_shape(node, &in_buf, weights)?);
        }
        Ok(node_shapes)
    }

    fn collect_output_shapes(
        &self,
        input_shapes: &[TensorShape],
        node_shapes: &[TensorShape],
    ) -> Vec<TensorShape> {
        let num_inputs = self.inputs.len();
        let mut out = Vec::with_capacity(self.outputs.len());
        for &tid in &self.outputs {
            let shape = if tid.0 < num_inputs {
                &input_shapes[tid.0]
            } else {
                &node_shapes[tid.0 - num_inputs]
            };
            out.push(shape.clone());
        }
        out
    }

    /// Validate `manifest`, verify `weights`'s recorded `.safetensors` SHA-256
    /// digest against `manifest`, and confirm that statically inferred graph
    /// output shapes match `manifest.outputs` for `manifest.inputs`.
    pub fn validate_against_manifest(
        &self,
        weights: &WeightStore,
        manifest: &ModelManifest,
    ) -> ImgResult<()> {
        manifest.validate()?;
        weights.verify_manifest(manifest)?;
        let in_shapes: Vec<TensorShape> = manifest.inputs.iter().map(|s| s.shape.clone()).collect();
        let out_shapes = self.infer_output_shapes(weights, &in_shapes)?;
        manifest.validate_io_shapes(&in_shapes, &out_shapes)
    }

    /// Run [`Self::validate_against_manifest`] and return
    /// `(peak_live_f32_bytes, max_single_f32_bytes)` across lazily-uploaded
    /// graph inputs, intermediate activations, and retained outputs using
    /// topological last-use liveness (matching `WgpuVisionBackend`).
    pub(crate) fn validate_and_estimate_f32_footprint(
        &self,
        weights: &WeightStore,
        manifest: &ModelManifest,
    ) -> ImgResult<(u64, u64)> {
        manifest.validate()?;
        weights.verify_manifest(manifest)?;
        let in_shapes: Vec<TensorShape> = manifest.inputs.iter().map(|s| s.shape.clone()).collect();
        let node_shapes = self.infer_all_node_shapes(weights, &in_shapes)?;
        let out_shapes = self.collect_output_shapes(&in_shapes, &node_shapes);
        manifest.validate_io_shapes(&in_shapes, &out_shapes)?;

        let num_inputs = self.inputs.len();
        let num_nodes = self.nodes.len();
        let mut input_last_use = vec![None::<usize>; num_inputs];
        let mut node_last_use = vec![0usize; num_nodes];
        for (ni, node) in self.nodes.iter().enumerate() {
            for &tid in &node.inputs {
                if tid.0 < num_inputs {
                    input_last_use[tid.0] = Some(ni);
                } else {
                    node_last_use[tid.0 - num_inputs] = ni;
                }
            }
        }
        let mut is_output = vec![false; num_nodes];
        for &tid in &self.outputs {
            if tid.0 >= num_inputs {
                let si = tid.0 - num_inputs;
                is_output[si] = true;
                node_last_use[si] = usize::MAX;
            }
        }

        let mut input_bytes = Vec::with_capacity(num_inputs);
        let mut max_single = 0u64;
        for s in &in_shapes {
            let b = s.byte_len(TensorDType::F32)?;
            max_single = max_single.max(b);
            input_bytes.push(b);
        }
        let mut input_live = vec![false; num_inputs];
        let mut node_live_bytes = vec![None::<u64>; num_nodes];
        let mut live = 0u64;
        let mut peak_live = 0u64;

        for (ni, node) in self.nodes.iter().enumerate() {
            for &tid in &node.inputs {
                if tid.0 < num_inputs && !input_live[tid.0] {
                    let b = input_bytes[tid.0];
                    live = live.checked_add(b).ok_or_else(|| {
                        ImgError::overflow("graph_peak_activation_bytes", Some(live), Some(b))
                    })?;
                    input_live[tid.0] = true;
                }
            }
            let out_b = node_shapes[ni].byte_len(TensorDType::F32)?;
            max_single = max_single.max(out_b);
            live = live.checked_add(out_b).ok_or_else(|| {
                ImgError::overflow("graph_peak_activation_bytes", Some(live), Some(out_b))
            })?;
            peak_live = peak_live.max(live);

            for &tid in &node.inputs {
                if tid.0 < num_inputs {
                    if input_last_use[tid.0] == Some(ni) && input_live[tid.0] {
                        input_live[tid.0] = false;
                        live = live.saturating_sub(input_bytes[tid.0]);
                    }
                } else {
                    let si = tid.0 - num_inputs;
                    if !is_output[si]
                        && node_last_use[si] == ni
                        && let Some(dead_b) = node_live_bytes[si].take()
                    {
                        live = live.saturating_sub(dead_b);
                    }
                }
            }

            if is_output[ni] || node_last_use[ni] > ni {
                node_live_bytes[ni] = Some(out_b);
            } else {
                live = live.saturating_sub(out_b);
            }
        }

        Ok((peak_live, max_single))
    }
}

impl Default for VisionGraph {
    fn default() -> Self {
        Self::new()
    }
}

fn check_arity(node: &GraphNode, expected: usize) -> ImgResult<()> {
    if node.inputs.len() != expected {
        return Err(ImgError::malformed_bounds(
            format!("node '{}' expects {expected} input(s)", node.name),
            None,
            expected as u64,
            node.inputs.len() as u64,
        ));
    }
    Ok(())
}

fn validate_node_op(node: &GraphNode, weights: &WeightStore) -> ImgResult<()> {
    match &node.op {
        TensorOp::Conv2d {
            weight,
            bias,
            params,
        } => {
            check_arity(node, 1)?;
            params.validate()?;
            let w = weights.require(weight)?;
            let [cout, cin, kh, kw] = w.shape().as_nchw(weight)?;
            if cout == 0 || cin == 0 || kh == 0 || kw == 0 {
                return Err(ImgError::malformed(
                    format!("Conv2d weight '{weight}' dimensions must be non-zero"),
                    None,
                ));
            }
            if let Some(bn) = bias {
                let bl = weights.require(bn)?.shape().as_1d(bn)?;
                if bl != cout {
                    return Err(ImgError::malformed_bounds(
                        format!("Conv2d bias '{bn}' length mismatch"),
                        None,
                        cout as u64,
                        bl as u64,
                    ));
                }
            }
        }
        TensorOp::DepthwiseConv2d {
            weight,
            bias,
            params,
        } => {
            check_arity(node, 1)?;
            params.validate()?;
            let w = weights.require(weight)?;
            let [c, group_in, kh, kw] = w.shape().as_nchw(weight)?;
            if c == 0 || group_in != 1 || kh == 0 || kw == 0 {
                return Err(ImgError::malformed(
                    format!(
                        "DepthwiseConv2d weight '{weight}' must have shape [C, 1, Kh, Kw] with positive dims, got {:?}",
                        w.dims()
                    ),
                    None,
                ));
            }
            if let Some(bn) = bias {
                let bl = weights.require(bn)?.shape().as_1d(bn)?;
                if bl != c {
                    return Err(ImgError::malformed_bounds(
                        format!("DepthwiseConv2d bias '{bn}' length mismatch"),
                        None,
                        c as u64,
                        bl as u64,
                    ));
                }
            }
        }
        TensorOp::Linear { weight, bias } => {
            check_arity(node, 1)?;
            let [m, k] = weights.require(weight)?.shape().as_2d(weight)?;
            if m == 0 || k == 0 {
                return Err(ImgError::malformed(
                    format!("Linear weight '{weight}' dimensions must be non-zero"),
                    None,
                ));
            }
            if let Some(bn) = bias {
                let bl = weights.require(bn)?.shape().as_1d(bn)?;
                if bl != m {
                    return Err(ImgError::malformed_bounds(
                        format!("Linear bias '{bn}' length mismatch"),
                        None,
                        m as u64,
                        bl as u64,
                    ));
                }
            }
        }
        TensorOp::MatMul | TensorOp::Add => check_arity(node, 2)?,
        TensorOp::FoldedBatchNorm { scale, shift } => {
            check_arity(node, 1)?;
            let sl = weights.require(scale)?.shape().as_1d(scale)?;
            let bl = weights.require(shift)?.shape().as_1d(shift)?;
            if sl == 0 || sl != bl {
                return Err(ImgError::malformed(
                    format!(
                        "FoldedBatchNorm scale '{scale}' ({sl}) and shift '{shift}' ({bl}) must be equal and non-zero"
                    ),
                    None,
                ));
            }
        }
        TensorOp::LayerNorm { weight, bias, eps } => {
            check_arity(node, 1)?;
            if !eps.is_finite() || *eps <= 0.0 {
                return Err(ImgError::malformed(
                    format!("LayerNorm eps must be finite and > 0, got {eps}"),
                    None,
                ));
            }
            let wl = match weight {
                Some(wn) => Some(weights.require(wn)?.shape().as_1d(wn)?),
                None => None,
            };
            let bl = match bias {
                Some(bn) => Some(weights.require(bn)?.shape().as_1d(bn)?),
                None => None,
            };
            if let (Some(a), Some(b)) = (wl, bl)
                && a != b
            {
                return Err(ImgError::malformed_bounds(
                    format!(
                        "LayerNorm weight/bias length mismatch in node '{}'",
                        node.name
                    ),
                    None,
                    a as u64,
                    b as u64,
                ));
            }
        }
        TensorOp::MaxPool2d { params } => {
            check_arity(node, 1)?;
            params.validate()?;
        }
        TensorOp::ReLU
        | TensorOp::SiLU
        | TensorOp::GELU
        | TensorOp::UpsampleNearest2x
        | TensorOp::GlobalAvgPool { .. }
        | TensorOp::Softmax { .. } => check_arity(node, 1)?,
        TensorOp::Concat { .. } => {
            if node.inputs.is_empty() {
                return Err(ImgError::malformed(
                    format!("Concat node '{}' requires at least one input", node.name),
                    None,
                ));
            }
        }
        TensorOp::EmbeddingLookup {
            weight,
            position_weight,
        } => {
            check_arity(node, 1)?;
            let [rows, dim] = weights.require(weight)?.shape().as_2d(weight)?;
            if rows == 0 || dim == 0 || rows > MAX_EXACT_F32_INDEX as usize {
                return Err(ImgError::malformed(
                    format!(
                        "EmbeddingLookup weight '{weight}' must have shape [V, D] with 1 <= V <= {MAX_EXACT_F32_INDEX} and D >= 1, got [{rows}, {dim}]"
                    ),
                    None,
                ));
            }
            if let Some(pn) = position_weight {
                let [pos_rows, pos_dim] = weights.require(pn)?.shape().as_2d(pn)?;
                if pos_rows == 0 {
                    return Err(ImgError::malformed(
                        format!(
                            "EmbeddingLookup position_weight '{pn}' row count must be non-zero"
                        ),
                        None,
                    ));
                }
                if pos_dim != dim {
                    return Err(ImgError::malformed_bounds(
                        format!("EmbeddingLookup position_weight '{pn}' dimension mismatch"),
                        None,
                        dim as u64,
                        pos_dim as u64,
                    ));
                }
            }
        }
        TensorOp::ScaledDotProductAttention {
            num_heads, scale, ..
        } => {
            check_arity(node, 3)?;
            if *num_heads == 0 {
                return Err(ImgError::malformed(
                    format!(
                        "ScaledDotProductAttention num_heads must be >= 1 in node '{}'",
                        node.name
                    ),
                    None,
                ));
            }
            if let Some(s) = *scale
                && (!s.is_finite() || s <= 0.0)
            {
                return Err(ImgError::malformed(
                    format!(
                        "ScaledDotProductAttention scale must be finite and > 0 in node '{}', got {s}",
                        node.name
                    ),
                    None,
                ));
            }
        }
    }
    Ok(())
}

/// Immutable-at-inference map of finite `f32` model weight tensors loaded from
/// a [`SafeTensorsFile`] or constructed in memory.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeightStore {
    tensors: BTreeMap<String, AiTensor>,
    total_bytes: u64,
    source_sha256: Option<String>,
}

impl WeightStore {
    /// Create an empty [`WeightStore`] with no recorded `.safetensors` digest.
    pub const fn new() -> Self {
        Self {
            tensors: BTreeMap::new(),
            total_bytes: 0,
            source_sha256: None,
        }
    }

    /// Load and decode all tensors from a validated [`SafeTensorsFile`] into
    /// finite `f32` weights, enforcing cumulative `max_live_bytes` and
    /// `max_total_bytes` via [`BudgetTracker`], and recording the container's
    /// SHA-256 digest for [`Self::verify_manifest`].
    pub fn from_safetensors(sf: &SafeTensorsFile<'_>, budget: &ResourceBudget) -> ImgResult<Self> {
        let mut store = Self::from_safetensors_inner(sf, budget)?;
        store.source_sha256 = Some(sf.sha256_hex());
        Ok(store)
    }

    fn from_safetensors_inner(
        sf: &SafeTensorsFile<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        let tracker = BudgetTracker::new(budget.clone());
        let mut store = Self::new();
        for view in sf.iter() {
            let f32_bytes = view.shape().check_budget(TensorDType::F32, budget)?;
            tracker.try_alloc(f32_bytes)?;
            let tensor = view.to_f32_tensor(budget)?;
            tensor.check_finite(view.name())?;
            store.total_bytes = store.total_bytes.saturating_add(f32_bytes);
            store.tensors.insert(view.name().to_string(), tensor);
        }
        Ok(store)
    }

    /// Verify raw `.safetensors` bytes against `manifest`, parse, and decode
    /// into a finite [`WeightStore`] carrying the verified SHA-256 digest.
    pub fn from_safetensors_bytes_verified(
        bytes: &[u8],
        manifest: &ModelManifest,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let sf = SafeTensorsFile::from_bytes_verified(bytes, manifest, budget)?;
        let mut store = Self::from_safetensors_inner(&sf, budget)?;
        store.source_sha256 = Some(manifest.weights_sha256.clone());
        Ok(store)
    }

    /// Insert a finite weight tensor under `name` (replacing any prior entry).
    ///
    /// Clears any previously recorded [`Self::source_sha256`] digest because
    /// the store no longer matches the original `.safetensors` byte buffer.
    pub fn insert(&mut self, name: impl Into<String>, tensor: AiTensor) -> ImgResult<()> {
        let name = name.into();
        if name.is_empty() {
            return Err(ImgError::malformed("weight name must be non-empty", None));
        }
        tensor.check_finite(&name)?;
        let add = tensor.byte_len();
        if let Some(prev) = self.tensors.insert(name, tensor) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.byte_len());
        }
        self.total_bytes = self.total_bytes.saturating_add(add);
        self.source_sha256 = None;
        Ok(())
    }

    /// Borrow a weight tensor by name.
    pub fn get(&self, name: &str) -> Option<&AiTensor> {
        self.tensors.get(name)
    }

    /// Borrow a weight tensor by name, failing closed if missing.
    pub fn require(&self, name: &str) -> ImgResult<&AiTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| ImgError::malformed(format!("missing weight tensor '{name}'"), None))
    }

    /// Number of stored weight tensors.
    #[inline]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Total resident `f32` bytes across all stored weights.
    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Largest single resident `f32` weight tensor size in bytes (`0` if empty).
    pub fn max_tensor_bytes(&self) -> u64 {
        self.tensors
            .values()
            .map(AiTensor::byte_len)
            .max()
            .unwrap_or(0)
    }

    /// Lowercase 64-hex SHA-256 digest of the source `.safetensors` container,
    /// if loaded via [`Self::from_safetensors`] or
    /// [`Self::from_safetensors_bytes_verified`] and not subsequently mutated
    /// via [`Self::insert`].
    #[inline]
    pub fn source_sha256(&self) -> Option<&str> {
        self.source_sha256.as_deref()
    }

    /// Validate `manifest` and verify that this store carries a matching
    /// `.safetensors` SHA-256 digest (failing closed when the store was built
    /// or mutated in memory without a recorded digest, or when digests differ).
    pub fn verify_manifest(&self, manifest: &ModelManifest) -> ImgResult<()> {
        manifest.validate()?;
        let observed = self.source_sha256.as_deref().ok_or_else(|| {
            ImgError::malformed(
                format!(
                    "WeightStore has no recorded SafeTensors SHA-256 digest to verify against manifest '{}' (load via from_safetensors_bytes_verified or pass manifest = None)",
                    manifest.name
                ),
                None,
            )
        })?;
        manifest.verify_digest_hex(observed)
    }

    /// Iterate over stored `(name, tensor)` pairs in deterministic sorted order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &AiTensor)> {
        self.tensors.iter().map(|(k, v)| (k.as_str(), v))
    }
}

/// Execution telemetry returned by [`VisionModelBackend::execute`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GraphRunStats {
    /// Peak live activation + scratch bytes tracked during execution.
    pub peak_live_bytes: u64,
    /// Cumulative activation + scratch bytes allocated during execution.
    pub total_bytes: u64,
    /// Maximum number of worker threads participating in any single op (`1..=12`).
    pub max_workers_used: usize,
    /// Number of graph nodes executed.
    pub nodes_executed: usize,
}

/// Stateless backend abstraction capable of executing a [`VisionGraph`] over a
/// [`WeightStore`] and caller-provided inputs.
pub trait VisionModelBackend: Send + Sync {
    /// Short backend identifier (e.g. `"cpu"`).
    fn backend_name(&self) -> &'static str;

    /// Execute `graph` with `weights` and ordered `inputs` under `budget`,
    /// returning ordered output tensors and [`GraphRunStats`].
    fn execute(
        &self,
        graph: &VisionGraph,
        weights: &WeightStore,
        inputs: &[AiTensor],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<AiTensor>, GraphRunStats)>;
}

impl<B: VisionModelBackend + ?Sized> VisionModelBackend for std::sync::Arc<B> {
    fn backend_name(&self) -> &'static str {
        (**self).backend_name()
    }

    fn execute(
        &self,
        graph: &VisionGraph,
        weights: &WeightStore,
        inputs: &[AiTensor],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<AiTensor>, GraphRunStats)> {
        (**self).execute(graph, weights, inputs, budget)
    }
}

/// Pure-Rust, stateless, FMA-free CPU executor for [`VisionGraph`] with capped
/// `<= 12`-thread scoped parallelism and optional `libimg-simd` dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuVisionBackend {
    simd_enabled: bool,
    max_workers: Option<usize>,
}

impl Default for CpuVisionBackend {
    fn default() -> Self {
        Self::new_safe()
    }
}

impl CpuVisionBackend {
    /// Construct a default portable safe CPU backend (`simd = false`, default
    /// capped workers `<= 12`).
    #[inline]
    pub const fn new() -> Self {
        Self::new_safe()
    }

    /// Construct a CPU backend pinned to the portable safe scalar path.
    #[inline]
    pub const fn new_safe() -> Self {
        Self {
            simd_enabled: false,
            max_workers: None,
        }
    }

    /// Construct a CPU backend enabling `libimg-simd` kernels when compiled
    /// with `feature = "simd"`.
    #[inline]
    pub const fn new_simd() -> Self {
        Self {
            simd_enabled: simd_compiled(),
            max_workers: None,
        }
    }

    /// Mirror `simd_enabled` from a `libimg_hal::CpuBackend` (clamped to
    /// `false` when `libimg-ai` is compiled without `feature = "simd"`, even
    /// if Cargo feature unification enabled `libimg-hal/simd`).
    #[inline]
    pub const fn from_cpu_backend(cpu: &CpuBackend) -> Self {
        Self {
            simd_enabled: cpu.simd_enabled() && simd_compiled(),
            max_workers: None,
        }
    }

    /// Enable or disable `libimg-simd` dispatch (clamped to `false` when
    /// compiled without `feature = "simd"`).
    #[must_use]
    #[inline]
    pub const fn with_simd_enabled(mut self, enabled: bool) -> Self {
        self.simd_enabled = enabled && simd_compiled();
        self
    }

    /// Configure the worker cap (`Some(0)` fails closed at call time; values
    /// above `MAX_AI_WORKERS` are clamped to `12`; `None` uses
    /// `default_ai_workers()`).
    pub fn with_max_workers(mut self, max_workers: Option<usize>) -> ImgResult<Self> {
        let _ = resolve_workers(max_workers)?;
        self.max_workers = max_workers.map(|n| n.min(crate::MAX_AI_WORKERS));
        Ok(self)
    }

    /// Returns `true` when `libimg-simd` dispatch is active on this backend.
    #[inline]
    pub const fn simd_enabled(&self) -> bool {
        self.simd_enabled
    }

    /// Returns `true` when compiled with `feature = "simd"`.
    #[inline]
    pub const fn simd_compiled() -> bool {
        simd_compiled()
    }

    /// Configured worker cap (`None` = `default_ai_workers()`).
    #[inline]
    pub const fn max_workers(&self) -> Option<usize> {
        self.max_workers
    }
}

#[derive(Clone, Copy)]
struct ExecCtx<'a> {
    tracker: &'a BudgetTracker,
    simd: bool,
    max_workers: Option<usize>,
}

impl ExecCtx<'_> {
    fn alloc_tensor(&self, shape: TensorShape) -> ImgResult<AiTensor> {
        let bytes = shape.check_budget(TensorDType::F32, self.tracker.budget())?;
        self.tracker.try_alloc(bytes)?;
        let n = shape.numel();
        AiTensor::from_vec(shape, vec![0.0f32; n])
    }
}

impl VisionModelBackend for CpuVisionBackend {
    fn backend_name(&self) -> &'static str {
        "cpu"
    }

    fn execute(
        &self,
        graph: &VisionGraph,
        weights: &WeightStore,
        inputs: &[AiTensor],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<AiTensor>, GraphRunStats)> {
        budget.validate()?;
        let _ = resolve_workers(self.max_workers)?;
        graph.validate(weights)?;

        let num_inputs = graph.inputs.len();
        if inputs.len() != num_inputs {
            return Err(ImgError::malformed_bounds(
                "VisionGraph input count mismatch",
                None,
                num_inputs as u64,
                inputs.len() as u64,
            ));
        }

        let tracker = BudgetTracker::new(budget.clone());
        let ctx = ExecCtx {
            tracker: &tracker,
            simd: self.simd_enabled && simd_compiled(),
            max_workers: self.max_workers,
        };

        let num_nodes = graph.nodes.len();
        // Compute last-use node index for each intermediate node so dead
        // activations are freed immediately.
        let mut last_use = vec![0usize; num_nodes];
        for (ni, node) in graph.nodes.iter().enumerate() {
            for &tid in &node.inputs {
                if tid.0 >= num_inputs {
                    last_use[tid.0 - num_inputs] = ni;
                }
            }
        }
        let mut is_output = vec![false; num_nodes];
        for &tid in &graph.outputs {
            if tid.0 >= num_inputs {
                is_output[tid.0 - num_inputs] = true;
                last_use[tid.0 - num_inputs] = usize::MAX;
            }
        }

        let mut slots: Vec<Option<AiTensor>> = (0..num_nodes).map(|_| None).collect();
        let mut max_workers_used = 1usize;

        for (ni, node) in graph.nodes.iter().enumerate() {
            let (out, used) = {
                let mut node_ins = Vec::with_capacity(node.inputs.len());
                for &tid in &node.inputs {
                    let t = if tid.0 < num_inputs {
                        &inputs[tid.0]
                    } else {
                        slots[tid.0 - num_inputs].as_ref().ok_or_else(|| {
                            ImgError::malformed(
                                format!(
                                    "internal error: activation TensorId({}) already released",
                                    tid.0
                                ),
                                None,
                            )
                        })?
                    };
                    node_ins.push(t);
                }
                eval_node(node, &node_ins, weights, ctx)?
            };
            max_workers_used = max_workers_used.max(used);

            // Release any intermediate input whose last consumer was `ni`.
            for &tid in &node.inputs {
                if tid.0 >= num_inputs {
                    let si = tid.0 - num_inputs;
                    if !is_output[si]
                        && last_use[si] == ni
                        && let Some(dead) = slots[si].take()
                    {
                        tracker.free(dead.byte_len());
                    }
                }
            }

            if is_output[ni] || last_use[ni] > ni {
                slots[ni] = Some(out);
            } else {
                tracker.free(out.byte_len());
            }
        }

        // Count how many times each output node is requested so single-use
        // outputs move without cloning.
        let mut out_refs = vec![0usize; num_nodes];
        for &tid in &graph.outputs {
            if tid.0 >= num_inputs {
                out_refs[tid.0 - num_inputs] += 1;
            }
        }
        let mut outputs = Vec::with_capacity(graph.outputs.len());
        for &tid in &graph.outputs {
            if tid.0 < num_inputs {
                let src = &inputs[tid.0];
                let bytes = src.shape().check_budget(TensorDType::F32, budget)?;
                tracker.try_alloc(bytes)?;
                outputs.push(src.clone());
            } else {
                let si = tid.0 - num_inputs;
                out_refs[si] -= 1;
                if out_refs[si] == 0 {
                    let t = slots[si].take().ok_or_else(|| {
                        ImgError::malformed(
                            format!("missing output activation TensorId({})", tid.0),
                            None,
                        )
                    })?;
                    outputs.push(t);
                } else {
                    let src = slots[si].as_ref().ok_or_else(|| {
                        ImgError::malformed(
                            format!("missing output activation TensorId({})", tid.0),
                            None,
                        )
                    })?;
                    tracker.try_alloc(src.byte_len())?;
                    outputs.push(src.clone());
                }
            }
        }

        Ok((
            outputs,
            GraphRunStats {
                peak_live_bytes: tracker.peak_live_bytes(),
                total_bytes: tracker.total_bytes(),
                max_workers_used,
                nodes_executed: num_nodes,
            },
        ))
    }
}

fn eval_node(
    node: &GraphNode,
    ins: &[&AiTensor],
    weights: &WeightStore,
    ctx: ExecCtx<'_>,
) -> ImgResult<(AiTensor, usize)> {
    match &node.op {
        TensorOp::Conv2d {
            weight,
            bias,
            params,
        } => {
            let w = weights.require(weight)?;
            let b = match bias {
                Some(bn) => Some(weights.require(bn)?.as_slice()),
                None => None,
            };
            op_conv2d(ins[0], w, b, *params, ctx)
        }
        TensorOp::DepthwiseConv2d {
            weight,
            bias,
            params,
        } => {
            let w = weights.require(weight)?;
            let b = match bias {
                Some(bn) => Some(weights.require(bn)?.as_slice()),
                None => None,
            };
            op_depthwise_conv2d(ins[0], w, b, *params, ctx)
        }
        TensorOp::Linear { weight, bias } => {
            let w = weights.require(weight)?;
            let b = match bias {
                Some(bn) => Some(weights.require(bn)?.as_slice()),
                None => None,
            };
            op_linear(ins[0], w, b, ctx)
        }
        TensorOp::MatMul => op_matmul(ins[0], ins[1], ctx),
        TensorOp::FoldedBatchNorm { scale, shift } => op_folded_bn(
            ins[0],
            weights.require(scale)?.as_slice(),
            weights.require(shift)?.as_slice(),
            ctx,
        ),
        TensorOp::LayerNorm { weight, bias, eps } => {
            let w = match weight {
                Some(wn) => Some(weights.require(wn)?.as_slice()),
                None => None,
            };
            let b = match bias {
                Some(bn) => Some(weights.require(bn)?.as_slice()),
                None => None,
            };
            op_layer_norm(ins[0], w, b, *eps, ctx)
        }
        TensorOp::ReLU => op_unary(ins[0], ctx, |x| {
            if x > 0.0 {
                x
            } else if x.is_nan() {
                f32::NAN
            } else {
                0.0
            }
        }),
        TensorOp::SiLU => op_unary(ins[0], ctx, eval_silu),
        TensorOp::GELU => op_unary(ins[0], ctx, eval_gelu),
        TensorOp::MaxPool2d { params } => op_max_pool2d(ins[0], *params, ctx),
        TensorOp::UpsampleNearest2x => op_upsample_nearest_2x(ins[0], ctx),
        TensorOp::GlobalAvgPool { keepdims } => op_global_avg_pool(ins[0], *keepdims, ctx),
        TensorOp::Softmax { axis } => op_softmax(ins[0], *axis, ctx),
        TensorOp::Add => op_add(ins[0], ins[1], ctx),
        TensorOp::Concat { axis } => op_concat(ins, *axis, ctx),
        TensorOp::EmbeddingLookup {
            weight,
            position_weight,
        } => {
            let w = weights.require(weight)?;
            let pw = match position_weight {
                Some(pn) => Some(weights.require(pn)?),
                None => None,
            };
            op_embedding_lookup(ins[0], w, pw, ctx)
        }
        TensorOp::ScaledDotProductAttention {
            num_heads,
            causal,
            scale,
        } => op_sdpa(ins[0], ins[1], ins[2], *num_heads, *causal, *scale, ctx),
    }
}

#[inline]
fn eval_silu(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let d = f64::from(x);
    let sig = if d >= 0.0 {
        1.0 / (1.0 + (-d).exp())
    } else {
        let e = d.exp();
        e / (1.0 + e)
    };
    canon_zero_f32((d * sig) as f32)
}

#[inline]
fn eval_gelu(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 10.0 {
        return x;
    }
    if x <= -10.0 {
        return 0.0;
    }
    let d = f64::from(x);
    let inner = SQRT_2_OVER_PI * (d + GELU_CUBIC * d * d * d);
    canon_zero_f32((0.5 * d * (1.0 + inner.tanh())) as f32)
}

/// Accumulate one valid `(in_row, kw_offset, weight)` tap into `out_row` with
/// strictly FMA-free separate multiply and add, identical order for `sw == 1`
/// fast path and general strided path.
#[inline]
fn accum_conv_row_tap(
    in_row: &[f32],
    out_row: &mut [f32],
    kw_off: usize,
    pad_w: usize,
    stride_w: usize,
    weight: f32,
) {
    let in_w = in_row.len();
    let out_w = out_row.len();
    if stride_w == 1 {
        let ow_start = pad_w.saturating_sub(kw_off);
        let max_ow_plus_kw = in_w.saturating_add(pad_w);
        let ow_end = max_ow_plus_kw.saturating_sub(kw_off).min(out_w);
        if ow_start < ow_end {
            let iw_start = ow_start + kw_off - pad_w;
            let len = ow_end - ow_start;
            let src = &in_row[iw_start..iw_start + len];
            let dst = &mut out_row[ow_start..ow_end];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s * weight;
            }
        }
    } else {
        for (ow, d) in out_row.iter_mut().enumerate() {
            let pos = ow * stride_w + kw_off;
            if pos >= pad_w {
                let iw = pos - pad_w;
                if iw < in_w {
                    *d += in_row[iw] * weight;
                }
            }
        }
    }
}

fn op_conv2d(
    input: &AiTensor,
    weight: &AiTensor,
    bias: Option<&[f32]>,
    params: Conv2dParams,
    ctx: ExecCtx<'_>,
) -> ImgResult<(AiTensor, usize)> {
    let [n, cin, in_h, in_w] = input.shape().as_nchw("Conv2d input")?;
    let [cout, w_cin, kh, kw] = weight.shape().as_nchw("Conv2d weight")?;
    if n == 0 {
        return Err(ImgError::malformed("Conv2d batch size must be > 0", None));
    }
    if cin != w_cin {
        return Err(ImgError::malformed_bounds(
            "Conv2d input channel mismatch",
            None,
            w_cin as u64,
            cin as u64,
        ));
    }
    let [out_h, out_w] = params.output_hw(in_h, in_w, kh, kw)?;
    let mut out = ctx.alloc_tensor(TensorShape::new(vec![n, cout, out_h, out_w])?)?;

    let [sh, sw] = params.stride;
    let [ph, pw] = params.padding;
    let [dh, dw] = params.dilation;
    let xs = input.as_slice();
    let ws = weight.as_slice();
    let work = (out.numel() as u64)
        .saturating_mul(cin as u64)
        .saturating_mul((kh * kw) as u64);
    let in_plane = in_h * in_w;
    let k_plane = kh * kw;

    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        out_w,
        work,
        ctx.max_workers,
        |start_row, slice| {
            for (ri, out_row) in slice.chunks_exact_mut(out_w).enumerate() {
                let row_idx = start_row + ri;
                let oh = row_idx % out_h;
                let tmp = row_idx / out_h;
                let oc = tmp % cout;
                let bi = tmp / cout;

                let b_val = bias.map_or(0.0, |b| b[oc]);
                out_row.fill(b_val);

                let x_batch = bi * cin * in_plane;
                let w_oc = oc * cin * k_plane;
                let oh_base = oh * sh;

                for ic in 0..cin {
                    let x_ch = x_batch + ic * in_plane;
                    let w_ch = w_oc + ic * k_plane;
                    for ky in 0..kh {
                        let y_pos = oh_base + ky * dh;
                        if y_pos < ph {
                            continue;
                        }
                        let ih = y_pos - ph;
                        if ih >= in_h {
                            continue;
                        }
                        let in_row = &xs[x_ch + ih * in_w..x_ch + (ih + 1) * in_w];
                        let w_row = w_ch + ky * kw;
                        for kx in 0..kw {
                            accum_conv_row_tap(in_row, out_row, kx * dw, pw, sw, ws[w_row + kx]);
                        }
                    }
                }
            }
        },
    )?;
    Ok((out, used))
}

fn op_depthwise_conv2d(
    input: &AiTensor,
    weight: &AiTensor,
    bias: Option<&[f32]>,
    params: Conv2dParams,
    ctx: ExecCtx<'_>,
) -> ImgResult<(AiTensor, usize)> {
    let [n, c, in_h, in_w] = input.shape().as_nchw("DepthwiseConv2d input")?;
    let [wc, _, kh, kw] = weight.shape().as_nchw("DepthwiseConv2d weight")?;
    if n == 0 {
        return Err(ImgError::malformed(
            "DepthwiseConv2d batch size must be > 0",
            None,
        ));
    }
    if c != wc {
        return Err(ImgError::malformed_bounds(
            "DepthwiseConv2d channel mismatch",
            None,
            wc as u64,
            c as u64,
        ));
    }
    let [out_h, out_w] = params.output_hw(in_h, in_w, kh, kw)?;
    let mut out = ctx.alloc_tensor(TensorShape::new(vec![n, c, out_h, out_w])?)?;

    let [sh, sw] = params.stride;
    let [ph, pw] = params.padding;
    let [dh, dw] = params.dilation;
    let xs = input.as_slice();
    let ws = weight.as_slice();
    let work = (out.numel() as u64)
        .saturating_mul(kh as u64)
        .saturating_mul(kw as u64);
    let in_plane = in_h * in_w;
    let k_plane = kh * kw;

    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        out_w,
        work,
        ctx.max_workers,
        |start_row, slice| {
            for (ri, out_row) in slice.chunks_exact_mut(out_w).enumerate() {
                let row_idx = start_row + ri;
                let oh = row_idx % out_h;
                let tmp = row_idx / out_h;
                let ch = tmp % c;
                let bi = tmp / c;

                out_row.fill(bias.map_or(0.0, |b| b[ch]));
                let x_ch = (bi * c + ch) * in_plane;
                let w_ch = ch * k_plane;
                let oh_base = oh * sh;

                for ky in 0..kh {
                    let y_pos = oh_base + ky * dh;
                    if y_pos < ph {
                        continue;
                    }
                    let ih = y_pos - ph;
                    if ih >= in_h {
                        continue;
                    }
                    let in_row = &xs[x_ch + ih * in_w..x_ch + (ih + 1) * in_w];
                    let w_row = w_ch + ky * kw;
                    for kx in 0..kw {
                        accum_conv_row_tap(in_row, out_row, kx * dw, pw, sw, ws[w_row + kx]);
                    }
                }
            }
        },
    )?;
    Ok((out, used))
}

fn op_linear(
    input: &AiTensor,
    weight: &AiTensor,
    bias: Option<&[f32]>,
    ctx: ExecCtx<'_>,
) -> ImgResult<(AiTensor, usize)> {
    let dims = input.dims();
    let Some((&in_k, prefix)) = dims.split_last() else {
        return Err(ImgError::malformed(
            "Linear input must have rank >= 1",
            None,
        ));
    };
    let [m, k] = weight.shape().as_2d("Linear weight")?;
    if in_k != k {
        return Err(ImgError::malformed_bounds(
            "Linear input last dimension does not match weight columns",
            None,
            k as u64,
            in_k as u64,
        ));
    }
    let mut out_dims = prefix.to_vec();
    out_dims.push(m);
    let mut out = ctx.alloc_tensor(TensorShape::new(out_dims)?)?;
    if out.numel() == 0 {
        return Ok((out, 1));
    }

    let rows = out.numel() / m;
    let xs = input.as_slice();
    let ws = weight.as_slice();
    let work = (rows as u64)
        .saturating_mul(m as u64)
        .saturating_mul(k as u64);

    let used = if rows == 1 {
        // Single-row projection: parallelize across output features `m`.
        for_each_row_group_parallel(
            out.as_mut_slice(),
            1,
            work,
            ctx.max_workers,
            |start_m, dst| {
                let end_m = start_m + dst.len();
                cosine_dot_f32_batch(xs, &ws[start_m * k..end_m * k], dst, ctx.simd);
                if let Some(b) = bias {
                    for (d, &bv) in dst.iter_mut().zip(&b[start_m..end_m]) {
                        *d += bv;
                    }
                }
            },
        )?
    } else {
        for_each_row_group_parallel(
            out.as_mut_slice(),
            m,
            work,
            ctx.max_workers,
            |start_row, slice| {
                for (ri, out_row) in slice.chunks_exact_mut(m).enumerate() {
                    let r = start_row + ri;
                    let x_row = &xs[r * k..(r + 1) * k];
                    cosine_dot_f32_batch(x_row, ws, out_row, ctx.simd);
                    if let Some(b) = bias {
                        for (d, &bv) in out_row.iter_mut().zip(b.iter()) {
                            *d += bv;
                        }
                    }
                }
            },
        )?
    };
    Ok((out, used))
}

fn op_matmul(a: &AiTensor, b: &AiTensor, ctx: ExecCtx<'_>) -> ImgResult<(AiTensor, usize)> {
    let (batch, m, k, n, out_shape) = match (a.dims(), b.dims()) {
        (&[m, k1], &[k2, n]) if k1 == k2 => (1, m, k1, n, TensorShape::new(vec![m, n])?),
        (&[b1, m, k1], &[b2, k2, n]) if b1 == b2 && k1 == k2 => {
            (b1, m, k1, n, TensorShape::new(vec![b1, m, n])?)
        }
        (ad, bd) => {
            return Err(ImgError::malformed(
                format!("incompatible MatMul shapes {ad:?} and {bd:?}"),
                None,
            ));
        }
    };
    let mut out = ctx.alloc_tensor(out_shape)?;
    if batch == 0 || m == 0 || n == 0 || k == 0 {
        return Ok((out, 1));
    }

    // Transpose one [K, N] slice at a time into [N, K] under budget so each row
    // reuses FMA-free 0-ULP `cosine_dot_f32_batch`.
    let bt_shape = TensorShape::new(vec![n, k])?;
    let bt_bytes = bt_shape.check_budget(TensorDType::F32, ctx.tracker.budget())?;
    ctx.tracker.try_alloc(bt_bytes)?;
    let mut bt = vec![0.0f32; n * k];

    let a_s = a.as_slice();
    let b_s = b.as_slice();
    let out_s = out.as_mut_slice();
    let work = (m as u64).saturating_mul(n as u64).saturating_mul(k as u64);
    let mut max_used = 1usize;

    for bi in 0..batch {
        let b_mat = &b_s[bi * k * n..(bi + 1) * k * n];
        for r in 0..k {
            let src_row = &b_mat[r * n..(r + 1) * n];
            for (c, &val) in src_row.iter().enumerate() {
                bt[c * k + r] = val;
            }
        }
        let a_mat = &a_s[bi * m * k..(bi + 1) * m * k];
        let o_mat = &mut out_s[bi * m * n..(bi + 1) * m * n];
        let bt_ref = bt.as_slice();
        let used =
            for_each_row_group_parallel(o_mat, n, work, ctx.max_workers, |start_row, slice| {
                for (ri, out_row) in slice.chunks_exact_mut(n).enumerate() {
                    let r = start_row + ri;
                    cosine_dot_f32_batch(&a_mat[r * k..(r + 1) * k], bt_ref, out_row, ctx.simd);
                }
            })?;
        max_used = max_used.max(used);
    }

    drop(bt);
    ctx.tracker.free(bt_bytes);
    Ok((out, max_used))
}

fn op_folded_bn(
    input: &AiTensor,
    scale: &[f32],
    shift: &[f32],
    ctx: ExecCtx<'_>,
) -> ImgResult<(AiTensor, usize)> {
    let c = match input.dims() {
        &[_, c, _, _] | &[_, c] => c,
        other => {
            return Err(ImgError::malformed(
                format!("FoldedBatchNorm expects [N, C, H, W] or [N, C], got {other:?}"),
                None,
            ));
        }
    };
    if c != scale.len() {
        return Err(ImgError::malformed_bounds(
            "FoldedBatchNorm channel mismatch",
            None,
            scale.len() as u64,
            c as u64,
        ));
    }
    let mut out = ctx.alloc_tensor(input.shape().clone())?;
    if out.numel() == 0 {
        return Ok((out, 1));
    }
    let plane = match input.dims() {
        &[_, _, h, w] => h * w,
        _ => 1,
    };
    let xs = input.as_slice();
    let work = out.numel() as u64;
    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        plane,
        work,
        ctx.max_workers,
        |start_plane, slice| {
            for (pi, dst) in slice.chunks_exact_mut(plane).enumerate() {
                let p = start_plane + pi;
                let ch = p % c;
                let sc = scale[ch];
                let sh = shift[ch];
                let src = &xs[p * plane..(p + 1) * plane];
                for (d, &x) in dst.iter_mut().zip(src.iter()) {
                    *d = x * sc + sh;
                }
            }
        },
    )?;
    Ok((out, used))
}

fn op_layer_norm(
    input: &AiTensor,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
    ctx: ExecCtx<'_>,
) -> ImgResult<(AiTensor, usize)> {
    let Some(&d) = input.dims().last() else {
        return Err(ImgError::malformed(
            "LayerNorm input must have rank >= 1",
            None,
        ));
    };
    if d == 0 {
        return Err(ImgError::malformed(
            "LayerNorm normalized axis must be non-zero",
            None,
        ));
    }
    if let Some(w) = weight
        && w.len() != d
    {
        return Err(ImgError::malformed_bounds(
            "LayerNorm weight length mismatch",
            None,
            d as u64,
            w.len() as u64,
        ));
    }
    if let Some(b) = bias
        && b.len() != d
    {
        return Err(ImgError::malformed_bounds(
            "LayerNorm bias length mismatch",
            None,
            d as u64,
            b.len() as u64,
        ));
    }
    let mut out = ctx.alloc_tensor(input.shape().clone())?;
    if out.numel() == 0 {
        return Ok((out, 1));
    }
    let xs = input.as_slice();
    let inv_d = 1.0 / (d as f64);
    let eps_d = f64::from(eps);
    let work = (out.numel() as u64).saturating_mul(3);
    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        d,
        work,
        ctx.max_workers,
        |start_row, slice| {
            for (ri, dst) in slice.chunks_exact_mut(d).enumerate() {
                let r = start_row + ri;
                let src = &xs[r * d..(r + 1) * d];
                let mut sum = 0.0f64;
                for &x in src {
                    sum += f64::from(x);
                }
                let mean = sum * inv_d;
                let mut var_sum = 0.0f64;
                for &x in src {
                    let diff = f64::from(x) - mean;
                    var_sum += diff * diff;
                }
                let inv_std = 1.0 / (var_sum * inv_d + eps_d).sqrt();
                for (i, (out_v, &x)) in dst.iter_mut().zip(src.iter()).enumerate() {
                    let mut y = (f64::from(x) - mean) * inv_std;
                    if let Some(w) = weight {
                        y *= f64::from(w[i]);
                    }
                    if let Some(b) = bias {
                        y += f64::from(b[i]);
                    }
                    *out_v = canon_zero_f32(y as f32);
                }
            }
        },
    )?;
    Ok((out, used))
}

fn op_unary<F>(input: &AiTensor, ctx: ExecCtx<'_>, f: F) -> ImgResult<(AiTensor, usize)>
where
    F: Fn(f32) -> f32 + Sync,
{
    let mut out = ctx.alloc_tensor(input.shape().clone())?;
    let xs = input.as_slice();
    let work = out.numel() as u64;
    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        1,
        work,
        ctx.max_workers,
        |start, dst| {
            let end = start + dst.len();
            for (d, &x) in dst.iter_mut().zip(&xs[start..end]) {
                *d = f(x);
            }
        },
    )?;
    Ok((out, used))
}

fn op_max_pool2d(
    input: &AiTensor,
    params: Pool2dParams,
    ctx: ExecCtx<'_>,
) -> ImgResult<(AiTensor, usize)> {
    let [n, c, in_h, in_w] = input.shape().as_nchw("MaxPool2d input")?;
    let [out_h, out_w] = params.output_hw(in_h, in_w)?;
    let mut out = ctx.alloc_tensor(TensorShape::new(vec![n, c, out_h, out_w])?)?;
    if out.numel() == 0 {
        return Ok((out, 1));
    }
    let [kh, kw] = params.kernel;
    let [sh, sw] = params.stride;
    let [ph, pw] = params.padding;
    let xs = input.as_slice();
    let in_plane = in_h * in_w;
    let work = (out.numel() as u64)
        .saturating_mul(kh as u64)
        .saturating_mul(kw as u64);

    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        out_w,
        work,
        ctx.max_workers,
        |start_row, slice| {
            for (ri, out_row) in slice.chunks_exact_mut(out_w).enumerate() {
                let row_idx = start_row + ri;
                let oh = row_idx % out_h;
                let nc = row_idx / out_h;
                let plane = &xs[nc * in_plane..(nc + 1) * in_plane];

                let y0 = (oh * sh).saturating_sub(ph);
                let y1 = (oh * sh + kh).saturating_sub(ph).min(in_h);
                for (ow, dst) in out_row.iter_mut().enumerate() {
                    let x0 = (ow * sw).saturating_sub(pw);
                    let x1 = (ow * sw + kw).saturating_sub(pw).min(in_w);
                    let mut best = f32::NEG_INFINITY;
                    let mut saw_nan = false;
                    for iy in y0..y1 {
                        let row = &plane[iy * in_w + x0..iy * in_w + x1];
                        for &v in row {
                            if v.is_nan() {
                                saw_nan = true;
                            } else if v > best {
                                best = v;
                            }
                        }
                    }
                    *dst = if saw_nan { f32::NAN } else { best };
                }
            }
        },
    )?;
    Ok((out, used))
}

fn op_upsample_nearest_2x(input: &AiTensor, ctx: ExecCtx<'_>) -> ImgResult<(AiTensor, usize)> {
    let [n, c, in_h, in_w] = input.shape().as_nchw("UpsampleNearest2x input")?;
    let out_h = in_h
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("upsample2x_h", Some(in_h as u64), Some(2)))?;
    let out_w = in_w
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("upsample2x_w", Some(in_w as u64), Some(2)))?;
    let mut out = ctx.alloc_tensor(TensorShape::new(vec![n, c, out_h, out_w])?)?;
    if out.numel() == 0 {
        return Ok((out, 1));
    }
    let xs = input.as_slice();
    let work = out.numel() as u64;
    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        out_w,
        work,
        ctx.max_workers,
        |start_row, slice| {
            for (ri, out_row) in slice.chunks_exact_mut(out_w).enumerate() {
                let row_idx = start_row + ri;
                let oh = row_idx % out_h;
                let nc = row_idx / out_h;
                let ih = oh / 2;
                let src_row = &xs[(nc * in_h + ih) * in_w..(nc * in_h + ih + 1) * in_w];
                for (ix, &v) in src_row.iter().enumerate() {
                    out_row[2 * ix] = v;
                    out_row[2 * ix + 1] = v;
                }
            }
        },
    )?;
    Ok((out, used))
}

fn op_global_avg_pool(
    input: &AiTensor,
    keepdims: bool,
    ctx: ExecCtx<'_>,
) -> ImgResult<(AiTensor, usize)> {
    let [n, c, h, w] = input.shape().as_nchw("GlobalAvgPool input")?;
    if h == 0 || w == 0 {
        return Err(ImgError::malformed(
            "GlobalAvgPool spatial dimensions must be strictly positive",
            None,
        ));
    }
    let out_shape = if keepdims {
        TensorShape::new(vec![n, c, 1, 1])?
    } else {
        TensorShape::new(vec![n, c])?
    };
    let mut out = ctx.alloc_tensor(out_shape)?;
    if out.numel() == 0 {
        return Ok((out, 1));
    }
    let plane = h * w;
    let inv = 1.0 / (plane as f64);
    let xs = input.as_slice();
    let work = input.numel() as u64;
    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        1,
        work,
        ctx.max_workers,
        |start_nc, dst| {
            for (off, slot) in dst.iter_mut().enumerate() {
                let nc = start_nc + off;
                let src = &xs[nc * plane..(nc + 1) * plane];
                let mut sum = 0.0f64;
                for &v in src {
                    sum += f64::from(v);
                }
                *slot = canon_zero_f32((sum * inv) as f32);
            }
        },
    )?;
    Ok((out, used))
}

fn op_softmax(input: &AiTensor, axis: usize, ctx: ExecCtx<'_>) -> ImgResult<(AiTensor, usize)> {
    let dims = input.dims();
    if axis >= dims.len() {
        return Err(ImgError::malformed_bounds(
            format!("Softmax axis {axis} out of range for rank {}", dims.len()),
            None,
            dims.len() as u64,
            axis as u64,
        ));
    }
    let axis_len = dims[axis];
    if axis_len == 0 {
        return Err(ImgError::malformed(
            "Softmax axis length must be strictly positive",
            None,
        ));
    }
    let mut out = ctx.alloc_tensor(input.shape().clone())?;
    if out.numel() == 0 {
        return Ok((out, 1));
    }
    let inner: usize = dims[axis + 1..].iter().copied().product();
    let block = axis_len * inner;
    let xs = input.as_slice();
    let work = (out.numel() as u64).saturating_mul(4);
    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        block,
        work,
        ctx.max_workers,
        |start_outer, slice| {
            for (oi, dst_block) in slice.chunks_exact_mut(block).enumerate() {
                let o = start_outer + oi;
                let src_block = &xs[o * block..(o + 1) * block];
                for j in 0..inner {
                    let mut max_v = f64::NEG_INFINITY;
                    let mut saw_nan = false;
                    for a in 0..axis_len {
                        let v = f64::from(src_block[a * inner + j]);
                        if v.is_nan() {
                            saw_nan = true;
                        } else if v > max_v {
                            max_v = v;
                        }
                    }
                    if saw_nan || !max_v.is_finite() {
                        for a in 0..axis_len {
                            dst_block[a * inner + j] = f32::NAN;
                        }
                        continue;
                    }
                    let mut sum = 0.0f64;
                    for a in 0..axis_len {
                        let e = (f64::from(src_block[a * inner + j]) - max_v).exp();
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    for a in 0..axis_len {
                        let e = (f64::from(src_block[a * inner + j]) - max_v).exp();
                        dst_block[a * inner + j] = canon_zero_f32((e * inv) as f32);
                    }
                }
            }
        },
    )?;
    Ok((out, used))
}

fn op_add(a: &AiTensor, b: &AiTensor, ctx: ExecCtx<'_>) -> ImgResult<(AiTensor, usize)> {
    if a.shape() != b.shape() {
        return Err(ImgError::malformed(
            format!("Add shape mismatch: {:?} vs {:?}", a.dims(), b.dims()),
            None,
        ));
    }
    let mut out = ctx.alloc_tensor(a.shape().clone())?;
    let a_s = a.as_slice();
    let b_s = b.as_slice();
    let work = out.numel() as u64;
    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        1,
        work,
        ctx.max_workers,
        |start, dst| {
            let end = start + dst.len();
            for ((d, &x), &y) in dst.iter_mut().zip(&a_s[start..end]).zip(&b_s[start..end]) {
                *d = x + y;
            }
        },
    )?;
    Ok((out, used))
}

fn op_concat(ins: &[&AiTensor], axis: usize, ctx: ExecCtx<'_>) -> ImgResult<(AiTensor, usize)> {
    let Some(&first) = ins.first() else {
        return Err(ImgError::malformed(
            "Concat requires at least one input tensor",
            None,
        ));
    };
    let ref_dims = first.dims();
    if axis >= ref_dims.len() {
        return Err(ImgError::malformed_bounds(
            format!(
                "Concat axis {axis} out of range for rank {}",
                ref_dims.len()
            ),
            None,
            ref_dims.len() as u64,
            axis as u64,
        ));
    }
    let mut out_axis = 0usize;
    for (idx, t) in ins.iter().enumerate() {
        let d = t.dims();
        if d.len() != ref_dims.len() {
            return Err(ImgError::malformed(
                format!(
                    "Concat input {idx} rank {} does not match {}",
                    d.len(),
                    ref_dims.len()
                ),
                None,
            ));
        }
        for (ax, (&a, &b)) in d.iter().zip(ref_dims.iter()).enumerate() {
            if ax != axis && a != b {
                return Err(ImgError::malformed(
                    format!("Concat input {idx} dim {ax} mismatch: expected {b}, got {a}"),
                    None,
                ));
            }
        }
        out_axis = out_axis.checked_add(d[axis]).ok_or_else(|| {
            ImgError::overflow(
                "concat_axis_len",
                Some(out_axis as u64),
                Some(d[axis] as u64),
            )
        })?;
    }
    let mut out_dims = ref_dims.to_vec();
    out_dims[axis] = out_axis;
    let mut out = ctx.alloc_tensor(TensorShape::new(out_dims)?)?;
    if out.numel() == 0 {
        return Ok((out, 1));
    }

    let outer: usize = ref_dims[..axis].iter().copied().product();
    let inner: usize = ref_dims[axis + 1..].iter().copied().product();
    let out_block = out_axis * inner;
    let dst = out.as_mut_slice();
    for o in 0..outer {
        let mut cursor = o * out_block;
        for t in ins {
            let span = t.dims()[axis] * inner;
            let src_start = o * span;
            dst[cursor..cursor + span].copy_from_slice(&t.as_slice()[src_start..src_start + span]);
            cursor += span;
        }
    }
    Ok((out, 1))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttentionLayout {
    pub(crate) batch: usize,
    pub(crate) num_heads: usize,
    pub(crate) seq_q: usize,
    pub(crate) seq_k: usize,
    pub(crate) head_dim_k: usize,
    pub(crate) head_dim_v: usize,
    pub(crate) head_major: bool,
}

pub(crate) fn validate_embedding_indices(indices: &[f32], table_rows: usize) -> ImgResult<()> {
    for (pos, &raw) in indices.iter().enumerate() {
        if decode_exact_f32_index(raw, table_rows).is_none() {
            return Err(ImgError::malformed(
                format!(
                    "EmbeddingLookup index {raw} at position {pos} is not an exact integer in 0..{table_rows}"
                ),
                Some(pos as u64),
            ));
        }
    }
    Ok(())
}

pub(crate) fn resolve_embedding_shape(
    in_shape: &TensorShape,
    weight_shape: &TensorShape,
    pos_shape: Option<&TensorShape>,
) -> ImgResult<(usize, usize, usize, Option<usize>, TensorShape)> {
    let dims = in_shape.dims();
    if dims.is_empty() || dims.len() >= MAX_TENSOR_RANK {
        return Err(ImgError::malformed(
            format!(
                "EmbeddingLookup input rank must be in 1..{MAX_TENSOR_RANK}, got {}",
                dims.len()
            ),
            None,
        ));
    }
    let seq_len = dims[dims.len() - 1];
    let [table_rows, row_dim] = weight_shape.as_2d("EmbeddingLookup weight")?;
    if table_rows == 0 || row_dim == 0 || table_rows > MAX_EXACT_F32_INDEX as usize {
        return Err(ImgError::malformed(
            format!(
                "EmbeddingLookup weight must have 1 <= rows <= {MAX_EXACT_F32_INDEX} and dim >= 1, got [{table_rows}, {row_dim}]"
            ),
            None,
        ));
    }
    let pos_rows = if let Some(ps) = pos_shape {
        let [pr, pd] = ps.as_2d("EmbeddingLookup position_weight")?;
        if pr == 0 {
            return Err(ImgError::malformed(
                "EmbeddingLookup position_weight row count must be non-zero",
                None,
            ));
        }
        if pd != row_dim {
            return Err(ImgError::malformed_bounds(
                "EmbeddingLookup position_weight dimension mismatch",
                None,
                row_dim as u64,
                pd as u64,
            ));
        }
        if seq_len > pr {
            return Err(ImgError::malformed_bounds(
                format!(
                    "EmbeddingLookup sequence length ({seq_len}) exceeds positional table rows ({pr})"
                ),
                None,
                pr as u64,
                seq_len as u64,
            ));
        }
        Some(pr)
    } else {
        None
    };
    let mut out_dims = dims.to_vec();
    out_dims.push(row_dim);
    let out_shape = TensorShape::new(out_dims)?;
    Ok((seq_len, table_rows, row_dim, pos_rows, out_shape))
}

pub(crate) fn resolve_attention_layout(
    q_shape: &TensorShape,
    k_shape: &TensorShape,
    v_shape: &TensorShape,
    num_heads: usize,
    scale: Option<f32>,
) -> ImgResult<(AttentionLayout, TensorShape)> {
    if num_heads == 0 {
        return Err(ImgError::malformed(
            "ScaledDotProductAttention num_heads must be strictly positive",
            None,
        ));
    }
    if let Some(s) = scale
        && (!s.is_finite() || s <= 0.0)
    {
        return Err(ImgError::malformed(
            format!("ScaledDotProductAttention scale must be finite and > 0, got {s}"),
            None,
        ));
    }
    let (layout, out_dims) = match (q_shape.dims(), k_shape.dims(), v_shape.dims()) {
        (&[bq, lq, qd], &[bk, lk, kd], &[bv, lv, vd]) => {
            if bq != bk || bq != bv || lk != lv || qd != kd {
                return Err(ImgError::malformed(
                    format!(
                        "incompatible rank-3 ScaledDotProductAttention shapes Q={:?}, K={:?}, V={:?}",
                        q_shape.dims(),
                        k_shape.dims(),
                        v_shape.dims()
                    ),
                    None,
                ));
            }
            if qd == 0 || vd == 0 || !qd.is_multiple_of(num_heads) || !vd.is_multiple_of(num_heads)
            {
                return Err(ImgError::malformed(
                    format!(
                        "ScaledDotProductAttention dims (qk={qd}, v={vd}) must be positive multiples of num_heads ({num_heads})"
                    ),
                    None,
                ));
            }
            (
                AttentionLayout {
                    batch: bq,
                    num_heads,
                    seq_q: lq,
                    seq_k: lk,
                    head_dim_k: qd / num_heads,
                    head_dim_v: vd / num_heads,
                    head_major: false,
                },
                vec![bq, lq, vd],
            )
        }
        (&[bq, hq, lq, dk], &[bk, hk, lk, kdk], &[bv, hv, lv, dv]) => {
            if bq != bk
                || bq != bv
                || hq != num_heads
                || hk != num_heads
                || hv != num_heads
                || lk != lv
                || dk != kdk
            {
                return Err(ImgError::malformed(
                    format!(
                        "incompatible rank-4 ScaledDotProductAttention shapes Q={:?}, K={:?}, V={:?} for num_heads={num_heads}",
                        q_shape.dims(),
                        k_shape.dims(),
                        v_shape.dims()
                    ),
                    None,
                ));
            }
            if dk == 0 || dv == 0 {
                return Err(ImgError::malformed(
                    "ScaledDotProductAttention head dimensions must be strictly positive",
                    None,
                ));
            }
            (
                AttentionLayout {
                    batch: bq,
                    num_heads,
                    seq_q: lq,
                    seq_k: lk,
                    head_dim_k: dk,
                    head_dim_v: dv,
                    head_major: true,
                },
                vec![bq, num_heads, lq, dv],
            )
        }
        (qd, kd, vd) => {
            return Err(ImgError::malformed(
                format!(
                    "ScaledDotProductAttention expects matching rank-3 [B, L, H*D] or rank-4 [B, H, L, D] shapes, got Q={qd:?}, K={kd:?}, V={vd:?}"
                ),
                None,
            ));
        }
    };
    if layout.seq_q > 0 && layout.seq_k == 0 {
        return Err(ImgError::malformed(
            "ScaledDotProductAttention key/value sequence length must be > 0 when query length > 0",
            None,
        ));
    }
    Ok((layout, TensorShape::new(out_dims)?))
}

pub(crate) fn infer_node_output_shape(
    node: &GraphNode,
    in_shapes: &[TensorShape],
    weights: &WeightStore,
) -> ImgResult<TensorShape> {
    match &node.op {
        TensorOp::Conv2d { weight, params, .. } => {
            let [n, cin, in_h, in_w] = in_shapes[0].as_nchw("Conv2d input")?;
            let [cout, w_cin, kh, kw] =
                weights.require(weight)?.shape().as_nchw("Conv2d weight")?;
            if n == 0 {
                return Err(ImgError::malformed("Conv2d batch size must be > 0", None));
            }
            if cin != w_cin {
                return Err(ImgError::malformed_bounds(
                    "Conv2d input channel mismatch",
                    None,
                    w_cin as u64,
                    cin as u64,
                ));
            }
            let [out_h, out_w] = params.output_hw(in_h, in_w, kh, kw)?;
            TensorShape::new(vec![n, cout, out_h, out_w])
        }
        TensorOp::DepthwiseConv2d { weight, params, .. } => {
            let [n, c, in_h, in_w] = in_shapes[0].as_nchw("DepthwiseConv2d input")?;
            let [wc, _, kh, kw] = weights
                .require(weight)?
                .shape()
                .as_nchw("DepthwiseConv2d weight")?;
            if n == 0 {
                return Err(ImgError::malformed(
                    "DepthwiseConv2d batch size must be > 0",
                    None,
                ));
            }
            if c != wc {
                return Err(ImgError::malformed_bounds(
                    "DepthwiseConv2d channel mismatch",
                    None,
                    wc as u64,
                    c as u64,
                ));
            }
            let [out_h, out_w] = params.output_hw(in_h, in_w, kh, kw)?;
            TensorShape::new(vec![n, c, out_h, out_w])
        }
        TensorOp::Linear { weight, .. } => {
            let Some((&in_k, prefix)) = in_shapes[0].dims().split_last() else {
                return Err(ImgError::malformed(
                    "Linear input must have rank >= 1",
                    None,
                ));
            };
            let [m, k] = weights.require(weight)?.shape().as_2d("Linear weight")?;
            if in_k != k {
                return Err(ImgError::malformed_bounds(
                    "Linear input last dimension does not match weight columns",
                    None,
                    k as u64,
                    in_k as u64,
                ));
            }
            let mut out_dims = prefix.to_vec();
            out_dims.push(m);
            TensorShape::new(out_dims)
        }
        TensorOp::MatMul => match (in_shapes[0].dims(), in_shapes[1].dims()) {
            (&[m, k1], &[k2, n]) if k1 == k2 => TensorShape::new(vec![m, n]),
            (&[b1, m, k1], &[b2, k2, n]) if b1 == b2 && k1 == k2 => {
                TensorShape::new(vec![b1, m, n])
            }
            (ad, bd) => Err(ImgError::malformed(
                format!("incompatible MatMul shapes {ad:?} and {bd:?}"),
                None,
            )),
        },
        TensorOp::FoldedBatchNorm { scale, .. } => {
            let c = match in_shapes[0].dims() {
                &[_, c, _, _] | &[_, c] => c,
                other => {
                    return Err(ImgError::malformed(
                        format!("FoldedBatchNorm expects [N, C, H, W] or [N, C], got {other:?}"),
                        None,
                    ));
                }
            };
            let sl = weights.require(scale)?.shape().as_1d(scale)?;
            if c != sl {
                return Err(ImgError::malformed_bounds(
                    "FoldedBatchNorm channel mismatch",
                    None,
                    sl as u64,
                    c as u64,
                ));
            }
            Ok(in_shapes[0].clone())
        }
        TensorOp::LayerNorm { weight, bias, .. } => {
            let Some(&d) = in_shapes[0].dims().last() else {
                return Err(ImgError::malformed(
                    "LayerNorm input must have rank >= 1",
                    None,
                ));
            };
            if d == 0 {
                return Err(ImgError::malformed(
                    "LayerNorm normalized axis must be non-zero",
                    None,
                ));
            }
            if let Some(wn) = weight {
                let wl = weights.require(wn)?.shape().as_1d(wn)?;
                if wl != d {
                    return Err(ImgError::malformed_bounds(
                        "LayerNorm weight length mismatch",
                        None,
                        d as u64,
                        wl as u64,
                    ));
                }
            }
            if let Some(bn) = bias {
                let bl = weights.require(bn)?.shape().as_1d(bn)?;
                if bl != d {
                    return Err(ImgError::malformed_bounds(
                        "LayerNorm bias length mismatch",
                        None,
                        d as u64,
                        bl as u64,
                    ));
                }
            }
            Ok(in_shapes[0].clone())
        }
        TensorOp::ReLU | TensorOp::SiLU | TensorOp::GELU => Ok(in_shapes[0].clone()),
        TensorOp::MaxPool2d { params } => {
            let [n, c, in_h, in_w] = in_shapes[0].as_nchw("MaxPool2d input")?;
            let [out_h, out_w] = params.output_hw(in_h, in_w)?;
            TensorShape::new(vec![n, c, out_h, out_w])
        }
        TensorOp::UpsampleNearest2x => {
            let [n, c, in_h, in_w] = in_shapes[0].as_nchw("UpsampleNearest2x input")?;
            let out_h = in_h
                .checked_mul(2)
                .ok_or_else(|| ImgError::overflow("upsample2x_h", Some(in_h as u64), Some(2)))?;
            let out_w = in_w
                .checked_mul(2)
                .ok_or_else(|| ImgError::overflow("upsample2x_w", Some(in_w as u64), Some(2)))?;
            TensorShape::new(vec![n, c, out_h, out_w])
        }
        TensorOp::GlobalAvgPool { keepdims } => {
            let [n, c, h, w] = in_shapes[0].as_nchw("GlobalAvgPool input")?;
            if h == 0 || w == 0 {
                return Err(ImgError::malformed(
                    "GlobalAvgPool spatial dimensions must be strictly positive",
                    None,
                ));
            }
            if *keepdims {
                TensorShape::new(vec![n, c, 1, 1])
            } else {
                TensorShape::new(vec![n, c])
            }
        }
        TensorOp::Softmax { axis } => {
            let dims = in_shapes[0].dims();
            if *axis >= dims.len() {
                return Err(ImgError::malformed_bounds(
                    format!("Softmax axis {axis} out of range for rank {}", dims.len()),
                    None,
                    dims.len() as u64,
                    *axis as u64,
                ));
            }
            if dims[*axis] == 0 {
                return Err(ImgError::malformed(
                    "Softmax axis length must be strictly positive",
                    None,
                ));
            }
            Ok(in_shapes[0].clone())
        }
        TensorOp::Add => {
            if in_shapes[0] != in_shapes[1] {
                return Err(ImgError::malformed(
                    format!(
                        "Add shape mismatch: {:?} vs {:?}",
                        in_shapes[0].dims(),
                        in_shapes[1].dims()
                    ),
                    None,
                ));
            }
            Ok(in_shapes[0].clone())
        }
        TensorOp::Concat { axis } => {
            let Some(first) = in_shapes.first() else {
                return Err(ImgError::malformed(
                    "Concat requires at least one input tensor",
                    None,
                ));
            };
            let ref_dims = first.dims();
            if *axis >= ref_dims.len() {
                return Err(ImgError::malformed_bounds(
                    format!(
                        "Concat axis {axis} out of range for rank {}",
                        ref_dims.len()
                    ),
                    None,
                    ref_dims.len() as u64,
                    *axis as u64,
                ));
            }
            let mut out_axis = 0usize;
            for (idx, s) in in_shapes.iter().enumerate() {
                let d = s.dims();
                if d.len() != ref_dims.len() {
                    return Err(ImgError::malformed(
                        format!(
                            "Concat input {idx} rank {} does not match {}",
                            d.len(),
                            ref_dims.len()
                        ),
                        None,
                    ));
                }
                for (ax, (&a, &b)) in d.iter().zip(ref_dims.iter()).enumerate() {
                    if ax != *axis && a != b {
                        return Err(ImgError::malformed(
                            format!("Concat input {idx} dim {ax} mismatch: expected {b}, got {a}"),
                            None,
                        ));
                    }
                }
                out_axis = out_axis.checked_add(d[*axis]).ok_or_else(|| {
                    ImgError::overflow(
                        "concat_axis_len",
                        Some(out_axis as u64),
                        Some(d[*axis] as u64),
                    )
                })?;
            }
            let mut out_dims = ref_dims.to_vec();
            out_dims[*axis] = out_axis;
            TensorShape::new(out_dims)
        }
        TensorOp::EmbeddingLookup {
            weight,
            position_weight,
        } => {
            let ws = weights.require(weight)?.shape();
            let ps = match position_weight {
                Some(pn) => Some(weights.require(pn)?.shape()),
                None => None,
            };
            let (_, _, _, _, out_shape) = resolve_embedding_shape(&in_shapes[0], ws, ps)?;
            Ok(out_shape)
        }
        TensorOp::ScaledDotProductAttention {
            num_heads, scale, ..
        } => {
            let (_, out_shape) = resolve_attention_layout(
                &in_shapes[0],
                &in_shapes[1],
                &in_shapes[2],
                *num_heads,
                *scale,
            )?;
            Ok(out_shape)
        }
    }
}

fn op_embedding_lookup(
    indices: &AiTensor,
    weight: &AiTensor,
    position_weight: Option<&AiTensor>,
    ctx: ExecCtx<'_>,
) -> ImgResult<(AiTensor, usize)> {
    let (seq_len, table_rows, row_dim, _, out_shape) = resolve_embedding_shape(
        indices.shape(),
        weight.shape(),
        position_weight.map(AiTensor::shape),
    )?;
    let idx_slice = indices.as_slice();
    // Validate every index before allocating the output buffer so OOB,
    // negative, fractional, and non-finite inputs fail closed without panic.
    validate_embedding_indices(idx_slice, table_rows)?;

    let mut out = ctx.alloc_tensor(out_shape)?;
    if out.numel() == 0 {
        return Ok((out, 1));
    }

    let table = weight.as_slice();
    let pos_table = position_weight.map(AiTensor::as_slice);
    let work = out.numel() as u64;
    let used = for_each_row_group_parallel(
        out.as_mut_slice(),
        row_dim,
        work,
        ctx.max_workers,
        |start_item, slice| {
            for (off, dst_row) in slice.chunks_exact_mut(row_dim).enumerate() {
                let item = start_item + off;
                let row = decode_exact_f32_index(idx_slice[item], table_rows).unwrap_or(0);
                let src_row = &table[row * row_dim..(row + 1) * row_dim];
                if let Some(pt) = pos_table {
                    let pos = item % seq_len;
                    let pos_row = &pt[pos * row_dim..(pos + 1) * row_dim];
                    for ((d, &tv), &pv) in dst_row.iter_mut().zip(src_row).zip(pos_row) {
                        *d = tv + pv;
                    }
                } else {
                    dst_row.copy_from_slice(src_row);
                }
            }
        },
    )?;
    Ok((out, used))
}

fn op_sdpa(
    q: &AiTensor,
    k: &AiTensor,
    v: &AiTensor,
    num_heads: usize,
    causal: bool,
    scale: Option<f32>,
    ctx: ExecCtx<'_>,
) -> ImgResult<(AiTensor, usize)> {
    let (layout, out_shape) =
        resolve_attention_layout(q.shape(), k.shape(), v.shape(), num_heads, scale)?;
    let mut out = ctx.alloc_tensor(out_shape)?;
    if layout.batch == 0 || out.numel() == 0 {
        return Ok((out, 1));
    }

    let h_count = layout.num_heads;
    let lq = layout.seq_q;
    let lk = layout.seq_k;
    let dk = layout.head_dim_k;
    let dv = layout.head_dim_v;
    let total_rows = out.numel() / dv;
    let scale_f64 = scale.map_or_else(|| 1.0 / (dk as f64).sqrt(), f64::from);

    let work = (total_rows as u64)
        .saturating_mul(lk as u64)
        .saturating_mul((dk as u64).saturating_add(dv as u64));
    let requested = resolve_workers(ctx.max_workers)?;
    let planned_workers = if cfg!(target_arch = "wasm32")
        || requested <= 1
        || total_rows <= 1
        || work < DEFAULT_AI_PARALLEL_WORK
    {
        1usize
    } else {
        requested.min(total_rows).min(crate::MAX_AI_WORKERS)
    };

    // Reserve per-worker `f64` score (`lk`) + accumulator (`dv`) scratch under
    // `BudgetTracker` before launching workers.
    let scratch_elems = (lk as u64).checked_add(dv as u64).ok_or_else(|| {
        ImgError::overflow("sdpa_scratch_elems", Some(lk as u64), Some(dv as u64))
    })?;
    let per_worker_bytes = scratch_elems.checked_mul(8).ok_or_else(|| {
        ImgError::overflow("sdpa_scratch_worker_bytes", Some(scratch_elems), Some(8))
    })?;
    let total_scratch_bytes = per_worker_bytes
        .checked_mul(planned_workers as u64)
        .ok_or_else(|| {
            ImgError::overflow(
                "sdpa_scratch_total_bytes",
                Some(per_worker_bytes),
                Some(planned_workers as u64),
            )
        })?;
    let budget = ctx.tracker.budget();
    budget.check_chunk_bytes(per_worker_bytes)?;
    budget.check_alloc_bytes(total_scratch_bytes)?;
    ctx.tracker.try_alloc(total_scratch_bytes)?;

    let qs = q.as_slice();
    let ks = k.as_slice();
    let vs = v.as_slice();
    let simd = ctx.simd;
    let head_major = layout.head_major;
    let k_seq_stride = if head_major { dk } else { h_count * dk };
    let v_seq_stride = if head_major { dv } else { h_count * dv };

    let run_res = for_each_row_group_parallel(
        out.as_mut_slice(),
        dv,
        work,
        Some(planned_workers),
        |start_row, slice| {
            let mut scores = vec![0.0f64; lk];
            let mut acc = vec![0.0f64; dv];
            for (ri, dst_row) in slice.chunks_exact_mut(dv).enumerate() {
                let row = start_row + ri;
                let (qi, q_base, k_base, v_base) = if head_major {
                    let qi = row % lq;
                    let bh = row / lq;
                    (qi, row * dk, bh * lk * dk, bh * lk * dv)
                } else {
                    let h = row % h_count;
                    let bq = row / h_count;
                    let qi = bq % lq;
                    let b = bq / lq;
                    (
                        qi,
                        bq * k_seq_stride + h * dk,
                        b * lk * k_seq_stride + h * dk,
                        b * lk * v_seq_stride + h * dv,
                    )
                };
                let active_k = if causal { qi.min(lk - 1) + 1 } else { lk };
                let q_slice = &qs[q_base..q_base + dk];

                let mut max_v = f64::NEG_INFINITY;
                let mut saw_nan = false;
                for (ki, slot) in scores[..active_k].iter_mut().enumerate() {
                    let k_off = k_base + ki * k_seq_stride;
                    let raw_sc =
                        f64::from(dot_f32(q_slice, &ks[k_off..k_off + dk], simd)) * scale_f64;
                    // Align extreme |dot * scale| > f32::MAX overflow to ±Inf
                    // (matching WGSL f32) while keeping f64 precision in range.
                    let sc = if (raw_sc as f32).is_finite() {
                        raw_sc
                    } else {
                        f64::from(raw_sc as f32)
                    };
                    *slot = sc;
                    if sc.is_nan() {
                        saw_nan = true;
                    } else if sc > max_v {
                        max_v = sc;
                    }
                }
                if saw_nan || !max_v.is_finite() {
                    dst_row.fill(f32::NAN);
                    continue;
                }

                let mut sum = 0.0f64;
                for slot in &mut scores[..active_k] {
                    let e = (*slot - max_v).exp();
                    *slot = e;
                    sum += e;
                }
                if !sum.is_finite() || sum <= 0.0 {
                    dst_row.fill(f32::NAN);
                    continue;
                }
                let inv = 1.0 / sum;

                acc.fill(0.0);
                for (ki, &e) in scores[..active_k].iter().enumerate() {
                    let w = e * inv;
                    let v_off = v_base + ki * v_seq_stride;
                    let v_slice = &vs[v_off..v_off + dv];
                    for (a, &vv) in acc.iter_mut().zip(v_slice) {
                        *a += w * f64::from(vv);
                    }
                }
                for (d, &a) in dst_row.iter_mut().zip(&acc) {
                    *d = canon_zero_f32(a as f32);
                }
            }
        },
    );
    ctx.tracker.free(total_scratch_bytes);
    let used = run_res?;
    Ok((out, used))
}
