//! Pure, generic `naga`-validated WGSL tensor, linear-algebra, and affine-warp
//! compute kernels plus a `ResourceBudget`-bounded GPU execution runner.
//!
//! This module contains strictly domain-agnostic `f32` array/tensor primitives
//! (convolutions, `16×16` tiled shared-memory matrix multiply, normalization,
//! activations, pooling, upsampling, softmax, elementwise add, strided concat,
//! batched cosine similarity, inverse-affine RGB/RGBA-to-NCHW warp, indexed
//! row-table lookup, and scaled dot-product attention) with no
//! higher-level model, graph-format, or application policy.
//!
//! All 16 shaders in [`ALL_TENSOR_SHADERS`] validate under baseline WebGPU
//! (`naga::valid::Capabilities::empty()`, `ValidationFlags::all()`) and keep
//! `var<workgroup>` storage at or below [`TENSOR_MAX_WORKGROUP_STORAGE_BYTES`]
//! (`2,048 B`, well under WebGPU's `16,384 B` limit). They are intentionally
//! kept separate from [`crate::shaders::ALL_SHADERS`] so image-only
//! [`WgpuBackend::new`] callers pay zero extra cold-init validation or
//! pipeline-compilation latency.

use core::num::NonZeroU64;
use std::sync::{Arc, OnceLock};

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_ops::BorderMode;
use serde::{Deserialize, Serialize};

use crate::backend::{
    BufAllocOpts, COPY_ALIGN, CompiledPipeline, DeviceLease, GpuAdapterInfo, GpuMemoryArchitecture,
    GpuStagingMode, GpuTransferStats, GpuTuning, GpuVramLedger, TrackedGpuBuffer, WgpuBackend,
    align_up_copy, align_up_pow2, bgl_storage, bgl_uniform, compile_pipeline, storage_handle_usage,
};
use crate::shaders::{
    MAX_WORKGROUP_STORAGE_BYTES, ShaderDescriptor, ValidatedShader, WORKGROUP_EDGE_2D,
    specialize_pointwise_workgroup, validate_wgsl,
};

/// Tile edge (in `f32` elements) used by the `16×16` `var<workgroup>`-tiled
/// [`TENSOR_MATMUL_WGSL`] and [`TENSOR_CONV2D_WGSL`] compute kernels.
pub const TENSOR_TILE_EDGE: u32 = 16;

/// Canonical 1D workgroup size used by elementwise, reduction, concat, and
/// batched cosine-similarity tensor kernels.
pub const TENSOR_WORKGROUP_1D: u32 = 256;

/// Maximum `var<workgroup>` shared-memory footprint (in bytes) across all
/// shaders in [`ALL_TENSOR_SHADERS`] (`2 * 256 * 4 = 2,048 B <= 16,384 B`).
pub const TENSOR_MAX_WORKGROUP_STORAGE_BYTES: u32 = 2_048;

/// Maximum source/destination spatial dimension accepted by `WarpRgbToNchw`
/// so `2 * (len - 1)` and split integer affine coordinates stay within `i32`.
const MAX_WARP_DIM: u32 = 1 << 27;

/// Safe integer-split bound (`2^28`) for `WarpRgbToNchw` affine translations.
const WARP_COORD_LIMIT_F64: f64 = 268_435_456.0;

/// Canonical quiet-NaN IEEE-754 `f32` bit pattern.
const CANON_QNAN_BITS: u32 = 0x7fc0_0000;

/// Grouped `NCHW` 2D convolution (`16×16` `var<workgroup>`-tiled implicit GEMM,
/// `2,048 B` shared memory) with stride, symmetric zero padding, dilation,
/// `groups >= 1`, and optional fused bias.
pub const TENSOR_CONV2D_WGSL: &str = r#"
struct Conv2dParams {
    batch: u32,
    cin: u32,
    in_h: u32,
    in_w: u32,
    cout: u32,
    out_h: u32,
    out_w: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw: u32,
    groups: u32,
    has_bias: u32,
    ox: u32,
    oy: u32,
    oz: u32,
}

@group(0) @binding(0) var<uniform> params: Conv2dParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

// Sentinel stored in `tile_x` (as raw u32 bits, keeping shared memory at 2,048 B)
// for out-of-bounds zero-padded taps so non-finite weights are skipped rather
// than multiplying 0.0 * NaN/Inf. Any in-bounds NaN with this exact payload is
// canonicalized to 0x7fc00000u on load.
const CONV_OOB_SENTINEL: u32 = 0x7fc00001u;
const CONV_CANON_QNAN: u32 = 0x7fc00000u;

var<workgroup> tile_w: array<f32, 256>;
var<workgroup> tile_x: array<u32, 256>;

@compute @workgroup_size(16, 16, 1)
fn tensor_conv2d(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let cin_per_g = params.cin / params.groups;
    let cout_per_g = params.cout / params.groups;
    let k_plane = params.kh * params.kw;
    let k_total = cin_per_g * k_plane;
    let spatial = params.out_h * params.out_w;
    let in_plane = params.in_h * params.in_w;

    let total_bg = params.batch * params.groups;
    let valid_bg = wid.z < total_bg - params.oz;
    let bg = params.oz + wid.z;
    let bi = bg / params.groups;
    let g = bg % params.groups;

    let col_off = wid.x * 16u + lx;
    let row_off = wid.y * 16u + ly;
    let valid_col = valid_bg && (col_off < spatial - params.ox);
    let valid_row = valid_bg && (row_off < cout_per_g - params.oy);
    let col = params.ox + col_off;
    let row = params.oy + row_off;

    let oc = g * cout_per_g + row;
    let oh = col / params.out_w;
    let ow = col % params.out_w;
    let oh_base = oh * params.sh;
    let ow_base = ow * params.sw;
    let x_group_base = (bi * params.cin + g * cin_per_g) * in_plane;
    let w_oc_base = oc * k_total;

    var acc: f32 = 0.0;
    if (valid_row && params.has_bias != 0u) {
        acc = bias[oc];
    }

    var num_tiles: u32 = 0u;
    if (k_total > 0u) {
        num_tiles = (k_total - 1u) / 16u + 1u;
    }

    for (var ti: u32 = 0u; ti < num_tiles; ti = ti + 1u) {
        let k0 = ti * 16u;
        let tile_k = min(16u, k_total - k0);

        var wv: f32 = 0.0;
        if (valid_row && lx < tile_k) {
            wv = weight[w_oc_base + k0 + lx];
        }
        tile_w[ly * 16u + lx] = wv;

        var xb: u32 = CONV_OOB_SENTINEL;
        if (valid_col && ly < tile_k) {
            let xk = k0 + ly;
            let kx = xk % params.kw;
            let tmp = xk / params.kw;
            let ky = tmp % params.kh;
            let ic_in_g = tmp / params.kh;
            let y_pos = oh_base + ky * params.dh;
            let x_pos = ow_base + kx * params.dw;
            if (y_pos >= params.ph && x_pos >= params.pw) {
                let ih = y_pos - params.ph;
                let iw = x_pos - params.pw;
                if (ih < params.in_h && iw < params.in_w) {
                    let raw = bitcast<u32>(src[x_group_base + ic_in_g * in_plane + ih * params.in_w + iw]);
                    xb = select(raw, CONV_CANON_QNAN, raw == CONV_OOB_SENTINEL);
                }
            }
        }
        tile_x[ly * 16u + lx] = xb;

        workgroupBarrier();

        if (valid_row && valid_col) {
            for (var t: u32 = 0u; t < tile_k; t = t + 1u) {
                let tb = tile_x[t * 16u + lx];
                if (tb != CONV_OOB_SENTINEL) {
                    acc = acc + bitcast<f32>(tb) * tile_w[ly * 16u + t];
                }
            }
        }

        workgroupBarrier();
    }

    if (valid_row && valid_col) {
        dst[(bi * params.cout + oc) * spatial + col] = acc;
    }
}
"#;

/// Depthwise `NCHW` 2D convolution (`weight [C, 1, Kh, Kw]`) with stride,
/// symmetric zero padding, dilation, and optional fused bias (`0 B` shared
/// memory; 2D workgroup is specialized from [`GpuTuning`]).
pub const TENSOR_DEPTHWISE_CONV2D_WGSL: &str = r#"
struct DwConv2dParams {
    batch: u32,
    channels: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw: u32,
    has_bias: u32,
    ox: u32,
    oy: u32,
    oz: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: DwConv2dParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn tensor_depthwise_conv2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_nc = params.batch * params.channels;
    if (gid.x >= params.out_w - params.ox || gid.y >= params.out_h - params.oy || gid.z >= total_nc - params.oz) {
        return;
    }
    let ow = params.ox + gid.x;
    let oh = params.oy + gid.y;
    let nc = params.oz + gid.z;

    let ch = nc % params.channels;
    let x_base = nc * (params.in_h * params.in_w);
    let w_base = ch * (params.kh * params.kw);
    let oh_base = oh * params.sh;
    let ow_base = ow * params.sw;

    var acc: f32 = 0.0;
    if (params.has_bias != 0u) {
        acc = bias[ch];
    }

    for (var ky: u32 = 0u; ky < params.kh; ky = ky + 1u) {
        let y_pos = oh_base + ky * params.dh;
        if (y_pos < params.ph) {
            continue;
        }
        let ih = y_pos - params.ph;
        if (ih >= params.in_h) {
            continue;
        }
        let x_row = x_base + ih * params.in_w;
        let w_row = w_base + ky * params.kw;
        for (var kx: u32 = 0u; kx < params.kw; kx = kx + 1u) {
            let x_pos = ow_base + kx * params.dw;
            if (x_pos < params.pw) {
                continue;
            }
            let iw = x_pos - params.pw;
            if (iw < params.in_w) {
                acc = acc + src[x_row + iw] * weight[w_row + kx];
            }
        }
    }

    dst[(nc * params.out_h + oh) * params.out_w + ow] = acc;
}
"#;

/// Batched `16×16` `var<workgroup>`-tiled shared-memory GEMM (`2,048 B`)
/// covering both `MatMul` (`A @ B`, `transpose_b = 0`) and `Linear`
/// (`A @ B^T + bias`, `transpose_b = 1`) for arbitrary `M, N, K`.
pub const TENSOR_MATMUL_WGSL: &str = r#"
struct MatMulParams {
    batch: u32,
    m: u32,
    n: u32,
    k: u32,
    transpose_b: u32,
    has_bias: u32,
    b_batch_stride: u32,
    ox: u32,
    oy: u32,
    oz: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: MatMulParams;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn tensor_matmul(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let valid_b = wid.z < params.batch - params.oz;
    let bi = params.oz + wid.z;
    let tile_col_off = wid.x * 16u;
    let tile_row_off = wid.y * 16u;
    let col_off = tile_col_off + lx;
    let row_off = tile_row_off + ly;
    let rem_m = params.m - params.oy;
    let rem_n = params.n - params.ox;
    let valid_row = valid_b && (row_off < rem_m);
    let valid_col = valid_b && (col_off < rem_n);
    let col = params.ox + col_off;
    let row = params.oy + row_off;

    let a_base = bi * (params.m * params.k);
    let b_base = bi * params.b_batch_stride;

    var acc: f32 = 0.0;
    var num_tiles: u32 = 0u;
    if (params.k > 0u) {
        num_tiles = (params.k - 1u) / 16u + 1u;
    }

    for (var ti: u32 = 0u; ti < num_tiles; ti = ti + 1u) {
        let k0 = ti * 16u;
        let tile_k = min(16u, params.k - k0);

        var av: f32 = 0.0;
        if (valid_row && lx < tile_k) {
            av = a[a_base + row * params.k + k0 + lx];
        }
        tile_a[ly * 16u + lx] = av;

        if (params.transpose_b != 0u) {
            // Coalesced load along K from B[N, K], stored transposed as [K, N].
            let bc_off = tile_col_off + ly;
            var bv: f32 = 0.0;
            if (valid_b && bc_off < rem_n && lx < tile_k) {
                let bc = params.ox + bc_off;
                bv = b[b_base + bc * params.k + k0 + lx];
            }
            tile_b[lx * 16u + ly] = bv;
        } else {
            var bv: f32 = 0.0;
            if (valid_col && ly < tile_k) {
                bv = b[b_base + (k0 + ly) * params.n + col];
            }
            tile_b[ly * 16u + lx] = bv;
        }

        workgroupBarrier();

        if (valid_row && valid_col) {
            for (var t: u32 = 0u; t < tile_k; t = t + 1u) {
                acc = acc + tile_a[ly * 16u + t] * tile_b[t * 16u + lx];
            }
        }

        workgroupBarrier();
    }

    if (valid_row && valid_col) {
        if (params.has_bias != 0u) {
            acc = acc + bias[col];
        }
        dst[bi * (params.m * params.n) + row * params.n + col] = acc;
    }
}
"#;

/// Pre-folded per-channel affine normalization `x * scale[c] + shift[c]` over
/// `[N, C, H, W]` (`plane = H * W`) or `[N, C]` (`plane = 1`).
pub const TENSOR_FOLDED_BATCH_NORM_WGSL: &str = r#"
struct FoldedBnParams {
    total: u32,
    channels: u32,
    plane: u32,
    base_idx: u32,
}

@group(0) @binding(0) var<uniform> params: FoldedBnParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> scale: array<f32>;
@group(0) @binding(3) var<storage, read> shift: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn tensor_folded_batch_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.total - params.base_idx) {
        return;
    }
    let idx = params.base_idx + gid.x;
    let ch = (idx / params.plane) % params.channels;
    dst[idx] = src[idx] * scale[ch] + shift[ch];
}
"#;

/// Two-pass, anchor-shifted layer normalization over the trailing axis `dim`
/// using a 256-lane `var<workgroup>` parallel reduction (`1,024 B`).
pub const TENSOR_LAYER_NORM_WGSL: &str = r#"
struct LayerNormParams {
    rows: u32,
    dim: u32,
    has_weight: u32,
    has_bias: u32,
    eps: f32,
    base_row: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: LayerNormParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

var<workgroup> shared_buf: array<f32, 256>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn canon_zero_f32(x: f32) -> f32 {
    if (bitcast<u32>(x) == 0x80000000u) {
        return 0.0;
    }
    return x;
}

@compute @workgroup_size(256, 1, 1)
fn tensor_layer_norm(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let valid = wid.x < (params.rows - params.base_row);
    let row = params.base_row + wid.x;
    let base = row * params.dim;
    let inv_d = 1.0 / f32(params.dim);

    var anchor: f32 = 0.0;
    if (valid) {
        let a0 = src[base];
        if (is_finite_f32(a0) && abs(a0) <= 1.0e18) {
            anchor = a0;
        }
    }

    var local_sum: f32 = 0.0;
    if (valid) {
        var i: u32 = lid;
        loop {
            if (i >= params.dim) {
                break;
            }
            local_sum = local_sum + (src[base + i] - anchor);
            if (params.dim - i <= 256u) {
                break;
            }
            i = i + 256u;
        }
    }
    shared_buf[lid] = local_sum;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid < s) {
            shared_buf[lid] = shared_buf[lid] + shared_buf[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let mean_shift = shared_buf[0u] * inv_d;
    workgroupBarrier();

    var local_var: f32 = 0.0;
    if (valid) {
        var i: u32 = lid;
        loop {
            if (i >= params.dim) {
                break;
            }
            let diff = (src[base + i] - anchor) - mean_shift;
            local_var = local_var + diff * diff;
            if (params.dim - i <= 256u) {
                break;
            }
            i = i + 256u;
        }
    }
    shared_buf[lid] = local_var;
    workgroupBarrier();

    s = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid < s) {
            shared_buf[lid] = shared_buf[lid] + shared_buf[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let inv_std = 1.0 / sqrt(shared_buf[0u] * inv_d + params.eps);

    if (valid) {
        var i: u32 = lid;
        loop {
            if (i >= params.dim) {
                break;
            }
            var y = ((src[base + i] - anchor) - mean_shift) * inv_std;
            if (params.has_weight != 0u) {
                y = y * weight[i];
            }
            if (params.has_bias != 0u) {
                y = y + bias[i];
            }
            dst[base + i] = canon_zero_f32(y);
            if (params.dim - i <= 256u) {
                break;
            }
            i = i + 256u;
        }
    }
}
"#;

/// Elementwise activation kernel covering `ReLU` (`mode = 0`), `SiLU`
/// (`mode = 1`), and tanh-approximated `GELU` (`mode = 2`) with IEEE-754
/// bit-level `NaN`/`±Inf` and `-0.0` handling.
pub const TENSOR_ACTIVATION_WGSL: &str = r#"
struct ActivationParams {
    total: u32,
    mode: u32,
    base_idx: u32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> params: ActivationParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn is_nan_bits(bits: u32) -> bool {
    return (bits & 0x7fffffffu) > 0x7f800000u;
}

fn canon_zero_f32(x: f32) -> f32 {
    if (bitcast<u32>(x) == 0x80000000u) {
        return 0.0;
    }
    return x;
}

fn quiet_nan_f32() -> f32 {
    var bits: u32 = 0x7fc00000u;
    return bitcast<f32>(bits);
}

@compute @workgroup_size(256, 1, 1)
fn tensor_activation(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.total - params.base_idx) {
        return;
    }
    let idx = params.base_idx + gid.x;
    let x = src[idx];
    let bits = bitcast<u32>(x);
    if (is_nan_bits(bits)) {
        dst[idx] = quiet_nan_f32();
        return;
    }

    if (params.mode == 0u) {
        // ReLU: max(0, x), -0.0 -> +0.0.
        if (bits == 0x7f800000u || ((bits & 0x80000000u) == 0u && bits != 0u)) {
            dst[idx] = x;
        } else {
            dst[idx] = 0.0;
        }
    } else if (params.mode == 1u) {
        // SiLU: x * sigmoid(x).
        if (bits == 0x7f800000u) {
            dst[idx] = x;
            return;
        }
        if (bits == 0xff800000u) {
            dst[idx] = 0.0;
            return;
        }
        var sig: f32 = 0.0;
        if (x >= 0.0) {
            if (x > 20.0) {
                sig = 1.0;
            } else {
                sig = 1.0 / (1.0 + exp(-x));
            }
        } else {
            if (x < -104.0) {
                dst[idx] = 0.0;
                return;
            }
            let e = exp(x);
            sig = e / (1.0 + e);
        }
        dst[idx] = canon_zero_f32(x * sig);
    } else {
        // GELU (Hendrycks & Gimpel tanh approximation):
        // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
        if (bits == 0x7f800000u || x >= 10.0) {
            dst[idx] = x;
            return;
        }
        if (bits == 0xff800000u || x <= -10.0) {
            dst[idx] = 0.0;
            return;
        }
        let inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        // Compute 0.5 * (1 + tanh(inner)) = sigmoid(2 * inner) without
        // overflow at large |inner| (at x = 9.9, inner ~= 42.5) or
        // catastrophic cancellation for negative inner.
        var half_one_plus_tanh: f32 = 0.0;
        if (inner >= 0.0) {
            if (inner >= 15.0) {
                half_one_plus_tanh = 1.0;
            } else {
                half_one_plus_tanh = 1.0 / (1.0 + exp(-2.0 * inner));
            }
        } else {
            if (inner <= -52.0) {
                dst[idx] = 0.0;
                return;
            }
            let e = exp(2.0 * inner);
            half_one_plus_tanh = e / (1.0 + e);
        }
        dst[idx] = canon_zero_f32(x * half_one_plus_tanh);
    }
}
"#;

/// `NCHW` 2D max pooling with `padding < kernel` and `NaN` propagation (`0 B`
/// shared memory; 2D workgroup is specialized from [`GpuTuning`]).
pub const TENSOR_MAX_POOL2D_WGSL: &str = r#"
struct MaxPool2dParams {
    total_nc: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    ox: u32,
    oy: u32,
    oz: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: MaxPool2dParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn is_nan_bits(bits: u32) -> bool {
    return (bits & 0x7fffffffu) > 0x7f800000u;
}

fn quiet_nan_f32() -> f32 {
    var bits: u32 = 0x7fc00000u;
    return bitcast<f32>(bits);
}

fn neg_inf_f32() -> f32 {
    var bits: u32 = 0xff800000u;
    return bitcast<f32>(bits);
}

// Monotonic signed key for non-NaN IEEE-754 f32 (safe under fast-math for ±Inf).
fn f32_order_key(bits: u32) -> u32 {
    if ((bits & 0x80000000u) != 0u) {
        return ~bits;
    }
    return bits ^ 0x80000000u;
}

fn sat_sub(a: u32, b: u32) -> u32 {
    if (a > b) {
        return a - b;
    }
    return 0u;
}

@compute @workgroup_size(16, 16, 1)
fn tensor_max_pool2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w - params.ox || gid.y >= params.out_h - params.oy || gid.z >= params.total_nc - params.oz) {
        return;
    }
    let ow = params.ox + gid.x;
    let oh = params.oy + gid.y;
    let nc = params.oz + gid.z;

    let y_start = oh * params.sh;
    let x_start = ow * params.sw;
    let y0 = sat_sub(y_start, params.ph);
    let y1 = min(sat_sub(y_start + params.kh, params.ph), params.in_h);
    let x0 = sat_sub(x_start, params.pw);
    let x1 = min(sat_sub(x_start + params.kw, params.pw), params.in_w);

    let plane_base = nc * (params.in_h * params.in_w);
    var best_bits: u32 = 0xff800000u;
    var best_key: u32 = f32_order_key(0xff800000u);
    var has_val: bool = false;
    var saw_nan: bool = false;

    for (var iy: u32 = y0; iy < y1; iy = iy + 1u) {
        let row_base = plane_base + iy * params.in_w;
        for (var ix: u32 = x0; ix < x1; ix = ix + 1u) {
            let vb = bitcast<u32>(src[row_base + ix]);
            if (is_nan_bits(vb)) {
                saw_nan = true;
            } else {
                let vk = f32_order_key(vb);
                if (!has_val || vk > best_key) {
                    best_bits = vb;
                    best_key = vk;
                    has_val = true;
                }
            }
        }
    }

    let out_idx = (nc * params.out_h + oh) * params.out_w + ow;
    if (saw_nan) {
        dst[out_idx] = quiet_nan_f32();
    } else if (has_val) {
        dst[out_idx] = bitcast<f32>(best_bits);
    } else {
        dst[out_idx] = neg_inf_f32();
    }
}
"#;

/// Exact `2×` nearest-neighbor spatial upsampling `[N, C, H, W] -> [N, C, 2H, 2W]`
/// (`0 B` shared memory; 2D workgroup is specialized from [`GpuTuning`]).
pub const TENSOR_UPSAMPLE_NEAREST_2X_WGSL: &str = r#"
struct Upsample2xParams {
    total_nc: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    ox: u32,
    oy: u32,
    oz: u32,
}

@group(0) @binding(0) var<uniform> params: Upsample2xParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn tensor_upsample_nearest_2x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w - params.ox || gid.y >= params.out_h - params.oy || gid.z >= params.total_nc - params.oz) {
        return;
    }
    let ow = params.ox + gid.x;
    let oh = params.oy + gid.y;
    let nc = params.oz + gid.z;
    let ih = oh >> 1u;
    let iw = ow >> 1u;
    dst[(nc * params.out_h + oh) * params.out_w + ow] =
        src[(nc * params.in_h + ih) * params.in_w + iw];
}
"#;

/// Global spatial average pooling over `NCHW` planes using an anchor-shifted
/// 256-lane `var<workgroup>` parallel reduction (`1,024 B`).
pub const TENSOR_GLOBAL_AVG_POOL_WGSL: &str = r#"
struct GlobalAvgPoolParams {
    planes: u32,
    plane_len: u32,
    base_plane: u32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> params: GlobalAvgPoolParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

var<workgroup> shared_buf: array<f32, 256>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn canon_zero_f32(x: f32) -> f32 {
    if (bitcast<u32>(x) == 0x80000000u) {
        return 0.0;
    }
    return x;
}

@compute @workgroup_size(256, 1, 1)
fn tensor_global_avg_pool(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let valid = wid.x < (params.planes - params.base_plane);
    let plane_idx = params.base_plane + wid.x;
    let base = plane_idx * params.plane_len;

    var anchor: f32 = 0.0;
    if (valid) {
        let a0 = src[base];
        if (is_finite_f32(a0) && abs(a0) <= 1.0e18) {
            anchor = a0;
        }
    }

    var local_sum: f32 = 0.0;
    if (valid) {
        var i: u32 = lid;
        loop {
            if (i >= params.plane_len) {
                break;
            }
            local_sum = local_sum + (src[base + i] - anchor);
            if (params.plane_len - i <= 256u) {
                break;
            }
            i = i + 256u;
        }
    }
    shared_buf[lid] = local_sum;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid < s) {
            shared_buf[lid] = shared_buf[lid] + shared_buf[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (valid && lid == 0u) {
        let mean = anchor + shared_buf[0u] / f32(params.plane_len);
        dst[plane_idx] = canon_zero_f32(mean);
    }
}
"#;

/// Numerically stable max-shifted softmax along an arbitrary axis using a
/// 256-lane `var<workgroup>` parallel reduction (`2,048 B`). Slices containing
/// `NaN`, `+Inf`, or exclusively `-Inf` produce quiet `NaN`.
pub const TENSOR_SOFTMAX_WGSL: &str = r#"
struct SoftmaxParams {
    total_slices: u32,
    axis_len: u32,
    inner: u32,
    base_slice: u32,
}

@group(0) @binding(0) var<uniform> params: SoftmaxParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

var<workgroup> shared_f: array<f32, 256>;
var<workgroup> shared_u: array<u32, 256>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn canon_zero_f32(x: f32) -> f32 {
    if (bitcast<u32>(x) == 0x80000000u) {
        return 0.0;
    }
    return x;
}

fn quiet_nan_f32() -> f32 {
    var bits: u32 = 0x7fc00000u;
    return bitcast<f32>(bits);
}

fn safe_shifted_exp(v: f32, max_v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    if (bits == 0xff800000u) {
        return 0.0;
    }
    let diff = v - max_v;
    if (!is_finite_f32(diff) || diff < -104.0) {
        return 0.0;
    }
    return exp(diff);
}

@compute @workgroup_size(256, 1, 1)
fn tensor_softmax(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let valid = wid.x < (params.total_slices - params.base_slice);
    let slice_idx = params.base_slice + wid.x;
    let o = slice_idx / params.inner;
    let j = slice_idx % params.inner;
    let base = o * (params.axis_len * params.inner) + j;

    // Flag bits: 1u = has_finite, 2u = saw_nan_or_pos_inf.
    var local_max: f32 = 0.0;
    var local_flags: u32 = 0u;
    if (valid) {
        var a: u32 = lid;
        loop {
            if (a >= params.axis_len) {
                break;
            }
            let v = src[base + a * params.inner];
            let bits = bitcast<u32>(v);
            if ((bits & 0x7f800000u) == 0x7f800000u) {
                if (bits != 0xff800000u) {
                    local_flags = local_flags | 2u;
                }
            } else {
                if ((local_flags & 1u) == 0u || v > local_max) {
                    local_max = v;
                }
                local_flags = local_flags | 1u;
            }
            if (params.axis_len - a <= 256u) {
                break;
            }
            a = a + 256u;
        }
    }
    shared_f[lid] = local_max;
    shared_u[lid] = local_flags;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid < s) {
            let fa = shared_u[lid];
            let fb = shared_u[lid + s];
            if ((fb & 1u) != 0u) {
                let vb = shared_f[lid + s];
                if ((fa & 1u) == 0u || vb > shared_f[lid]) {
                    shared_f[lid] = vb;
                }
            }
            shared_u[lid] = fa | fb;
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    let max_v = shared_f[0u];
    let flags = shared_u[0u];
    let bad = ((flags & 2u) != 0u) || ((flags & 1u) == 0u);
    workgroupBarrier();

    var local_sum: f32 = 0.0;
    if (valid && !bad) {
        var a: u32 = lid;
        loop {
            if (a >= params.axis_len) {
                break;
            }
            local_sum = local_sum + safe_shifted_exp(src[base + a * params.inner], max_v);
            if (params.axis_len - a <= 256u) {
                break;
            }
            a = a + 256u;
        }
    }
    shared_f[lid] = local_sum;
    workgroupBarrier();

    s = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid < s) {
            shared_f[lid] = shared_f[lid] + shared_f[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let total_sum = shared_f[0u];

    if (valid) {
        let qnan = quiet_nan_f32();
        var a: u32 = lid;
        loop {
            if (a >= params.axis_len) {
                break;
            }
            let idx = base + a * params.inner;
            if (bad || !is_finite_f32(total_sum) || total_sum <= 0.0) {
                dst[idx] = qnan;
            } else {
                let e = safe_shifted_exp(src[idx], max_v);
                dst[idx] = canon_zero_f32(e / total_sum);
            }
            if (params.axis_len - a <= 256u) {
                break;
            }
            a = a + 256u;
        }
    }
}
"#;

/// Elementwise addition of two identically sized `f32` tensors.
pub const TENSOR_ADD_WGSL: &str = r#"
struct AddParams {
    total: u32,
    base_idx: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: AddParams;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn tensor_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.total - params.base_idx) {
        return;
    }
    let idx = params.base_idx + gid.x;
    dst[idx] = a[idx] + b[idx];
}
"#;

/// Strided slice copy used to concatenate an arbitrary number of tensors along
/// any axis (`dst[o * out_block + dst_offset + k] = src[o * src_span + k]`).
pub const TENSOR_CONCAT_WGSL: &str = r#"
struct ConcatParams {
    total_src: u32,
    src_span: u32,
    out_block: u32,
    dst_offset: u32,
    base_idx: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> params: ConcatParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn tensor_concat(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.total_src - params.base_idx) {
        return;
    }
    let idx = params.base_idx + gid.x;
    let o = idx / params.src_span;
    let k = idx % params.src_span;
    dst[o * params.out_block + params.dst_offset + k] = src[idx];
}
"#;

/// Batched cosine similarity / dot product between `queries [Q, D]` and
/// row-major `matrix [R, D]` producing `[Q, R]`, staging 256-element query
/// tiles in `var<workgroup>` (`1,024 B`).
///
/// - `normalize == 0`: raw dot product (propagating `NaN` and `0 * ±Inf` as
///   quiet `NaN`).
/// - `normalize != 0`: overflow/underflow-safe max-abs-scaled L2-normalized
///   cosine similarity clamped to `[-1.0, 1.0]`; any non-finite element or
///   zero-norm query/row yields quiet `NaN`.
pub const TENSOR_COSINE_SIMILARITY_WGSL: &str = r#"
struct CosineParams {
    num_queries: u32,
    rows: u32,
    dim: u32,
    normalize: u32,
    base_row: u32,
    base_query: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: CosineParams;
@group(0) @binding(1) var<storage, read> queries: array<f32>;
@group(0) @binding(2) var<storage, read> matrix: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

var<workgroup> shared_q: array<f32, 256>;

fn is_nan_bits(bits: u32) -> bool {
    return (bits & 0x7fffffffu) > 0x7f800000u;
}

fn is_inf_bits(bits: u32) -> bool {
    return (bits & 0x7fffffffu) == 0x7f800000u;
}

fn is_finite_bits(bits: u32) -> bool {
    return (bits & 0x7f800000u) != 0x7f800000u;
}

fn is_zero_bits(bits: u32) -> bool {
    return (bits & 0x7fffffffu) == 0u;
}

fn canon_zero_f32(x: f32) -> f32 {
    if (bitcast<u32>(x) == 0x80000000u) {
        return 0.0;
    }
    return x;
}

fn quiet_nan_f32() -> f32 {
    var bits: u32 = 0x7fc00000u;
    return bitcast<f32>(bits);
}

@compute @workgroup_size(256, 1, 1)
fn tensor_cosine_similarity(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let valid_q = wid.y < (params.num_queries - params.base_query);
    let q_idx = params.base_query + wid.y;
    let row_off = wid.x * 256u + lid;
    let valid_r = row_off < (params.rows - params.base_row);
    let row = params.base_row + row_off;
    let valid = valid_q && valid_r;

    let q_base = q_idx * params.dim;
    let r_base = row * params.dim;

    var num_tiles: u32 = 0u;
    if (params.dim > 0u) {
        num_tiles = (params.dim - 1u) / 256u + 1u;
    }

    if (params.normalize == 0u) {
        var dot: f32 = 0.0;
        var saw_nan: bool = false;
        for (var ti: u32 = 0u; ti < num_tiles; ti = ti + 1u) {
            let k0 = ti * 256u;
            let tile_k = min(256u, params.dim - k0);
            if (valid_q && lid < tile_k) {
                shared_q[lid] = queries[q_base + k0 + lid];
            } else {
                shared_q[lid] = 0.0;
            }
            workgroupBarrier();

            if (valid) {
                for (var t: u32 = 0u; t < tile_k; t = t + 1u) {
                    let qv = shared_q[t];
                    let cv = matrix[r_base + k0 + t];
                    let qb = bitcast<u32>(qv);
                    let cb = bitcast<u32>(cv);
                    if (is_nan_bits(qb)
                        || is_nan_bits(cb)
                        || (is_inf_bits(qb) && is_zero_bits(cb))
                        || (is_inf_bits(cb) && is_zero_bits(qb)))
                    {
                        saw_nan = true;
                    }
                    dot = dot + qv * cv;
                }
            }
            workgroupBarrier();
        }
        if (valid) {
            let out_idx = q_idx * params.rows + row;
            if (saw_nan || is_nan_bits(bitcast<u32>(dot))) {
                dst[out_idx] = quiet_nan_f32();
            } else {
                dst[out_idx] = dot;
            }
        }
    } else {
        var q_max: f32 = 0.0;
        var c_max: f32 = 0.0;
        var bad: bool = false;
        for (var ti: u32 = 0u; ti < num_tiles; ti = ti + 1u) {
            let k0 = ti * 256u;
            let tile_k = min(256u, params.dim - k0);
            if (valid_q && lid < tile_k) {
                shared_q[lid] = queries[q_base + k0 + lid];
            } else {
                shared_q[lid] = 0.0;
            }
            workgroupBarrier();

            if (valid && !bad) {
                for (var t: u32 = 0u; t < tile_k; t = t + 1u) {
                    let qv = shared_q[t];
                    let cv = matrix[r_base + k0 + t];
                    if (!is_finite_bits(bitcast<u32>(qv)) || !is_finite_bits(bitcast<u32>(cv))) {
                        bad = true;
                        break;
                    }
                    let aq = abs(qv);
                    let ac = abs(cv);
                    if (aq > q_max) {
                        q_max = aq;
                    }
                    if (ac > c_max) {
                        c_max = ac;
                    }
                }
            }
            workgroupBarrier();
        }

        let can_norm = valid && !bad && (q_max > 0.0) && (c_max > 0.0);
        var dot: f32 = 0.0;
        var q_ssq: f32 = 0.0;
        var c_ssq: f32 = 0.0;
        for (var ti: u32 = 0u; ti < num_tiles; ti = ti + 1u) {
            let k0 = ti * 256u;
            let tile_k = min(256u, params.dim - k0);
            if (valid_q && lid < tile_k) {
                shared_q[lid] = queries[q_base + k0 + lid];
            } else {
                shared_q[lid] = 0.0;
            }
            workgroupBarrier();

            if (can_norm) {
                for (var t: u32 = 0u; t < tile_k; t = t + 1u) {
                    let sq = shared_q[t] / q_max;
                    let sc = matrix[r_base + k0 + t] / c_max;
                    dot = dot + sq * sc;
                    q_ssq = q_ssq + sq * sq;
                    c_ssq = c_ssq + sc * sc;
                }
            }
            workgroupBarrier();
        }

        if (valid) {
            let out_idx = q_idx * params.rows + row;
            if (!can_norm || q_ssq <= 0.0 || c_ssq <= 0.0) {
                dst[out_idx] = quiet_nan_f32();
            } else {
                let denom = sqrt(q_ssq) * sqrt(c_ssq);
                let raw = dot / denom;
                if (!is_finite_bits(bitcast<u32>(raw))) {
                    dst[out_idx] = quiet_nan_f32();
                } else {
                    dst[out_idx] = canon_zero_f32(clamp(raw, -1.0, 1.0));
                }
            }
        }
    }
}
"#;

/// Inverse-affine warp from interleaved `RGB_F32` (`src_channels = 3`) or
/// `RGBA_F32` (`src_channels = 4`) into planar normalized `NCHW`
/// `[1, 3, out_h, out_w]` (`0 B` shared memory; 2D workgroup is specialized
/// from [`GpuTuning`]).
///
/// Supports bilinear and nearest-neighbor filtering, `Clamp` / `Zero` (with
/// `fill_rgb`) / `Reflect` (reflect-101) borders, optional `R`/`B` channel swap
/// prior to `(c - mean) / std`, and split high/low affine coefficients for
/// sub-pixel accuracy on large source images. Non-finite samples are sanitized
/// to `0.0`.
pub const TENSOR_WARP_RGB_TO_NCHW_WGSL: &str = r#"
struct WarpParams {
    src_w: u32,
    src_h: u32,
    src_channels: u32,
    out_w: u32,
    out_h: u32,
    filter_mode: u32,
    border_mode: u32,
    swap_rb: u32,
    ox: u32,
    oy: u32,
    tx_i: i32,
    ty_i: i32,
    a_hi: f32,
    a_lo: f32,
    b_hi: f32,
    b_lo: f32,
    c_hi: f32,
    c_lo: f32,
    d_hi: f32,
    d_lo: f32,
    tx_f: f32,
    ty_f: f32,
    mean_0: f32,
    mean_1: f32,
    mean_2: f32,
    inv_std_0: f32,
    inv_std_1: f32,
    inv_std_2: f32,
    fill_0: f32,
    fill_1: f32,
    fill_2: f32,
    pad0: u32,
}

struct SplitCoord {
    idx: i32,
    frac: f32,
    valid: bool,
}

@group(0) @binding(0) var<uniform> params: WarpParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_f32(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    if ((bits & 0x7f800000u) == 0x7f800000u || bits == 0x80000000u) {
        return 0.0;
    }
    return x;
}

fn eval_axis(
    m0_hi: f32,
    m0_lo: f32,
    m1_hi: f32,
    m1_lo: f32,
    t_i: i32,
    t_f: f32,
    xf: f32,
    yf: f32,
) -> SplitCoord {
    let limit = 268435456.0;
    let ax = m0_hi * xf;
    let by = m1_hi * yf;
    if (!is_finite_f32(ax) || !is_finite_f32(by) || !is_finite_f32(t_f)) {
        return SplitCoord(0, 0.0, false);
    }
    if (abs(ax) > limit || abs(by) > limit || abs(t_f) > limit) {
        let approx = (ax + by) + (f32(t_i) + t_f);
        if (!is_finite_f32(approx)) {
            return SplitCoord(0, 0.0, false);
        }
        let clamped = clamp(approx, -limit, limit);
        let fl = floor(clamped);
        return SplitCoord(i32(fl), clamped - fl, true);
    }
    let fl_a = floor(ax);
    let fl_b = floor(by);
    let rem = (ax - fl_a) + (by - fl_b) + (m0_lo * xf + m1_lo * yf + t_f);
    if (!is_finite_f32(rem)) {
        return SplitCoord(0, 0.0, false);
    }
    let fl_r = floor(rem);
    let idx = t_i + i32(fl_a) + i32(fl_b) + i32(fl_r);
    return SplitCoord(idx, rem - fl_r, true);
}

fn resolve_border(i: i32, len_u: u32, mode: u32) -> i32 {
    let len = i32(len_u);
    if (i >= 0 && i < len) {
        return i;
    }
    if (mode == 1u) {
        return -1;
    }
    if (mode == 0u) {
        if (i < 0) {
            return 0;
        }
        return len - 1;
    }
    if (len <= 1) {
        return 0;
    }
    let two_p = 2 * (len - 1);
    var idx = i % two_p;
    if (idx < 0) {
        idx = idx + two_p;
    }
    if (idx >= len) {
        idx = two_p - idx;
    }
    return idx;
}

fn fetch_rgb(ix: i32, iy: i32, fill: vec3<f32>) -> vec3<f32> {
    let cx = resolve_border(ix, params.src_w, params.border_mode);
    let cy = resolve_border(iy, params.src_h, params.border_mode);
    if (cx < 0 || cy < 0) {
        return fill;
    }
    let base = (u32(cy) * params.src_w + u32(cx)) * params.src_channels;
    return vec3<f32>(
        sanitize_f32(src[base]),
        sanitize_f32(src[base + 1u]),
        sanitize_f32(src[base + 2u]),
    );
}

@compute @workgroup_size(16, 16, 1)
fn tensor_warp_rgb_to_nchw(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w - params.ox || gid.y >= params.out_h - params.oy) {
        return;
    }
    let dx = params.ox + gid.x;
    let dy = params.oy + gid.y;

    let fill = vec3<f32>(params.fill_0, params.fill_1, params.fill_2);
    let xf = f32(dx);
    let yf = f32(dy);
    let sx = eval_axis(
        params.a_hi, params.a_lo, params.b_hi, params.b_lo,
        params.tx_i, params.tx_f, xf, yf,
    );
    let sy = eval_axis(
        params.c_hi, params.c_lo, params.d_hi, params.d_lo,
        params.ty_i, params.ty_f, xf, yf,
    );

    var rgb = fill;
    if (sx.valid && sy.valid) {
        if (params.filter_mode == 1u) {
            // Nearest-neighbor (round half up).
            let nx = sx.idx + select(0, 1, sx.frac >= 0.5);
            let ny = sy.idx + select(0, 1, sy.frac >= 0.5);
            rgb = fetch_rgb(nx, ny, fill);
        } else {
            let tx = sx.frac;
            let ty = sy.frac;
            let omx = 1.0 - tx;
            let omy = 1.0 - ty;
            let p00 = fetch_rgb(sx.idx, sy.idx, fill);
            let p10 = fetch_rgb(sx.idx + 1, sy.idx, fill);
            let p01 = fetch_rgb(sx.idx, sy.idx + 1, fill);
            let p11 = fetch_rgb(sx.idx + 1, sy.idx + 1, fill);
            let w00 = omx * omy;
            let w10 = tx * omy;
            let w01 = omx * ty;
            let w11 = tx * ty;
            rgb = vec3<f32>(
                sanitize_f32((p00.x * w00 + p10.x * w10) + (p01.x * w01 + p11.x * w11)),
                sanitize_f32((p00.y * w00 + p10.y * w10) + (p01.y * w01 + p11.y * w11)),
                sanitize_f32((p00.z * w00 + p10.z * w10) + (p01.z * w01 + p11.z * w11)),
            );
        }
    }

    var c0 = rgb.x;
    let c1 = rgb.y;
    var c2 = rgb.z;
    if (params.swap_rb != 0u) {
        c0 = rgb.z;
        c2 = rgb.x;
    }

    let plane = params.out_w * params.out_h;
    let di = dy * params.out_w + dx;
    dst[di] = sanitize_f32((c0 - params.mean_0) * params.inv_std_0);
    dst[plane + di] = sanitize_f32((c1 - params.mean_1) * params.inv_std_1);
    dst[2u * plane + di] = sanitize_f32((c2 - params.mean_2) * params.inv_std_2);
}
"#;

/// Maximum `table_rows` (`2^24 = 16,777,216`) accepted by
/// [`GpuTensorDispatch::EmbeddingLookup`] so every valid row index in
/// `0..table_rows` is an exact IEEE-754 `f32` integer.
pub const TENSOR_MAX_EXACT_F32_INDEX: u32 = 1 << 24;

/// Indexed 2D row gather (`indices[i] -> table[idx, :]`) with optional fused
/// positional row addition (`pos_table[i % seq_len, :]`) and bit-exact
/// IEEE-754 integer validation.
///
/// Any negative (other than `-0.0`), fractional, subnormal, non-finite,
/// `>= 2^24`, or `>= table_rows` index writes quiet `NaN` to `dst` (never
/// reading `table` out of bounds) and sets `status[0]` atomically so
/// [`GpuTensorSession::finish_and_read`] fails closed.
pub const TENSOR_EMBEDDING_LOOKUP_WGSL: &str = r#"
struct EmbeddingLookupParams {
    total_out: u32,
    table_rows: u32,
    row_dim: u32,
    seq_len: u32,
    has_pos: u32,
    base_idx: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: EmbeddingLookupParams;
@group(0) @binding(1) var<storage, read> indices: array<f32>;
@group(0) @binding(2) var<storage, read> table: array<f32>;
@group(0) @binding(3) var<storage, read> pos_table: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;
@group(0) @binding(5) var<storage, read_write> status: array<atomic<u32>>;

fn quiet_nan_f32() -> f32 {
    var bits: u32 = 0x7fc00000u;
    return bitcast<f32>(bits);
}

// Pure IEEE-754 bit-exact decode of an integer in [0, table_rows), immune to
// fast-math optimizations. Returns 0xffffffffu on any invalid/OOB value.
fn decode_exact_index(raw: f32, table_rows: u32) -> u32 {
    let bits = bitcast<u32>(raw);
    var idx: u32 = 0u;
    if (bits == 0u || bits == 0x80000000u) {
        idx = 0u;
    } else if ((bits & 0x80000000u) != 0u) {
        return 0xffffffffu;
    } else {
        let exp_bits = bits >> 23u;
        if (exp_bits < 127u || exp_bits > 150u) {
            return 0xffffffffu;
        }
        let shift = 150u - exp_bits;
        let frac_mask = (1u << shift) - 1u;
        let mant = bits & 0x007fffffu;
        if ((mant & frac_mask) != 0u) {
            return 0xffffffffu;
        }
        idx = (0x00800000u | mant) >> shift;
    }
    if (idx >= table_rows) {
        return 0xffffffffu;
    }
    return idx;
}

@compute @workgroup_size(256, 1, 1)
fn tensor_embedding_lookup(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= (params.total_out - params.base_idx)) {
        return;
    }
    let out_idx = params.base_idx + gid.x;
    let item = out_idx / params.row_dim;
    let d = out_idx % params.row_dim;
    let row = decode_exact_index(indices[item], params.table_rows);
    if (row == 0xffffffffu) {
        if (d == 0u) {
            atomicStore(&status[0u], 0x3f800000u);
        }
        dst[out_idx] = quiet_nan_f32();
        return;
    }
    var val = table[row * params.row_dim + d];
    if (params.has_pos != 0u) {
        let pos = item % params.seq_len;
        val = val + pos_table[pos * params.row_dim + d];
    }
    dst[out_idx] = val;
}
"#;

/// Single- or multi-head scaled dot-product attention
/// `softmax(Q @ K^T * scale + mask) @ V` (one 256-thread workgroup per
/// `(batch, head, query)` row, `2,048 B` `var<workgroup>`, zero `O(L^2)`
/// global scratch buffer).
///
/// Supports both packed `[B, L, H * D]` (`flags & 2 == 0`) and head-major
/// `[B, H, L, D]` (`flags & 2 != 0`) layouts, optional causal masking
/// (`flags & 1 != 0`, skipping `ki > qi` without reading masked `K`/`V`),
/// arbitrary `Lk` (register-cached single-pass `Q·K` when `active_k <= 256`,
/// 256-key tiled recomputation when `active_k > 256`), and arbitrary `Dk`/`Dv`
/// including non-powers-of-two and `Dv > 256`.
pub const TENSOR_SCALED_DOT_PRODUCT_ATTENTION_WGSL: &str = r#"
struct AttentionParams {
    total_rows: u32,
    base_row: u32,
    num_heads: u32,
    lq: u32,
    lk: u32,
    dk: u32,
    dv: u32,
    flags: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> params: AttentionParams;
@group(0) @binding(1) var<storage, read> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> k_buf: array<f32>;
@group(0) @binding(3) var<storage, read> v_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

var<workgroup> shared_f: array<f32, 256>;
var<workgroup> shared_u: array<u32, 256>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn is_nan_bits(bits: u32) -> bool {
    return (bits & 0x7fffffffu) > 0x7f800000u;
}

fn is_inf_bits(bits: u32) -> bool {
    return (bits & 0x7fffffffu) == 0x7f800000u;
}

fn canon_zero_f32(x: f32) -> f32 {
    if (bitcast<u32>(x) == 0x80000000u) {
        return 0.0;
    }
    return x;
}

fn quiet_nan_f32() -> f32 {
    var bits: u32 = 0x7fc00000u;
    return bitcast<f32>(bits);
}

fn safe_shifted_exp(v: f32, max_v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    if (bits == 0xff800000u) {
        return 0.0;
    }
    let diff = v - max_v;
    if (!is_finite_f32(diff) || diff < -104.0) {
        return 0.0;
    }
    return exp(diff);
}

fn dot_qk_scaled(q_base: u32, k_base: u32, dk: u32, scale: f32) -> f32 {
    var acc: f32 = 0.0;
    var saw_nan: bool = false;
    var saw_pos_inf: bool = false;
    var saw_neg_inf: bool = false;
    var i: u32 = 0u;
    loop {
        if (i >= dk) {
            break;
        }
        let qv = q_buf[q_base + i];
        let kv = k_buf[k_base + i];
        let qb = bitcast<u32>(qv);
        let kb = bitcast<u32>(kv);
        if ((qb & 0x7f800000u) != 0x7f800000u && (kb & 0x7f800000u) != 0x7f800000u) {
            acc = acc + qv * kv;
        } else {
            let q_zero = (qb & 0x7fffffffu) == 0u;
            let k_zero = (kb & 0x7fffffffu) == 0u;
            if (is_nan_bits(qb) || is_nan_bits(kb) || (is_inf_bits(qb) && k_zero) || (is_inf_bits(kb) && q_zero)) {
                saw_nan = true;
            } else if (((qb ^ kb) & 0x80000000u) != 0u) {
                saw_neg_inf = true;
            } else {
                saw_pos_inf = true;
            }
        }
        i = i + 1u;
    }
    let ab = bitcast<u32>(acc);
    if (is_nan_bits(ab)) {
        saw_nan = true;
    } else if (ab == 0x7f800000u) {
        saw_pos_inf = true;
    } else if (ab == 0xff800000u) {
        saw_neg_inf = true;
    }
    if (saw_nan || (saw_pos_inf && saw_neg_inf)) {
        return quiet_nan_f32();
    }
    if (saw_pos_inf) {
        var bits: u32 = 0x7f800000u;
        return bitcast<f32>(bits);
    }
    if (saw_neg_inf) {
        var bits: u32 = 0xff800000u;
        return bitcast<f32>(bits);
    }
    return acc * scale;
}

fn accum_weighted_v(acc: f32, w: f32, vv: f32, qnan: f32) -> f32 {
    let ab = bitcast<u32>(acc);
    let vb = bitcast<u32>(vv);
    if ((ab & 0x7f800000u) != 0x7f800000u && (vb & 0x7f800000u) != 0x7f800000u) {
        return acc + w * vv;
    }
    if (is_nan_bits(ab) || is_nan_bits(vb)) {
        return qnan;
    }
    if (is_inf_bits(vb)) {
        if ((bitcast<u32>(w) & 0x7fffffffu) == 0u) {
            return qnan;
        }
        if (is_inf_bits(ab) && ab != vb) {
            return qnan;
        }
        return vv;
    }
    return acc;
}

@compute @workgroup_size(256, 1, 1)
fn tensor_scaled_dot_product_attention(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let valid = wid.x < (params.total_rows - params.base_row);
    let causal = (params.flags & 1u) != 0u;
    let head_major = (params.flags & 2u) != 0u;

    var q_base: u32 = 0u;
    var k_base: u32 = 0u;
    var v_base: u32 = 0u;
    var o_base: u32 = 0u;
    var k_seq_stride: u32 = 0u;
    var v_seq_stride: u32 = 0u;
    var active_k: u32 = 0u;

    if (valid) {
        let row = params.base_row + wid.x;
        var qi: u32 = 0u;
        if (head_major) {
            qi = row % params.lq;
            let bh = row / params.lq;
            q_base = row * params.dk;
            k_base = bh * (params.lk * params.dk);
            v_base = bh * (params.lk * params.dv);
            k_seq_stride = params.dk;
            v_seq_stride = params.dv;
        } else {
            let h = row % params.num_heads;
            let bq = row / params.num_heads;
            qi = bq % params.lq;
            let b = bq / params.lq;
            k_seq_stride = params.num_heads * params.dk;
            v_seq_stride = params.num_heads * params.dv;
            q_base = bq * k_seq_stride + h * params.dk;
            k_base = b * (params.lk * k_seq_stride) + h * params.dk;
            v_base = b * (params.lk * v_seq_stride) + h * params.dv;
        }
        o_base = row * params.dv;
        if (causal) {
            active_k = min(qi, params.lk - 1u) + 1u;
        } else {
            active_k = params.lk;
        }
    }

    let single_tile = active_k <= 256u;
    var cached_score: f32 = 0.0;

    // Pass 1: row-wise max score (flag bits: 1u = has_finite, 2u = saw_nan_or_pos_inf).
    var local_max: f32 = 0.0;
    var local_flags: u32 = 0u;
    if (valid) {
        var ki: u32 = lid;
        loop {
            if (ki >= active_k) {
                break;
            }
            let sc = dot_qk_scaled(q_base, k_base + ki * k_seq_stride, params.dk, params.scale);
            if (ki == lid) {
                cached_score = sc;
            }
            let bits = bitcast<u32>(sc);
            if ((bits & 0x7f800000u) == 0x7f800000u) {
                if (bits != 0xff800000u) {
                    local_flags = local_flags | 2u;
                }
            } else {
                if ((local_flags & 1u) == 0u || sc > local_max) {
                    local_max = sc;
                }
                local_flags = local_flags | 1u;
            }
            if (active_k - ki <= 256u) {
                break;
            }
            ki = ki + 256u;
        }
    }
    shared_f[lid] = local_max;
    shared_u[lid] = local_flags;
    workgroupBarrier();

    var s: u32 = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid < s) {
            let fa = shared_u[lid];
            let fb = shared_u[lid + s];
            if ((fb & 1u) != 0u) {
                let vb = shared_f[lid + s];
                if ((fa & 1u) == 0u || vb > shared_f[lid]) {
                    shared_f[lid] = vb;
                }
            }
            shared_u[lid] = fa | fb;
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    let max_v = shared_f[0u];
    let flags = shared_u[0u];
    let bad = ((flags & 2u) != 0u) || ((flags & 1u) == 0u);
    workgroupBarrier();

    // Pass 2: sum of max-shifted exponentials.
    var local_sum: f32 = 0.0;
    if (valid && !bad) {
        if (single_tile) {
            if (lid < active_k) {
                local_sum = safe_shifted_exp(cached_score, max_v);
            }
        } else {
            var ki: u32 = lid;
            loop {
                if (ki >= active_k) {
                    break;
                }
                var sc: f32 = cached_score;
                if (ki != lid) {
                    sc = dot_qk_scaled(q_base, k_base + ki * k_seq_stride, params.dk, params.scale);
                }
                local_sum = local_sum + safe_shifted_exp(sc, max_v);
                if (active_k - ki <= 256u) {
                    break;
                }
                ki = ki + 256u;
            }
        }
    }
    shared_f[lid] = local_sum;
    workgroupBarrier();

    s = 128u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid < s) {
            shared_f[lid] = shared_f[lid] + shared_f[lid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let total_sum = shared_f[0u];
    let bad_row = bad || !is_finite_f32(total_sum) || total_sum <= 0.0;
    workgroupBarrier();

    // Pass 3: tiled weighted sum over V (loop bound `active_k` is workgroup-uniform).
    let qnan = quiet_nan_f32();
    let dv_in_reg = params.dv <= 256u;
    var reg_acc: f32 = 0.0;
    var k0: u32 = 0u;
    loop {
        if (k0 >= active_k) {
            break;
        }
        let tile_len = min(256u, active_k - k0);
        let is_last = (active_k - k0) <= 256u;
        var w_val: f32 = 0.0;
        if (valid && !bad_row && lid < tile_len) {
            var sc: f32 = cached_score;
            if (k0 != 0u) {
                sc = dot_qk_scaled(q_base, k_base + (k0 + lid) * k_seq_stride, params.dk, params.scale);
            }
            w_val = safe_shifted_exp(sc, max_v) / total_sum;
        }
        shared_f[lid] = w_val;
        workgroupBarrier();

        if (valid && !bad_row) {
            if (dv_in_reg) {
                if (lid < params.dv) {
                    var t: u32 = 0u;
                    loop {
                        if (t >= tile_len) {
                            break;
                        }
                        let vv = v_buf[v_base + (k0 + t) * v_seq_stride + lid];
                        reg_acc = accum_weighted_v(reg_acc, shared_f[t], vv, qnan);
                        t = t + 1u;
                    }
                }
            } else {
                var d: u32 = lid;
                loop {
                    if (d >= params.dv) {
                        break;
                    }
                    var acc: f32 = 0.0;
                    if (k0 != 0u) {
                        acc = dst[o_base + d];
                    }
                    var t: u32 = 0u;
                    loop {
                        if (t >= tile_len) {
                            break;
                        }
                        let vv = v_buf[v_base + (k0 + t) * v_seq_stride + d];
                        acc = accum_weighted_v(acc, shared_f[t], vv, qnan);
                        t = t + 1u;
                    }
                    if (is_last) {
                        dst[o_base + d] = canon_zero_f32(acc);
                    } else {
                        dst[o_base + d] = acc;
                    }
                    if (params.dv - d <= 256u) {
                        break;
                    }
                    d = d + 256u;
                }
            }
        }
        workgroupBarrier();
        if (is_last) {
            break;
        }
        k0 = k0 + 256u;
    }

    if (valid) {
        if (bad_row) {
            var d: u32 = lid;
            loop {
                if (d >= params.dv) {
                    break;
                }
                dst[o_base + d] = qnan;
                if (params.dv - d <= 256u) {
                    break;
                }
                d = d + 256u;
            }
        } else if (dv_in_reg && lid < params.dv) {
            dst[o_base + lid] = canon_zero_f32(reg_acc);
        }
    }
}
"#;

/// All 16 static generic tensor/linear-algebra/warp WGSL compute shaders.
pub const ALL_TENSOR_SHADERS: &[ShaderDescriptor] = &[
    ShaderDescriptor {
        name: "tensor_conv2d",
        entry_point: "tensor_conv2d",
        source: TENSOR_CONV2D_WGSL,
        workgroup_size: [TENSOR_TILE_EDGE, TENSOR_TILE_EDGE, 1],
    },
    ShaderDescriptor {
        name: "tensor_depthwise_conv2d",
        entry_point: "tensor_depthwise_conv2d",
        source: TENSOR_DEPTHWISE_CONV2D_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "tensor_matmul",
        entry_point: "tensor_matmul",
        source: TENSOR_MATMUL_WGSL,
        workgroup_size: [TENSOR_TILE_EDGE, TENSOR_TILE_EDGE, 1],
    },
    ShaderDescriptor {
        name: "tensor_folded_batch_norm",
        entry_point: "tensor_folded_batch_norm",
        source: TENSOR_FOLDED_BATCH_NORM_WGSL,
        workgroup_size: [TENSOR_WORKGROUP_1D, 1, 1],
    },
    ShaderDescriptor {
        name: "tensor_layer_norm",
        entry_point: "tensor_layer_norm",
        source: TENSOR_LAYER_NORM_WGSL,
        workgroup_size: [TENSOR_WORKGROUP_1D, 1, 1],
    },
    ShaderDescriptor {
        name: "tensor_activation",
        entry_point: "tensor_activation",
        source: TENSOR_ACTIVATION_WGSL,
        workgroup_size: [TENSOR_WORKGROUP_1D, 1, 1],
    },
    ShaderDescriptor {
        name: "tensor_max_pool2d",
        entry_point: "tensor_max_pool2d",
        source: TENSOR_MAX_POOL2D_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "tensor_upsample_nearest_2x",
        entry_point: "tensor_upsample_nearest_2x",
        source: TENSOR_UPSAMPLE_NEAREST_2X_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "tensor_global_avg_pool",
        entry_point: "tensor_global_avg_pool",
        source: TENSOR_GLOBAL_AVG_POOL_WGSL,
        workgroup_size: [TENSOR_WORKGROUP_1D, 1, 1],
    },
    ShaderDescriptor {
        name: "tensor_softmax",
        entry_point: "tensor_softmax",
        source: TENSOR_SOFTMAX_WGSL,
        workgroup_size: [TENSOR_WORKGROUP_1D, 1, 1],
    },
    ShaderDescriptor {
        name: "tensor_add",
        entry_point: "tensor_add",
        source: TENSOR_ADD_WGSL,
        workgroup_size: [TENSOR_WORKGROUP_1D, 1, 1],
    },
    ShaderDescriptor {
        name: "tensor_concat",
        entry_point: "tensor_concat",
        source: TENSOR_CONCAT_WGSL,
        workgroup_size: [TENSOR_WORKGROUP_1D, 1, 1],
    },
    ShaderDescriptor {
        name: "tensor_cosine_similarity",
        entry_point: "tensor_cosine_similarity",
        source: TENSOR_COSINE_SIMILARITY_WGSL,
        workgroup_size: [TENSOR_WORKGROUP_1D, 1, 1],
    },
    ShaderDescriptor {
        name: "tensor_warp_rgb_to_nchw",
        entry_point: "tensor_warp_rgb_to_nchw",
        source: TENSOR_WARP_RGB_TO_NCHW_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "tensor_embedding_lookup",
        entry_point: "tensor_embedding_lookup",
        source: TENSOR_EMBEDDING_LOOKUP_WGSL,
        workgroup_size: [TENSOR_WORKGROUP_1D, 1, 1],
    },
    ShaderDescriptor {
        name: "tensor_scaled_dot_product_attention",
        entry_point: "tensor_scaled_dot_product_attention",
        source: TENSOR_SCALED_DOT_PRODUCT_ATTENTION_WGSL,
        workgroup_size: [TENSOR_WORKGROUP_1D, 1, 1],
    },
];

/// Validate every shader in [`ALL_TENSOR_SHADERS`] via `naga` under baseline
/// WebGPU capabilities, checking entry points, workgroup sizes, and shared
/// memory bounds (`<= TENSOR_MAX_WORKGROUP_STORAGE_BYTES <= 16,384 B`).
pub fn validate_all_tensor_shaders() -> ImgResult<Vec<ValidatedShader>> {
    let mut out = Vec::with_capacity(ALL_TENSOR_SHADERS.len());
    let cap = TENSOR_MAX_WORKGROUP_STORAGE_BYTES.min(MAX_WORKGROUP_STORAGE_BYTES);
    for desc in ALL_TENSOR_SHADERS {
        let validated = validate_wgsl(desc.name, desc.source)?;
        if validated.entry_points != [desc.entry_point] {
            return Err(ImgError::malformed(
                format!(
                    "tensor shader '{}' expected entry point '{}', got {:?}",
                    desc.name, desc.entry_point, validated.entry_points
                ),
                None,
            ));
        }
        if validated.workgroup_sizes != [desc.workgroup_size] {
            return Err(ImgError::malformed(
                format!(
                    "tensor shader '{}' expected workgroup_size {:?}, got {:?}",
                    desc.name, desc.workgroup_size, validated.workgroup_sizes
                ),
                None,
            ));
        }
        if validated.workgroup_storage_bytes > cap {
            return Err(ImgError::malformed_bounds(
                format!(
                    "tensor shader '{}' workgroup storage exceeds {cap} B limit",
                    desc.name
                ),
                None,
                u64::from(cap),
                u64::from(validated.workgroup_storage_bytes),
            ));
        }
        out.push(validated);
    }
    Ok(out)
}

/// Parameters for grouped `NCHW` 2D convolution (`[N, Cin, H, W]` with weight
/// `[Cout, Cin / groups, Kh, Kw]` and optional bias `[Cout]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuConv2dParams {
    /// Input shape `[batch, cin, in_h, in_w]`.
    pub input_nchw: [usize; 4],
    /// Output channel count (`cout >= 1`, divisible by `groups`).
    pub cout: usize,
    /// Kernel spatial size `[kh, kw]` (each `>= 1`).
    pub kernel: [usize; 2],
    /// Stride `[stride_h, stride_w]` (each `>= 1`).
    pub stride: [usize; 2],
    /// Symmetric zero padding `[pad_h, pad_w]`.
    pub padding: [usize; 2],
    /// Kernel dilation `[dilation_h, dilation_w]` (each `>= 1`).
    pub dilation: [usize; 2],
    /// Convolution group count (`>= 1`, divides both `cin` and `cout`).
    pub groups: usize,
}

/// Parameters for depthwise `NCHW` 2D convolution (`[N, C, H, W]` with weight
/// `[C, 1, Kh, Kw]` and optional bias `[C]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDepthwiseConv2dParams {
    /// Input shape `[batch, channels, in_h, in_w]`.
    pub input_nchw: [usize; 4],
    /// Kernel spatial size `[kh, kw]` (each `>= 1`).
    pub kernel: [usize; 2],
    /// Stride `[stride_h, stride_w]` (each `>= 1`).
    pub stride: [usize; 2],
    /// Symmetric zero padding `[pad_h, pad_w]`.
    pub padding: [usize; 2],
    /// Kernel dilation `[dilation_h, dilation_w]` (each `>= 1`).
    pub dilation: [usize; 2],
}

/// Parameters for batched `16×16` tiled matrix multiplication (`MatMul` and
/// `Linear`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuMatMulParams {
    /// Batch count (`1` for 2D `MatMul` or flattened `Linear`).
    pub batch: usize,
    /// Output rows per batch (`A` has shape `[batch, m, k]`).
    pub m: usize,
    /// Output columns per batch (`dst` has shape `[batch, m, n]`).
    pub n: usize,
    /// Inner contraction dimension.
    pub k: usize,
    /// When `true`, `B` is stored row-major as `[n, k]` (`A @ B^T`); when
    /// `false`, `B` is stored row-major as `[k, n]` (`A @ B`).
    pub transpose_b: bool,
    /// When `true`, a single 2D `B` matrix is broadcast across all `batch`
    /// slices (e.g. `Linear` weights).
    pub broadcast_b: bool,
}

/// Parameters for `NCHW` 2D max pooling (`padding < kernel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuPool2dParams {
    /// Input shape `[batch, channels, in_h, in_w]`.
    pub input_nchw: [usize; 4],
    /// Window size `[kh, kw]` (each `>= 1`).
    pub kernel: [usize; 2],
    /// Stride `[stride_h, stride_w]` (each `>= 1`).
    pub stride: [usize; 2],
    /// Symmetric padding `[pad_h, pad_w]` (each strictly `< kernel`).
    pub padding: [usize; 2],
}

/// Elementwise activation selector for [`GpuTensorDispatch::Activation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuActivation {
    /// `max(0, x)` (`-0.0 -> +0.0`, preserving `NaN`).
    Relu,
    /// `x * sigmoid(x)`.
    Silu,
    /// Hendrycks & Gimpel tanh-approximated GELU.
    Gelu,
}

impl GpuActivation {
    const fn mode_code(self) -> u32 {
        match self {
            Self::Relu => 0,
            Self::Silu => 1,
            Self::Gelu => 2,
        }
    }
}

/// Normalization mode for [`GpuTensorDispatch::CosineSimilarity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuCosineMode {
    /// Raw dot product assuming inputs are already L2-normalized.
    #[default]
    PreNormalized,
    /// Max-abs-scaled L2-normalized cosine similarity clamped to `[-1.0, 1.0]`.
    /// Non-finite or zero-norm vectors emit quiet `NaN`.
    Normalize,
}

/// Parameters for batched cosine similarity (`[num_queries, dim]` ×
/// `[rows, dim]` -> `[num_queries, rows]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuCosineParams {
    /// Number of query rows.
    pub num_queries: usize,
    /// Number of candidate matrix rows.
    pub rows: usize,
    /// Vector length along each row.
    pub dim: usize,
    /// Dot-product vs L2-normalized cosine mode.
    pub mode: GpuCosineMode,
}

/// Sampling filter for [`GpuTensorDispatch::WarpRgbToNchw`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuWarpFilter {
    /// Bilinear 4-tap interpolation.
    #[default]
    Bilinear,
    /// Nearest-neighbor (round half up).
    Nearest,
}

/// Parameters for inverse-affine interleaved RGB/RGBA warp + normalization to
/// planar `NCHW` `[1, 3, out_h, out_w]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuWarpRgbToNchwParams {
    /// Source width in pixels (`1..=2^27`).
    pub src_width: u32,
    /// Source height in pixels (`1..=2^27`).
    pub src_height: u32,
    /// Source interleaved channels per pixel (`3` for RGB or `4` for RGBA).
    pub src_channels: u32,
    /// Destination width in pixels (`1..=2^27`).
    pub out_width: u32,
    /// Destination height in pixels (`1..=2^27`).
    pub out_height: u32,
    /// Inverse (`dst -> src`) `2×3` affine matrix `[a, b, tx, c, d, ty]` where
    /// `sx = a * dx + b * dy + tx` and `sy = c * dx + d * dy + ty`.
    pub inv_affine: [f64; 6],
    /// Sampling filter (`Bilinear` or `Nearest`).
    pub filter: GpuWarpFilter,
    /// Out-of-bounds border handling (`Clamp`, `Zero`, or `Reflect`).
    pub border: BorderMode,
    /// Fill RGB used when `border == BorderMode::Zero` and a sample is OOB.
    pub fill_rgb: [f32; 3],
    /// Swap channels `0` and `2` (RGB <-> BGR) prior to `(c - mean) / std`.
    pub swap_rb: bool,
    /// Per-output-channel mean subtracted before dividing by `std`.
    pub mean: [f32; 3],
    /// Per-output-channel strictly positive finite standard deviation.
    pub std: [f32; 3],
}

impl GpuWarpRgbToNchwParams {
    /// Validate dimensions, channel count, and finiteness of affine/fill/norm
    /// parameters.
    pub fn validate(&self) -> ImgResult<()> {
        for (label, d) in [
            ("src_width", self.src_width),
            ("src_height", self.src_height),
            ("out_width", self.out_width),
            ("out_height", self.out_height),
        ] {
            if d == 0 || d > MAX_WARP_DIM {
                return Err(ImgError::malformed_bounds(
                    format!("WarpRgbToNchw {label} must be in 1..={MAX_WARP_DIM}"),
                    None,
                    u64::from(MAX_WARP_DIM),
                    u64::from(d),
                ));
            }
        }
        if self.src_channels != 3 && self.src_channels != 4 {
            return Err(ImgError::malformed(
                format!(
                    "WarpRgbToNchw src_channels must be 3 or 4, got {}",
                    self.src_channels
                ),
                None,
            ));
        }
        for (i, &v) in self.inv_affine.iter().enumerate() {
            if !v.is_finite() {
                return Err(ImgError::malformed(
                    format!("WarpRgbToNchw inv_affine[{i}] must be finite, got {v}"),
                    None,
                ));
            }
        }
        for c in 0..3 {
            if !self.fill_rgb[c].is_finite() {
                return Err(ImgError::malformed(
                    format!("WarpRgbToNchw fill_rgb[{c}] must be finite"),
                    None,
                ));
            }
            if !self.mean[c].is_finite() {
                return Err(ImgError::malformed(
                    format!("WarpRgbToNchw mean[{c}] must be finite"),
                    None,
                ));
            }
            if !self.std[c].is_finite() || self.std[c] <= 0.0 || !(1.0 / self.std[c]).is_finite() {
                return Err(ImgError::malformed(
                    format!(
                        "WarpRgbToNchw std[{c}] must be finite, > 0, with finite reciprocal, got {}",
                        self.std[c]
                    ),
                    None,
                ));
            }
        }
        Ok(())
    }
}

/// Parameters for [`GpuTensorDispatch::EmbeddingLookup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuEmbeddingLookupParams {
    /// Total number of indices to gather (must be a multiple of `seq_len` when
    /// `num_indices > 0`).
    pub num_indices: usize,
    /// Trailing sequence-axis length used to index optional `pos_table`
    /// (`pos = item % seq_len`).
    pub seq_len: usize,
    /// Number of rows in `table` (`1..=TENSOR_MAX_EXACT_F32_INDEX`).
    pub table_rows: usize,
    /// Number of columns per row in `table` (and optional `pos_table`, `>= 1`).
    pub row_dim: usize,
    /// Number of rows in `pos_table` when supplied (`>= seq_len` and `>= 1`).
    pub pos_rows: Option<usize>,
}

/// Parameters for [`GpuTensorDispatch::ScaledDotProductAttention`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuAttentionParams {
    /// Batch dimension `B`.
    pub batch: usize,
    /// Number of attention heads `H` (`>= 1`).
    pub num_heads: usize,
    /// Query sequence length `Lq`.
    pub seq_q: usize,
    /// Key/value sequence length `Lk` (must be `>= 1` whenever `seq_q > 0`).
    pub seq_k: usize,
    /// Per-head query/key dimension `Dk` (`>= 1`).
    pub head_dim_k: usize,
    /// Per-head value/output dimension `Dv` (`>= 1`).
    pub head_dim_v: usize,
    /// Mask out key positions `ki > qi` when `true`.
    pub causal: bool,
    /// Layout selector: `false` for packed `[B, L, H * D]`, `true` for
    /// head-major `[B, H, L, D]`.
    pub head_major: bool,
    /// Optional explicit finite strictly positive scale (`None` uses
    /// `1.0 / sqrt(head_dim_k)`).
    pub scale: Option<f32>,
}

/// Persistent GPU-resident `f32` storage buffer (e.g. reusable weights or a
/// candidate matrix) allocated via [`GpuTensorRunner::upload_f32`].
///
/// Zero-element buffers allocate `0` GPU bytes.
pub struct GpuTensorBuffer {
    owner_backend_id: u64,
    buf: Option<TrackedGpuBuffer>,
    numel: usize,
    byte_len: u64,
    mappable_primary: bool,
    // Must stay last so `buf` destroys/drops before `DeviceLease` teardown.
    _device_lease: Arc<DeviceLease>,
}

impl std::fmt::Debug for GpuTensorBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTensorBuffer")
            .field("numel", &self.numel)
            .field("byte_len", &self.byte_len)
            .field("mappable_primary", &self.mappable_primary)
            .finish_non_exhaustive()
    }
}

impl GpuTensorBuffer {
    /// Number of logical `f32` elements stored.
    #[inline]
    pub const fn numel(&self) -> usize {
        self.numel
    }

    /// Logical payload size in bytes (`numel * 4`).
    #[inline]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Actual allocated GPU buffer size in bytes (`0` when empty).
    #[inline]
    pub fn allocated_bytes(&self) -> u64 {
        self.buf.as_ref().map_or(0, |b| b.size)
    }

    /// True when backed by a `MAPPABLE_PRIMARY_BUFFERS` primary buffer.
    #[inline]
    pub const fn is_mappable_primary(&self) -> bool {
        self.mappable_primary
    }
}

/// Opaque handle to a live tensor buffer owned by a [`GpuTensorSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuTensorSlot(usize);

/// Input tensor reference passed into [`GpuTensorDispatch`].
#[derive(Debug, Clone, Copy)]
pub enum GpuTensorRef<'a> {
    /// Session-owned uploaded input or prior dispatch output.
    Slot(GpuTensorSlot),
    /// Pre-uploaded persistent buffer owned by the same [`WgpuBackend`].
    External(&'a GpuTensorBuffer),
}

impl From<GpuTensorSlot> for GpuTensorRef<'_> {
    #[inline]
    fn from(slot: GpuTensorSlot) -> Self {
        Self::Slot(slot)
    }
}

impl<'a> From<&'a GpuTensorBuffer> for GpuTensorRef<'a> {
    #[inline]
    fn from(buf: &'a GpuTensorBuffer) -> Self {
        Self::External(buf)
    }
}

/// One input slice in [`GpuTensorDispatch::Concat`].
#[derive(Debug, Clone, Copy)]
pub struct GpuConcatInput<'a> {
    /// Tensor buffer containing `outer * axis_len * inner` `f32` elements.
    pub tensor: GpuTensorRef<'a>,
    /// Extent of this input along the concatenation axis.
    pub axis_len: usize,
}

/// Single generic tensor/warp compute operation encoded on a
/// [`GpuTensorSession`].
#[derive(Debug, Clone, Copy)]
pub enum GpuTensorDispatch<'a, 's> {
    /// Grouped `NCHW` 2D convolution with optional fused bias.
    Conv2d {
        /// Input `[N, Cin, H, W]`.
        input: GpuTensorRef<'a>,
        /// Weight `[Cout, Cin / groups, Kh, Kw]`.
        weight: GpuTensorRef<'a>,
        /// Optional bias `[Cout]`.
        bias: Option<GpuTensorRef<'a>>,
        /// Convolution shape and spatial parameters.
        params: GpuConv2dParams,
    },
    /// Depthwise `NCHW` 2D convolution with optional fused bias.
    DepthwiseConv2d {
        /// Input `[N, C, H, W]`.
        input: GpuTensorRef<'a>,
        /// Weight `[C, 1, Kh, Kw]`.
        weight: GpuTensorRef<'a>,
        /// Optional bias `[C]`.
        bias: Option<GpuTensorRef<'a>>,
        /// Depthwise convolution shape and spatial parameters.
        params: GpuDepthwiseConv2dParams,
    },
    /// `16×16` tiled shared-memory `MatMul` (`A @ B`) or `Linear`
    /// (`A @ B^T + bias`).
    MatMul {
        /// Left operand `[batch, m, k]`.
        a: GpuTensorRef<'a>,
        /// Right operand (`[batch|1, k, n]` or `[batch|1, n, k]`).
        b: GpuTensorRef<'a>,
        /// Optional bias `[n]`.
        bias: Option<GpuTensorRef<'a>>,
        /// Matrix dimensions and layout flags.
        params: GpuMatMulParams,
    },
    /// Pre-folded per-channel affine normalization `x * scale[c] + shift[c]`.
    FoldedBatchNorm {
        /// Input `[batch, channels, plane]`.
        input: GpuTensorRef<'a>,
        /// Per-channel scale `[channels]`.
        scale: GpuTensorRef<'a>,
        /// Per-channel shift `[channels]`.
        shift: GpuTensorRef<'a>,
        /// Batch count `N`.
        batch: usize,
        /// Channel count `C` (`>= 1`).
        channels: usize,
        /// Spatial plane length (`H * W`, or `1` for `[N, C]`).
        plane: usize,
    },
    /// Layer normalization over the trailing axis `dim`.
    LayerNorm {
        /// Input `[rows, dim]`.
        input: GpuTensorRef<'a>,
        /// Optional affine scale `[dim]`.
        weight: Option<GpuTensorRef<'a>>,
        /// Optional affine bias `[dim]`.
        bias: Option<GpuTensorRef<'a>>,
        /// Number of rows (`0` yields an empty output).
        rows: usize,
        /// Normalized axis length (`>= 1`).
        dim: usize,
        /// Strictly positive finite variance epsilon.
        eps: f32,
    },
    /// Elementwise `ReLU`, `SiLU`, or tanh-approximated `GELU`.
    Activation {
        /// Input tensor of arbitrary length.
        input: GpuTensorRef<'a>,
        /// Activation function.
        kind: GpuActivation,
    },
    /// `NCHW` 2D max pooling.
    MaxPool2d {
        /// Input `[N, C, H, W]`.
        input: GpuTensorRef<'a>,
        /// Pooling parameters.
        params: GpuPool2dParams,
    },
    /// Exact `2×` nearest-neighbor spatial upsampling `[N, C, H, W] -> [N, C, 2H, 2W]`.
    UpsampleNearest2x {
        /// Input `[N, C, H, W]`.
        input: GpuTensorRef<'a>,
        /// Input shape `[N, C, H, W]`.
        input_nchw: [usize; 4],
    },
    /// Global spatial average pooling over `NCHW` `[N, C, H, W] -> [N * C]`.
    GlobalAvgPool {
        /// Input `[N, C, H, W]`.
        input: GpuTensorRef<'a>,
        /// Input shape `[N, C, H, W]` (`H >= 1`, `W >= 1`).
        input_nchw: [usize; 4],
    },
    /// Numerically stable max-shifted softmax over `[outer, axis_len, inner]`.
    Softmax {
        /// Input `[outer, axis_len, inner]`.
        input: GpuTensorRef<'a>,
        /// Product of dimensions before `axis`.
        outer: usize,
        /// Length of the softmax axis (`>= 1`).
        axis_len: usize,
        /// Product of dimensions after `axis`.
        inner: usize,
    },
    /// Elementwise addition of two equal-length tensors.
    Add {
        /// First operand.
        a: GpuTensorRef<'a>,
        /// Second operand.
        b: GpuTensorRef<'a>,
    },
    /// Concatenate one or more tensors along an axis decomposed as
    /// `[outer, axis_len_i, inner]`.
    Concat {
        /// Non-empty ordered list of input slices.
        inputs: &'s [GpuConcatInput<'a>],
        /// Product of dimensions before `axis`.
        outer: usize,
        /// Product of dimensions after `axis`.
        inner: usize,
    },
    /// Batched cosine similarity / dot product `[Q, D] × [R, D] -> [Q, R]`.
    CosineSimilarity {
        /// Query vectors `[num_queries, dim]`.
        queries: GpuTensorRef<'a>,
        /// Row-major candidate matrix `[rows, dim]`.
        matrix: GpuTensorRef<'a>,
        /// Dimensions and normalization mode.
        params: GpuCosineParams,
    },
    /// Inverse-affine interleaved RGB/RGBA warp + `(c - mean) / std` to
    /// planar `NCHW` `[1, 3, out_h, out_w]`.
    WarpRgbToNchw {
        /// Interleaved source `[src_h, src_w, src_channels]`.
        src: GpuTensorRef<'a>,
        /// Warp, border, and normalization parameters.
        params: GpuWarpRgbToNchwParams,
    },
    /// Indexed 2D row gather (`indices -> table[idx, :]`) with optional fused
    /// positional row addition (`pos_table[item % seq_len, :]`).
    ///
    /// Invalid or out-of-bounds indices are flagged atomically on the GPU and
    /// cause [`GpuTensorSession::finish_and_read`] to fail closed.
    EmbeddingLookup {
        /// Exact non-negative integer indices encoded as `f32` (`[num_indices]`).
        indices: GpuTensorRef<'a>,
        /// Row-major lookup table `[table_rows, row_dim]`.
        table: GpuTensorRef<'a>,
        /// Optional row-major positional table `[pos_rows, row_dim]`.
        pos_table: Option<GpuTensorRef<'a>>,
        /// Lookup dimensions.
        params: GpuEmbeddingLookupParams,
    },
    /// Single- or multi-head scaled dot-product attention
    /// `softmax(Q @ K^T * scale + mask) @ V`.
    ScaledDotProductAttention {
        /// Query tensor (`[B, Lq, H * Dk]` or `[B, H, Lq, Dk]`).
        q: GpuTensorRef<'a>,
        /// Key tensor (`[B, Lk, H * Dk]` or `[B, H, Lk, Dk]`).
        k: GpuTensorRef<'a>,
        /// Value tensor (`[B, Lk, H * Dv]` or `[B, H, Lk, Dv]`).
        v: GpuTensorRef<'a>,
        /// Attention dimensions, layout, causal mask, and optional scale.
        params: GpuAttentionParams,
    },
}

/// Execution, VRAM, and buffer-pool telemetry returned by
/// [`GpuTensorSession::finish_and_read`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GpuTensorStats {
    /// Underlying VRAM peak/live, H2D/D2H bytes, dispatch, and readback counts.
    /// `vram_live_bytes` is `0` once the session finishes cleanly.
    pub transfer: GpuTransferStats,
    /// Cumulative GPU buffer bytes created via `device.create_buffer` in this
    /// session (excluding pre-uploaded external buffers and pool reuses).
    pub total_allocated_bytes: u64,
    /// Peak simultaneously live logical payload bytes across active session
    /// slots (inputs + live activations, excluding pooled dead buffers).
    pub peak_active_bytes: u64,
    /// Number of `device.create_buffer` calls issued by this session.
    pub buffers_created: u32,
    /// Number of activation allocations satisfied from the dead-buffer pool.
    pub pool_reuses: u32,
    /// Number of mid-session command-encoder flushes performed to reclaim dead
    /// buffers under a tight [`ResourceBudget`].
    pub flushes: u32,
    /// True when `MAPPABLE_PRIMARY_BUFFERS` zero-copy staging was active.
    pub used_zero_copy: bool,
    /// Active 2D workgroup used for shared-memory-free spatial tensor kernels.
    pub spatial_workgroup: [u32; 2],
}

#[derive(Default)]
struct TensorPipelines {
    conv2d: OnceLock<CompiledPipeline>,
    depthwise_conv2d: OnceLock<CompiledPipeline>,
    matmul: OnceLock<CompiledPipeline>,
    folded_bn: OnceLock<CompiledPipeline>,
    layer_norm: OnceLock<CompiledPipeline>,
    activation: OnceLock<CompiledPipeline>,
    max_pool2d: OnceLock<CompiledPipeline>,
    upsample_2x: OnceLock<CompiledPipeline>,
    global_avg_pool: OnceLock<CompiledPipeline>,
    softmax: OnceLock<CompiledPipeline>,
    add: OnceLock<CompiledPipeline>,
    concat: OnceLock<CompiledPipeline>,
    cosine: OnceLock<CompiledPipeline>,
    warp: OnceLock<CompiledPipeline>,
    embedding_lookup: OnceLock<CompiledPipeline>,
    sdpa: OnceLock<CompiledPipeline>,
}

struct SpecializedSpatialWgsl {
    depthwise_conv2d: String,
    max_pool2d: String,
    upsample_2x: String,
    warp: String,
}

/// Reusable, lazily compiled WGSL tensor/warp compute runner bound to a
/// [`WgpuBackend`].
///
/// Validates [`ALL_TENSOR_SHADERS`] once via `naga`, specializes
/// shared-memory-free 2D spatial kernels from [`GpuTuning`], and compiles each
/// compute pipeline lazily via `OnceLock` on first dispatch.
pub struct GpuTensorRunner {
    tuning: GpuTuning,
    spatial_wg: [u32; 2],
    zero_copy: bool,
    specialized: Option<SpecializedSpatialWgsl>,
    // Declared before `backend` so every pipeline drops before `DeviceLease`.
    pipelines: TensorPipelines,
    backend: Arc<WgpuBackend>,
}

impl std::fmt::Debug for GpuTensorRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTensorRunner")
            .field("adapter", &self.backend.adapter_info().adapter)
            .field("spatial_wg", &self.spatial_wg)
            .field("zero_copy", &self.zero_copy)
            .field("tuning", &self.tuning)
            .finish_non_exhaustive()
    }
}

static TENSOR_SHADERS_VALIDATED: OnceLock<()> = OnceLock::new();

fn ensure_tensor_shaders_validated() -> ImgResult<()> {
    if TENSOR_SHADERS_VALIDATED.get().is_some() {
        return Ok(());
    }
    let _ = validate_all_tensor_shaders()?;
    let _ = TENSOR_SHADERS_VALIDATED.set(());
    Ok(())
}

impl GpuTensorRunner {
    /// Construct a runner honoring `backend.tuning()`.
    pub fn new(backend: Arc<WgpuBackend>) -> ImgResult<Self> {
        let tuning = *backend.tuning();
        Self::with_tuning(backend, tuning)
    }

    /// Construct a runner configured with [`GpuTuning::for_adapter`] derived
    /// from `backend.adapter_info()` (enabling `MAPPABLE_PRIMARY_BUFFERS`
    /// zero-copy staging and `16 KiB` alignment on Apple Silicon unified-memory
    /// adapters, and `[8, 8]` spatial workgroups on software adapters).
    pub fn with_adapter_tuning(backend: Arc<WgpuBackend>) -> ImgResult<Self> {
        let tuning = GpuTuning::for_adapter(backend.adapter_info());
        Self::with_tuning(backend, tuning)
    }

    /// Construct a runner with an explicit validated [`GpuTuning`].
    pub fn with_tuning(backend: Arc<WgpuBackend>, tuning: GpuTuning) -> ImgResult<Self> {
        tuning.validate()?;
        ensure_tensor_shaders_validated()?;

        let limits = &backend.limits;
        if limits.max_compute_workgroup_size_x < TENSOR_WORKGROUP_1D
            || limits.max_compute_workgroup_size_y < TENSOR_TILE_EDGE
            || limits.max_compute_invocations_per_workgroup < TENSOR_WORKGROUP_1D
            || limits.max_compute_workgroup_storage_size < TENSOR_MAX_WORKGROUP_STORAGE_BYTES
        {
            return Err(ImgError::unsupported(
                format!(
                    "wgpu adapter limits below tensor kernel baseline (wg_x={}, wg_y={}, inv={}, wg_mem={}; need >={TENSOR_WORKGROUP_1D}, >={TENSOR_TILE_EDGE}, >={TENSOR_WORKGROUP_1D}, >={TENSOR_MAX_WORKGROUP_STORAGE_BYTES})",
                    limits.max_compute_workgroup_size_x,
                    limits.max_compute_workgroup_size_y,
                    limits.max_compute_invocations_per_workgroup,
                    limits.max_compute_workgroup_storage_size,
                ),
                None,
            ));
        }

        let spatial_wg = tuning.clamp_workgroup_to_limits(limits);
        let specialized = if spatial_wg == [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D] {
            None
        } else {
            Some(SpecializedSpatialWgsl {
                depthwise_conv2d: specialize_pointwise_workgroup(
                    "tensor_depthwise_conv2d",
                    TENSOR_DEPTHWISE_CONV2D_WGSL,
                    spatial_wg,
                )?,
                max_pool2d: specialize_pointwise_workgroup(
                    "tensor_max_pool2d",
                    TENSOR_MAX_POOL2D_WGSL,
                    spatial_wg,
                )?,
                upsample_2x: specialize_pointwise_workgroup(
                    "tensor_upsample_nearest_2x",
                    TENSOR_UPSAMPLE_NEAREST_2X_WGSL,
                    spatial_wg,
                )?,
                warp: specialize_pointwise_workgroup(
                    "tensor_warp_rgb_to_nchw",
                    TENSOR_WARP_RGB_TO_NCHW_WGSL,
                    spatial_wg,
                )?,
            })
        };

        let zero_copy = match tuning.staging_mode {
            GpuStagingMode::Auto => {
                backend.mappable_primary_buffers_enabled()
                    && matches!(
                        backend.memory_architecture(),
                        GpuMemoryArchitecture::Unified
                    )
            }
            GpuStagingMode::Staged => false,
            GpuStagingMode::ZeroCopy => backend.mappable_primary_buffers_enabled(),
        };

        Ok(Self {
            tuning,
            spatial_wg,
            zero_copy,
            specialized,
            pipelines: TensorPipelines::default(),
            backend,
        })
    }

    /// Borrow the underlying [`WgpuBackend`].
    #[inline]
    pub fn backend(&self) -> &WgpuBackend {
        &self.backend
    }

    /// Sanitized metadata about the active adapter.
    #[inline]
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        self.backend.adapter_info()
    }

    /// Active [`GpuTuning`] applied by this runner.
    #[inline]
    pub const fn tuning(&self) -> &GpuTuning {
        &self.tuning
    }

    /// Active 2D workgroup for shared-memory-free spatial tensor kernels.
    #[inline]
    pub const fn spatial_workgroup(&self) -> [u32; 2] {
        self.spatial_wg
    }

    /// True when `MAPPABLE_PRIMARY_BUFFERS` zero-copy staging is active.
    #[inline]
    pub const fn uses_zero_copy_staging(&self) -> bool {
        self.zero_copy
    }

    /// Return `budget` clamped by `self.tuning.memory_budget_bytes` when set.
    #[must_use]
    pub fn effective_budget(&self, budget: &ResourceBudget) -> ResourceBudget {
        self.tuning.effective_budget(budget)
    }

    /// Upload a persistent `f32` buffer under `budget` (failing closed before
    /// `device.create_buffer` on overflow, adapter-limit, or budget failure).
    pub fn upload_f32(&self, data: &[f32], budget: &ResourceBudget) -> ImgResult<GpuTensorBuffer> {
        let mut batch = self.upload_f32_batch(&[data], budget)?;
        batch
            .pop()
            .ok_or_else(|| ImgError::malformed("internal error: missing uploaded buffer", None))
    }

    /// Upload a batch of persistent `f32` buffers under a single cumulative
    /// `budget` ledger, issuing at most one staged `queue.submit` and
    /// `poll_wait` across the entire batch.
    ///
    /// Fails closed before `device.create_buffer` on overflow, adapter-limit,
    /// or budget failure, flushing any already-queued staged writes before
    /// dropping partial buffers on error.
    pub fn upload_f32_batch(
        &self,
        items: &[&[f32]],
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<GpuTensorBuffer>> {
        budget.validate()?;
        let eff = self.effective_budget(budget);
        let mut byte_lens = Vec::with_capacity(items.len());
        for data in items {
            byte_lens.push(checked_f32_bytes(data.len(), "tensor_upload_f32")?);
        }
        let ledger = GpuVramLedger::new();
        let mut out = Vec::with_capacity(items.len());
        let mut pending_writes = false;
        for (&data, byte_len) in items.iter().zip(byte_lens) {
            if data.is_empty() {
                out.push(GpuTensorBuffer {
                    owner_backend_id: self.backend.backend_id,
                    buf: None,
                    numel: 0,
                    byte_len: 0,
                    mappable_primary: self.zero_copy,
                    _device_lease: Arc::clone(&self.backend.device_lease),
                });
                continue;
            }
            match self.upload_f32_with_ledger(&ledger, "libimg-tensor-ext", data, &eff) {
                Ok(buf) => {
                    if !self.zero_copy {
                        pending_writes = true;
                    }
                    out.push(GpuTensorBuffer {
                        owner_backend_id: self.backend.backend_id,
                        buf: Some(buf),
                        numel: data.len(),
                        byte_len,
                        mappable_primary: self.zero_copy,
                        _device_lease: Arc::clone(&self.backend.device_lease),
                    });
                }
                Err(err) => {
                    if pending_writes {
                        self.backend.queue.submit([]);
                        let _ = self.backend.poll_wait();
                    }
                    return Err(err);
                }
            }
        }
        if pending_writes {
            self.backend.queue.submit([]);
            self.backend.poll_wait()?;
        }
        Ok(out)
    }

    /// Start a new `ResourceBudget`-bounded [`GpuTensorSession`].
    pub fn begin_session<'a>(&'a self, budget: &ResourceBudget) -> ImgResult<GpuTensorSession<'a>> {
        self.begin_session_with_reserved(budget, 0)
    }

    /// Start a new [`GpuTensorSession`] with `reserved_live_bytes` of
    /// already-resident external GPU buffers (e.g. cached weights) counted
    /// against `budget.max_live_bytes` before any `device.create_buffer`.
    pub fn begin_session_with_reserved<'a>(
        &'a self,
        budget: &ResourceBudget,
        reserved_live_bytes: u64,
    ) -> ImgResult<GpuTensorSession<'a>> {
        budget.validate()?;
        let eff = self.effective_budget(budget);
        let ledger = GpuVramLedger::new();
        ledger.reserve_live(reserved_live_bytes, &eff)?;
        Ok(GpuTensorSession {
            encoder: None,
            slots: Vec::new(),
            free_pool: Vec::new(),
            retired: Vec::new(),
            uniforms: Vec::new(),
            ledger,
            reserved_live_bytes,
            budget: eff,
            active_bytes: 0,
            peak_active_bytes: 0,
            buffers_created: 0,
            pool_reuses: 0,
            flushes: 0,
            has_pending_writes: false,
            status_slot: None,
            runner: self,
        })
    }

    /// Convenience helper running batched cosine similarity from host slices.
    pub fn cosine_similarity(
        &self,
        queries: &[f32],
        matrix: &[f32],
        params: GpuCosineParams,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<f32>, GpuTensorStats)> {
        let (q_numel, m_numel, _) = validate_cosine_dims(params)?;
        check_numel_eq(queries.len(), q_numel, "CosineSimilarity queries")?;
        check_numel_eq(matrix.len(), m_numel, "CosineSimilarity matrix")?;
        let mut session = self.begin_session(budget)?;
        let q = session.upload_f32(queries)?;
        let m = session.upload_f32(matrix)?;
        let out = session.dispatch(&GpuTensorDispatch::CosineSimilarity {
            queries: q.into(),
            matrix: m.into(),
            params,
        })?;
        session.release(q)?;
        session.release(m)?;
        let (mut outs, stats) = session.finish_and_read(&[out])?;
        let data = outs.pop().ok_or_else(|| {
            ImgError::malformed("internal error: missing cosine_similarity output", None)
        })?;
        Ok((data, stats))
    }

    /// Convenience helper running `WarpRgbToNchw` from a host interleaved
    /// `RGB_F32` or `RGBA_F32` slice, returning planar `[1, 3, out_h, out_w]`.
    pub fn warp_rgb_to_nchw(
        &self,
        src: &[f32],
        params: GpuWarpRgbToNchwParams,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<f32>, GpuTensorStats)> {
        let (src_numel, _) = validate_warp_dims(params, budget)?;
        check_numel_eq(src.len(), src_numel, "WarpRgbToNchw src")?;
        let mut session = self.begin_session(budget)?;
        let s = session.upload_f32(src)?;
        let out = session.dispatch(&GpuTensorDispatch::WarpRgbToNchw {
            src: s.into(),
            params,
        })?;
        session.release(s)?;
        let (mut outs, stats) = session.finish_and_read(&[out])?;
        let data = outs.pop().ok_or_else(|| {
            ImgError::malformed("internal error: missing warp_rgb_to_nchw output", None)
        })?;
        Ok((data, stats))
    }

    fn upload_f32_with_ledger(
        &self,
        ledger: &Arc<GpuVramLedger>,
        label: &str,
        data: &[f32],
        budget: &ResourceBudget,
    ) -> ImgResult<TrackedGpuBuffer> {
        #[cfg(target_endian = "little")]
        {
            let bytes: &[u8] = bytemuck::cast_slice(data);
            self.backend.upload_storage_maybe_zero_copy(
                ledger,
                label,
                bytes,
                self.zero_copy,
                budget,
            )
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for &v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.backend.upload_storage_maybe_zero_copy(
                ledger,
                label,
                &bytes,
                self.zero_copy,
                budget,
            )
        }
    }

    fn pipe_1ro<'a>(
        &self,
        slot: &'a OnceLock<CompiledPipeline>,
        label: &str,
        src: &str,
        entry: &str,
    ) -> &'a CompiledPipeline {
        slot.get_or_init(|| {
            let bgl = [bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)];
            compile_pipeline(&self.backend.device, label, src, entry, &bgl)
        })
    }

    fn pipe_2ro<'a>(
        &self,
        slot: &'a OnceLock<CompiledPipeline>,
        label: &str,
        src: &str,
        entry: &str,
    ) -> &'a CompiledPipeline {
        slot.get_or_init(|| {
            let bgl = [
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ];
            compile_pipeline(&self.backend.device, label, src, entry, &bgl)
        })
    }

    fn pipe_3ro<'a>(
        &self,
        slot: &'a OnceLock<CompiledPipeline>,
        label: &str,
        src: &str,
        entry: &str,
    ) -> &'a CompiledPipeline {
        slot.get_or_init(|| {
            let bgl = [
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            compile_pipeline(&self.backend.device, label, src, entry, &bgl)
        })
    }

    fn conv2d_pipe(&self) -> &CompiledPipeline {
        self.pipe_3ro(
            &self.pipelines.conv2d,
            "libimg-tensor-conv2d",
            TENSOR_CONV2D_WGSL,
            "tensor_conv2d",
        )
    }

    fn depthwise_conv2d_pipe(&self) -> &CompiledPipeline {
        let src = self
            .specialized
            .as_ref()
            .map_or(TENSOR_DEPTHWISE_CONV2D_WGSL, |s| {
                s.depthwise_conv2d.as_str()
            });
        self.pipe_3ro(
            &self.pipelines.depthwise_conv2d,
            "libimg-tensor-dwconv2d",
            src,
            "tensor_depthwise_conv2d",
        )
    }

    fn matmul_pipe(&self) -> &CompiledPipeline {
        self.pipe_3ro(
            &self.pipelines.matmul,
            "libimg-tensor-matmul",
            TENSOR_MATMUL_WGSL,
            "tensor_matmul",
        )
    }

    fn folded_bn_pipe(&self) -> &CompiledPipeline {
        self.pipe_3ro(
            &self.pipelines.folded_bn,
            "libimg-tensor-folded-bn",
            TENSOR_FOLDED_BATCH_NORM_WGSL,
            "tensor_folded_batch_norm",
        )
    }

    fn layer_norm_pipe(&self) -> &CompiledPipeline {
        self.pipe_3ro(
            &self.pipelines.layer_norm,
            "libimg-tensor-layer-norm",
            TENSOR_LAYER_NORM_WGSL,
            "tensor_layer_norm",
        )
    }

    fn activation_pipe(&self) -> &CompiledPipeline {
        self.pipe_1ro(
            &self.pipelines.activation,
            "libimg-tensor-activation",
            TENSOR_ACTIVATION_WGSL,
            "tensor_activation",
        )
    }

    fn max_pool2d_pipe(&self) -> &CompiledPipeline {
        let src = self
            .specialized
            .as_ref()
            .map_or(TENSOR_MAX_POOL2D_WGSL, |s| s.max_pool2d.as_str());
        self.pipe_1ro(
            &self.pipelines.max_pool2d,
            "libimg-tensor-max-pool2d",
            src,
            "tensor_max_pool2d",
        )
    }

    fn upsample_2x_pipe(&self) -> &CompiledPipeline {
        let src = self
            .specialized
            .as_ref()
            .map_or(TENSOR_UPSAMPLE_NEAREST_2X_WGSL, |s| s.upsample_2x.as_str());
        self.pipe_1ro(
            &self.pipelines.upsample_2x,
            "libimg-tensor-upsample-2x",
            src,
            "tensor_upsample_nearest_2x",
        )
    }

    fn global_avg_pool_pipe(&self) -> &CompiledPipeline {
        self.pipe_1ro(
            &self.pipelines.global_avg_pool,
            "libimg-tensor-global-avg-pool",
            TENSOR_GLOBAL_AVG_POOL_WGSL,
            "tensor_global_avg_pool",
        )
    }

    fn softmax_pipe(&self) -> &CompiledPipeline {
        self.pipe_1ro(
            &self.pipelines.softmax,
            "libimg-tensor-softmax",
            TENSOR_SOFTMAX_WGSL,
            "tensor_softmax",
        )
    }

    fn add_pipe(&self) -> &CompiledPipeline {
        self.pipe_2ro(
            &self.pipelines.add,
            "libimg-tensor-add",
            TENSOR_ADD_WGSL,
            "tensor_add",
        )
    }

    fn concat_pipe(&self) -> &CompiledPipeline {
        self.pipe_1ro(
            &self.pipelines.concat,
            "libimg-tensor-concat",
            TENSOR_CONCAT_WGSL,
            "tensor_concat",
        )
    }

    fn cosine_pipe(&self) -> &CompiledPipeline {
        self.pipe_2ro(
            &self.pipelines.cosine,
            "libimg-tensor-cosine",
            TENSOR_COSINE_SIMILARITY_WGSL,
            "tensor_cosine_similarity",
        )
    }

    fn warp_pipe(&self) -> &CompiledPipeline {
        let src = self
            .specialized
            .as_ref()
            .map_or(TENSOR_WARP_RGB_TO_NCHW_WGSL, |s| s.warp.as_str());
        self.pipe_1ro(
            &self.pipelines.warp,
            "libimg-tensor-warp-rgb-to-nchw",
            src,
            "tensor_warp_rgb_to_nchw",
        )
    }

    fn embedding_lookup_pipe(&self) -> &CompiledPipeline {
        self.pipelines.embedding_lookup.get_or_init(|| {
            let bgl = [
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
            ];
            compile_pipeline(
                &self.backend.device,
                "libimg-tensor-embedding-lookup",
                TENSOR_EMBEDDING_LOOKUP_WGSL,
                "tensor_embedding_lookup",
                &bgl,
            )
        })
    }

    fn sdpa_pipe(&self) -> &CompiledPipeline {
        self.pipe_3ro(
            &self.pipelines.sdpa,
            "libimg-tensor-sdpa",
            TENSOR_SCALED_DOT_PRODUCT_ATTENTION_WGSL,
            "tensor_scaled_dot_product_attention",
        )
    }
}

struct SlotEntry {
    buf: Option<TrackedGpuBuffer>,
    numel: usize,
    byte_len: u64,
    mappable_primary: bool,
    /// Only `MAP_READ`-only activation buffers (or staged buffers) are pooled
    /// for reuse as outputs; zero-copy `MAP_WRITE` upload buffers are retired
    /// instead to avoid write-combined CPU readback caches on Metal.
    poolable: bool,
}

/// Pipelined, `ResourceBudget`-bounded GPU tensor execution session with
/// best-fit dead-activation buffer pooling and flush-before-destroy reclamation.
///
/// Released activation buffers stay alive in an internal pool while referenced
/// by an unsubmitted command encoder and are reused by later dispatches without
/// extra submissions. When a fresh allocation would exceed `max_live_bytes`,
/// the session submits and waits on pending commands before destroying dead
/// buffers, and fails closed with [`ImgError::BudgetExceeded`] before calling
/// `device.create_buffer` if the allocation still cannot fit.
pub struct GpuTensorSession<'a> {
    // Declared before buffers so an unsubmitted encoder drops prior to `destroy()`.
    encoder: Option<wgpu::CommandEncoder>,
    slots: Vec<Option<SlotEntry>>,
    free_pool: Vec<TrackedGpuBuffer>,
    retired: Vec<TrackedGpuBuffer>,
    uniforms: Vec<TrackedGpuBuffer>,
    ledger: Arc<GpuVramLedger>,
    reserved_live_bytes: u64,
    budget: ResourceBudget,
    active_bytes: u64,
    peak_active_bytes: u64,
    buffers_created: u32,
    pool_reuses: u32,
    flushes: u32,
    has_pending_writes: bool,
    status_slot: Option<GpuTensorSlot>,
    runner: &'a GpuTensorRunner,
}

impl Drop for GpuTensorSession<'_> {
    fn drop(&mut self) {
        self.encoder.take();
        if self.has_pending_writes {
            self.has_pending_writes = false;
            self.runner.backend.queue.submit([]);
            let _ = self.runner.backend.poll_wait();
        }
        self.uniforms.clear();
        self.retired.clear();
        self.free_pool.clear();
        self.slots.clear();
        if self.reserved_live_bytes > 0 {
            self.ledger.record_free(self.reserved_live_bytes);
            self.reserved_live_bytes = 0;
        }
    }
}

impl<'a> GpuTensorSession<'a> {
    /// Number of `device.create_buffer` calls issued so far in this session.
    #[inline]
    pub const fn buffers_created(&self) -> u32 {
        self.buffers_created
    }

    /// Upload a host `f32` slice into a session-owned slot under budget.
    pub fn upload_f32(&mut self, data: &[f32]) -> ImgResult<GpuTensorSlot> {
        let byte_len = checked_f32_bytes(data.len(), "tensor_session_upload")?;
        if data.is_empty() {
            return Ok(self.push_slot(SlotEntry {
                buf: None,
                numel: 0,
                byte_len: 0,
                mappable_primary: self.runner.zero_copy,
                poolable: false,
            }));
        }
        let aligned = align_up_copy(byte_len.max(COPY_ALIGN))?;
        self.runner.backend.check_storage_limit(aligned)?;
        self.ensure_headroom(aligned)?;
        let buf = self.runner.upload_f32_with_ledger(
            &self.ledger,
            "libimg-tensor-upload",
            data,
            &self.budget,
        )?;
        self.buffers_created = self.buffers_created.saturating_add(1);
        if !self.runner.zero_copy {
            self.has_pending_writes = true;
        }
        Ok(self.push_slot(SlotEntry {
            buf: Some(buf),
            numel: data.len(),
            byte_len,
            mappable_primary: self.runner.zero_copy,
            // Staged uploads use `STORAGE | COPY_DST | COPY_SRC` (identical to
            // staged activations); zero-copy uploads add `MAP_WRITE` and are
            // kept out of the output reuse pool.
            poolable: !self.runner.zero_copy,
        }))
    }

    /// Release a dead session slot so its buffer can be reused by subsequent
    /// dispatches or reclaimed on flush.
    pub fn release(&mut self, slot: GpuTensorSlot) -> ImgResult<()> {
        let entry = self
            .slots
            .get_mut(slot.0)
            .and_then(Option::take)
            .ok_or_else(|| {
                ImgError::malformed(
                    format!("GpuTensorSlot({}) is invalid or already released", slot.0),
                    None,
                )
            })?;
        self.active_bytes = self.active_bytes.saturating_sub(entry.byte_len);
        if let Some(buf) = entry.buf {
            if entry.poolable {
                self.free_pool.push(buf);
            } else {
                self.retired.push(buf);
            }
        }
        Ok(())
    }

    /// Validate, allocate output storage (reusing pooled dead buffers when
    /// possible), and encode one [`GpuTensorDispatch`].
    pub fn dispatch(&mut self, op: &GpuTensorDispatch<'a, '_>) -> ImgResult<GpuTensorSlot> {
        match *op {
            GpuTensorDispatch::Conv2d {
                input,
                weight,
                bias,
                params,
            } => self.dispatch_conv2d(input, weight, bias, params),
            GpuTensorDispatch::DepthwiseConv2d {
                input,
                weight,
                bias,
                params,
            } => self.dispatch_depthwise_conv2d(input, weight, bias, params),
            GpuTensorDispatch::MatMul { a, b, bias, params } => {
                self.dispatch_matmul(a, b, bias, params)
            }
            GpuTensorDispatch::FoldedBatchNorm {
                input,
                scale,
                shift,
                batch,
                channels,
                plane,
            } => self.dispatch_folded_bn(input, scale, shift, [batch, channels, plane]),
            GpuTensorDispatch::LayerNorm {
                input,
                weight,
                bias,
                rows,
                dim,
                eps,
            } => self.dispatch_layer_norm(input, weight, bias, rows, dim, eps),
            GpuTensorDispatch::Activation { input, kind } => self.dispatch_activation(input, kind),
            GpuTensorDispatch::MaxPool2d { input, params } => {
                self.dispatch_max_pool2d(input, params)
            }
            GpuTensorDispatch::UpsampleNearest2x { input, input_nchw } => {
                self.dispatch_upsample_2x(input, input_nchw)
            }
            GpuTensorDispatch::GlobalAvgPool { input, input_nchw } => {
                self.dispatch_global_avg_pool(input, input_nchw)
            }
            GpuTensorDispatch::Softmax {
                input,
                outer,
                axis_len,
                inner,
            } => self.dispatch_softmax(input, outer, axis_len, inner),
            GpuTensorDispatch::Add { a, b } => self.dispatch_add(a, b),
            GpuTensorDispatch::Concat {
                inputs,
                outer,
                inner,
            } => self.dispatch_concat(inputs, outer, inner),
            GpuTensorDispatch::CosineSimilarity {
                queries,
                matrix,
                params,
            } => self.dispatch_cosine(queries, matrix, params),
            GpuTensorDispatch::WarpRgbToNchw { src, params } => self.dispatch_warp(src, params),
            GpuTensorDispatch::EmbeddingLookup {
                indices,
                table,
                pos_table,
                params,
            } => self.dispatch_embedding_lookup(indices, table, pos_table, params),
            GpuTensorDispatch::ScaledDotProductAttention { q, k, v, params } => {
                self.dispatch_sdpa(q, k, v, params)
            }
        }
    }

    /// Submit pending commands, read back `outputs` in order (deduplicating
    /// repeated slots), destroy all session buffers, and return telemetry.
    pub fn finish_and_read(
        mut self,
        outputs: &[GpuTensorSlot],
    ) -> ImgResult<(Vec<Vec<f32>>, GpuTensorStats)> {
        // Validate and deduplicate requested output slots.
        let mut unique: Vec<GpuTensorSlot> = Vec::with_capacity(outputs.len());
        let mut out_map: Vec<usize> = Vec::with_capacity(outputs.len());
        let mut ref_counts: Vec<usize> = Vec::with_capacity(outputs.len());
        for &slot in outputs {
            let _ = self.slot_entry(slot)?;
            if let Some(pos) = unique.iter().position(|&u| u == slot) {
                out_map.push(pos);
                ref_counts[pos] += 1;
            } else {
                let pos = unique.len();
                unique.push(slot);
                out_map.push(pos);
                ref_counts.push(1);
            }
        }

        // Piggyback the internal 4-byte EmbeddingLookup bounds-status slot onto
        // the same submit/readback pass when any non-empty lookup ran.
        let status_pos = if let Some(status) = self.status_slot {
            if let Some(pos) = unique.iter().position(|&u| u == status) {
                Some(pos)
            } else {
                let pos = unique.len();
                unique.push(status);
                ref_counts.push(0);
                Some(pos)
            }
        } else {
            None
        };

        // Release any unrequested live slots so their VRAM can be reclaimed
        // before staged readback if needed.
        for idx in 0..self.slots.len() {
            let slot = GpuTensorSlot(idx);
            if self.slots[idx].is_some() && !unique.contains(&slot) {
                self.release(slot)?;
            }
        }

        let mut unique_data: Vec<Option<Vec<f32>>> = (0..unique.len()).map(|_| None).collect();
        let all_direct = unique.iter().all(|&s| {
            self.slots[s.0]
                .as_ref()
                .is_some_and(|e| e.numel == 0 || e.mappable_primary)
        });

        if all_direct {
            let mut need_poll = self.submit_pending();
            for (ui, &slot) in unique.iter().enumerate() {
                let entry = self.slot_entry(slot)?;
                if entry.numel == 0 {
                    unique_data[ui] = Some(Vec::new());
                    continue;
                }
                let Some(buf) = entry.buf.as_ref() else {
                    return Err(ImgError::malformed(
                        "internal error: non-empty slot missing GPU buffer",
                        None,
                    ));
                };
                let map_bytes = align_up_copy(entry.byte_len)?;
                let out_len = usize_from_u64(entry.byte_len, "tensor_readback_len")?;
                let numel = entry.numel;
                let vec = self.runner.backend.map_read_with(
                    &self.ledger,
                    &buf.buffer,
                    map_bytes,
                    out_len,
                    |raw| bytes_to_f32_vec(raw, numel),
                )?;
                need_poll = false;
                unique_data[ui] = Some(vec);
            }
            if need_poll {
                self.runner.backend.poll_wait()?;
            }
        } else {
            self.read_back_staged(&unique, &mut unique_data)?;
        }

        // All GPU work has completed (polled); destroy all session buffers and
        // release external reservation before snapshotting `vram_live_bytes`.
        self.encoder.take();
        self.uniforms.clear();
        self.retired.clear();
        self.free_pool.clear();
        self.slots.clear();
        if self.reserved_live_bytes > 0 {
            self.ledger.record_free(self.reserved_live_bytes);
            self.reserved_live_bytes = 0;
        }
        self.status_slot = None;

        if let Some(pos) = status_pos {
            let status_bits = unique_data[pos]
                .as_ref()
                .and_then(|v| v.first())
                .map(|v| v.to_bits())
                .ok_or_else(|| {
                    ImgError::malformed("internal error: missing EmbeddingLookup status word", None)
                })?;
            if status_bits != 0 {
                return Err(ImgError::malformed(
                    "EmbeddingLookup index is out of bounds, negative, fractional, or non-finite",
                    None,
                ));
            }
        }

        let mut result = Vec::with_capacity(outputs.len());
        for pos in out_map {
            ref_counts[pos] -= 1;
            let vec = if ref_counts[pos] == 0 {
                unique_data[pos].take()
            } else {
                unique_data[pos].as_ref().cloned()
            }
            .ok_or_else(|| {
                ImgError::malformed("internal error: missing decoded tensor output", None)
            })?;
            result.push(vec);
        }

        let stats = GpuTensorStats {
            transfer: self.ledger.snapshot(),
            total_allocated_bytes: self.ledger.total_bytes(),
            peak_active_bytes: self.peak_active_bytes,
            buffers_created: self.buffers_created,
            pool_reuses: self.pool_reuses,
            flushes: self.flushes,
            used_zero_copy: self.runner.zero_copy,
            spatial_workgroup: self.runner.spatial_wg,
        };
        Ok((result, stats))
    }

    fn read_back_staged(
        &mut self,
        unique: &[GpuTensorSlot],
        unique_data: &mut [Option<Vec<f32>>],
    ) -> ImgResult<()> {
        // Compute total and max staging bytes for non-empty outputs.
        let mut total_stage = 0u64;
        let mut non_empty: Vec<(usize, GpuTensorSlot, usize, u64)> = Vec::new();
        for (ui, &slot) in unique.iter().enumerate() {
            let entry = self.slot_entry(slot)?;
            if entry.numel == 0 {
                unique_data[ui] = Some(Vec::new());
            } else {
                let aligned = align_up_copy(entry.byte_len)?;
                total_stage = total_stage.saturating_add(aligned);
                non_empty.push((ui, slot, entry.numel, aligned));
            }
        }
        if non_empty.is_empty() {
            if self.submit_pending() {
                self.runner.backend.poll_wait()?;
            }
            return Ok(());
        }

        // Fast path: single-submit copy into per-output staging buffers when
        // all fit without flushing.
        let can_batch = self
            .ledger
            .live_bytes()
            .checked_add(total_stage)
            .is_some_and(|v| v <= self.budget.max_live_bytes)
            && self
                .ledger
                .total_bytes()
                .checked_add(total_stage)
                .is_some_and(|v| v <= self.budget.max_total_bytes);

        if can_batch {
            let mut staging = Vec::with_capacity(non_empty.len());
            for &(ui, slot, numel, aligned) in &non_empty {
                let alloc_sz = if non_empty.len() == 1 {
                    self.tuned_staging_size(aligned)
                } else {
                    aligned
                };
                let stg = self.runner.backend.alloc_buffer(
                    &self.ledger,
                    "libimg-tensor-readback",
                    alloc_sz,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    BufAllocOpts::HOST_OR_UNIFORM,
                    &self.budget,
                )?;
                self.buffers_created = self.buffers_created.saturating_add(1);
                let src_buf = self.slots[slot.0]
                    .as_ref()
                    .and_then(|e| e.buf.as_ref())
                    .ok_or_else(|| {
                        ImgError::malformed(
                            "internal error: non-empty slot missing GPU buffer",
                            None,
                        )
                    })?;
                let enc = self.encoder.get_or_insert_with(|| {
                    self.runner.backend.device.create_command_encoder(
                        &wgpu::CommandEncoderDescriptor {
                            label: Some("libimg-tensor-encoder"),
                        },
                    )
                });
                enc.copy_buffer_to_buffer(&src_buf.buffer, 0, &stg.buffer, 0, aligned);
                staging.push((ui, numel, aligned, stg));
            }
            self.submit_pending();
            for (ui, numel, aligned, stg) in staging {
                let out_len = usize_from_u64((numel as u64) * 4, "tensor_readback_len")?;
                let vec = self.runner.backend.map_read_with(
                    &self.ledger,
                    &stg.buffer,
                    aligned,
                    out_len,
                    |raw| bytes_to_f32_vec(raw, numel),
                )?;
                unique_data[ui] = Some(vec);
            }
            return Ok(());
        }

        // Tight-budget path: flush & reclaim dead buffers, then read outputs
        // smallest-first reusing one staging buffer and dropping each output
        // slot right after its readback completes. When `max_aligned` fits the
        // current live/total budgets and adapter limit, allocate it once so a
        // tight `max_total_bytes` does not pay to reallocate per larger output.
        self.flush_and_reclaim_all()?;
        non_empty.sort_by_key(|&(_, _, _, aligned)| aligned);
        let max_aligned = non_empty.last().map_or(0, |&(_, _, _, a)| a);
        let mut shared_stg: Option<TrackedGpuBuffer> = None;
        for (ui, slot, numel, aligned) in non_empty {
            let needs_new = shared_stg.as_ref().is_none_or(|s| s.size < aligned);
            if needs_new {
                drop(shared_stg.take());
                let fits_max = max_aligned > aligned
                    && max_aligned <= self.runner.backend.limits.max_buffer_size
                    && self
                        .ledger
                        .live_bytes()
                        .checked_add(max_aligned)
                        .is_some_and(|v| v <= self.budget.max_live_bytes)
                    && self
                        .ledger
                        .total_bytes()
                        .checked_add(max_aligned)
                        .is_some_and(|v| v <= self.budget.max_total_bytes);
                let alloc_sz = if fits_max { max_aligned } else { aligned };
                let stg = self.runner.backend.alloc_buffer(
                    &self.ledger,
                    "libimg-tensor-readback",
                    alloc_sz,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    BufAllocOpts::HOST_OR_UNIFORM,
                    &self.budget,
                )?;
                self.buffers_created = self.buffers_created.saturating_add(1);
                shared_stg = Some(stg);
            }
            let Some(stg) = shared_stg.as_ref() else {
                return Err(ImgError::malformed(
                    "internal error: missing staging buffer",
                    None,
                ));
            };
            {
                let src_buf = self.slots[slot.0]
                    .as_ref()
                    .and_then(|e| e.buf.as_ref())
                    .ok_or_else(|| {
                        ImgError::malformed(
                            "internal error: non-empty slot missing GPU buffer",
                            None,
                        )
                    })?;
                let mut enc = self.runner.backend.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("libimg-tensor-readback-copy"),
                    },
                );
                enc.copy_buffer_to_buffer(&src_buf.buffer, 0, &stg.buffer, 0, aligned);
                self.runner.backend.queue.submit([enc.finish()]);
            }
            let out_len = usize_from_u64((numel as u64) * 4, "tensor_readback_len")?;
            let vec = self.runner.backend.map_read_with(
                &self.ledger,
                &stg.buffer,
                aligned,
                out_len,
                |raw| bytes_to_f32_vec(raw, numel),
            )?;
            unique_data[ui] = Some(vec);
            // Safe to destroy immediately because `map_read_with` polled to completion.
            if let Some(done) = self.slots[slot.0].take() {
                self.active_bytes = self.active_bytes.saturating_sub(done.byte_len);
            }
        }
        Ok(())
    }

    fn tuned_staging_size(&self, needed: u64) -> u64 {
        let align = self.runner.tuning.staging_alignment_bytes;
        if needed < align {
            return needed;
        }
        let Ok(aligned) = align_up_pow2(needed, align) else {
            return needed;
        };
        let fits_dev = aligned <= self.runner.backend.limits.max_buffer_size;
        let fits_live = self
            .ledger
            .live_bytes()
            .checked_add(aligned)
            .is_some_and(|v| v <= self.budget.max_live_bytes);
        let fits_total = self
            .ledger
            .total_bytes()
            .checked_add(aligned)
            .is_some_and(|v| v <= self.budget.max_total_bytes);
        if fits_dev && fits_live && fits_total {
            aligned
        } else {
            needed
        }
    }

    fn push_slot(&mut self, entry: SlotEntry) -> GpuTensorSlot {
        self.active_bytes = self.active_bytes.saturating_add(entry.byte_len);
        if self.active_bytes > self.peak_active_bytes {
            self.peak_active_bytes = self.active_bytes;
        }
        let id = self.slots.len();
        self.slots.push(Some(entry));
        GpuTensorSlot(id)
    }

    fn slot_entry(&self, slot: GpuTensorSlot) -> ImgResult<&SlotEntry> {
        self.slots
            .get(slot.0)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                ImgError::malformed(
                    format!("GpuTensorSlot({}) is invalid or already released", slot.0),
                    None,
                )
            })
    }

    fn ref_numel(&self, r: GpuTensorRef<'a>) -> ImgResult<usize> {
        match r {
            GpuTensorRef::Slot(s) => Ok(self.slot_entry(s)?.numel),
            GpuTensorRef::External(b) => {
                if b.owner_backend_id != self.runner.backend.backend_id {
                    return Err(ImgError::malformed(
                        "GpuTensorBuffer belongs to a different WgpuBackend instance",
                        None,
                    ));
                }
                Ok(b.numel)
            }
        }
    }

    fn expect_numel(&self, r: GpuTensorRef<'a>, expected: usize, label: &str) -> ImgResult<()> {
        check_numel_eq(self.ref_numel(r)?, expected, label)
    }

    fn reclaimable_bytes(&self) -> u64 {
        let p: u64 = self.free_pool.iter().map(|b| b.size).sum();
        let r: u64 = self.retired.iter().map(|b| b.size).sum();
        let u: u64 = self.uniforms.iter().map(|b| b.size).sum();
        p.saturating_add(r).saturating_add(u)
    }

    fn submit_pending(&mut self) -> bool {
        if let Some(enc) = self.encoder.take() {
            self.has_pending_writes = false;
            self.runner.backend.queue.submit([enc.finish()]);
            true
        } else if self.has_pending_writes {
            self.has_pending_writes = false;
            self.runner.backend.queue.submit([]);
            true
        } else {
            false
        }
    }

    fn flush_and_reclaim_all(&mut self) -> ImgResult<()> {
        if self.submit_pending() {
            self.runner.backend.poll_wait()?;
            self.flushes = self.flushes.saturating_add(1);
        }
        self.uniforms.clear();
        self.retired.clear();
        self.free_pool.clear();
        Ok(())
    }

    fn ensure_headroom(&mut self, needed: u64) -> ImgResult<()> {
        let total = self.ledger.total_bytes();
        let next_total = total.checked_add(needed).ok_or_else(|| {
            ImgError::overflow("gpu_tensor_total_bytes", Some(total), Some(needed))
        })?;
        if next_total > self.budget.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                self.budget.max_total_bytes,
                next_total,
            ));
        }

        let live = self.ledger.live_bytes();
        if live
            .checked_add(needed)
            .is_some_and(|v| v <= self.budget.max_live_bytes)
        {
            return Ok(());
        }

        let reclaimable = self.reclaimable_bytes();
        let min_live = live.saturating_sub(reclaimable);
        let after = min_live.checked_add(needed).ok_or_else(|| {
            ImgError::overflow("gpu_tensor_live_bytes", Some(min_live), Some(needed))
        })?;
        if after > self.budget.max_live_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.budget.max_live_bytes,
                after,
            ));
        }

        // Flush pending work before destroying any buffer referenced by it.
        if self.submit_pending() {
            self.runner.backend.poll_wait()?;
            self.flushes = self.flushes.saturating_add(1);
        }
        self.uniforms.clear();
        self.retired.clear();
        // Drop largest pooled buffers first until `needed` fits, preserving
        // remaining reusable buffers when possible.
        if self.ledger.live_bytes().saturating_add(needed) > self.budget.max_live_bytes {
            self.free_pool.sort_by_key(|b| b.size);
            while self.ledger.live_bytes().saturating_add(needed) > self.budget.max_live_bytes {
                if self.free_pool.pop().is_none() {
                    break;
                }
            }
        }
        Ok(())
    }

    fn alloc_activation(&mut self, numel: usize, label: &'static str) -> ImgResult<GpuTensorSlot> {
        let byte_len = checked_f32_bytes(numel, label)?;
        if numel == 0 {
            return Ok(self.push_slot(SlotEntry {
                buf: None,
                numel: 0,
                byte_len: 0,
                mappable_primary: self.runner.zero_copy,
                poolable: false,
            }));
        }
        let needed = align_up_copy(byte_len.max(COPY_ALIGN))?;
        self.runner.backend.check_storage_limit(needed)?;

        // Best-fit reuse from the dead-activation pool.
        let mut best: Option<(usize, u64)> = None;
        for (i, b) in self.free_pool.iter().enumerate() {
            if b.size >= needed && best.is_none_or(|(_, sz)| b.size < sz) {
                best = Some((i, b.size));
            }
        }
        if let Some((idx, sz)) = best {
            // Only reuse a >2x oversized buffer when cumulative `max_total_bytes`
            // cannot absorb a fresh allocation; when only `max_live_bytes` is tight,
            // let `ensure_headroom` flush and reclaim it instead of pinning it to a
            // tiny slot and starving subsequent uniforms or allocations.
            let tight_total =
                self.ledger.total_bytes().saturating_add(needed) > self.budget.max_total_bytes;
            if sz <= needed.saturating_mul(2) || tight_total {
                let buf = self.free_pool.swap_remove(idx);
                self.pool_reuses = self.pool_reuses.saturating_add(1);
                return Ok(self.push_slot(SlotEntry {
                    buf: Some(buf),
                    numel,
                    byte_len,
                    mappable_primary: self.runner.zero_copy,
                    poolable: true,
                }));
            }
        }

        self.ensure_headroom(needed)?;
        let buf = self.runner.backend.alloc_buffer(
            &self.ledger,
            label,
            needed,
            storage_handle_usage(self.runner.zero_copy),
            BufAllocOpts::STORAGE,
            &self.budget,
        )?;
        self.buffers_created = self.buffers_created.saturating_add(1);
        Ok(self.push_slot(SlotEntry {
            buf: Some(buf),
            numel,
            byte_len,
            mappable_primary: self.runner.zero_copy,
            poolable: true,
        }))
    }

    fn upload_uniform_words(&mut self, label: &str, words: &[u32]) -> ImgResult<TrackedGpuBuffer> {
        let byte_len = (words.len() as u64) * 4;
        let aligned = align_up_copy(byte_len.max(16))?;
        self.ensure_headroom(aligned)?;
        #[cfg(target_endian = "little")]
        let buf = self.runner.backend.upload_uniform_bytes(
            &self.ledger,
            label,
            bytemuck::cast_slice(words),
            &self.budget,
        )?;
        #[cfg(not(target_endian = "little"))]
        let buf = {
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            self.runner
                .backend
                .upload_uniform_bytes(&self.ledger, label, &bytes, &self.budget)?
        };
        self.buffers_created = self.buffers_created.saturating_add(1);
        self.has_pending_writes = true;
        Ok(buf)
    }

    fn clear_slot(&mut self, slot: GpuTensorSlot) -> ImgResult<()> {
        let entry = self.slots[slot.0].as_ref().ok_or_else(|| {
            ImgError::malformed(format!("missing slot {} for clear", slot.0), None)
        })?;
        let Some(buf) = entry.buf.as_ref() else {
            return Ok(());
        };
        let bytes = align_up_copy(entry.byte_len)?;
        let enc = self.encoder.get_or_insert_with(|| {
            self.runner
                .backend
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("libimg-tensor-encoder"),
                })
        });
        enc.clear_buffer(&buf.buffer, 0, Some(bytes));
        Ok(())
    }

    fn encode_pass(
        &mut self,
        pipe: &CompiledPipeline,
        label: &str,
        words: &[u32],
        ro: &[GpuTensorRef<'a>],
        dst: GpuTensorSlot,
        wg: [u32; 3],
    ) -> ImgResult<()> {
        self.encode_pass_rw(pipe, label, words, ro, &[dst], wg)
    }

    fn encode_pass_rw(
        &mut self,
        pipe: &CompiledPipeline,
        label: &str,
        words: &[u32],
        ro: &[GpuTensorRef<'a>],
        rw: &[GpuTensorSlot],
        wg: [u32; 3],
    ) -> ImgResult<()> {
        let uniform = self.upload_uniform_words(label, words)?;
        // Track immediately so an early error below cannot drop `uniform` before
        // its pending `queue.write_buffer` is flushed by `Drop` / `ensure_headroom`.
        let uniform_idx = self.uniforms.len();
        self.uniforms.push(uniform);
        let mut entries = Vec::with_capacity(ro.len() + rw.len() + 1);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: self.uniforms[uniform_idx].buffer.as_entire_binding(),
        });
        for (i, &r) in ro.iter().enumerate() {
            let binding = resolve_binding(&self.slots, r, label)?;
            entries.push(wgpu::BindGroupEntry {
                binding: (i + 1) as u32,
                resource: wgpu::BindingResource::Buffer(binding),
            });
        }
        for (j, &slot) in rw.iter().enumerate() {
            let dst_binding = resolve_binding(&self.slots, GpuTensorRef::Slot(slot), label)?;
            entries.push(wgpu::BindGroupEntry {
                binding: (ro.len() + 1 + j) as u32,
                resource: wgpu::BindingResource::Buffer(dst_binding),
            });
        }
        let bg = self
            .runner
            .backend
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipe.layout,
                entries: &entries,
            });
        let enc = self.encoder.get_or_insert_with(|| {
            self.runner
                .backend
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("libimg-tensor-encoder"),
                })
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg[0], wg[1], wg[2]);
        }
        self.ledger.record_dispatch();
        Ok(())
    }

    #[inline]
    fn max_wg_per_dim(&self) -> u32 {
        self.runner
            .backend
            .limits
            .max_compute_workgroups_per_dimension
            .max(1)
    }

    fn dispatch_conv2d(
        &mut self,
        input: GpuTensorRef<'a>,
        weight: GpuTensorRef<'a>,
        bias: Option<GpuTensorRef<'a>>,
        p: GpuConv2dParams,
    ) -> ImgResult<GpuTensorSlot> {
        let [n, cin, in_h, in_w] = p.input_nchw;
        let [kh, kw] = p.kernel;
        let [sh, sw] = p.stride;
        let [ph, pw] = p.padding;
        let [dh, dw] = p.dilation;
        if n == 0 || cin == 0 || p.cout == 0 || p.groups == 0 {
            return Err(ImgError::malformed(
                "Conv2d batch, cin, cout, and groups must be strictly positive",
                None,
            ));
        }
        if !cin.is_multiple_of(p.groups) || !p.cout.is_multiple_of(p.groups) {
            return Err(ImgError::malformed(
                format!(
                    "Conv2d groups ({}) must divide cin ({cin}) and cout ({})",
                    p.groups, p.cout
                ),
                None,
            ));
        }
        let cin_per_g = cin / p.groups;
        let cout_per_g = p.cout / p.groups;
        let out_h = conv_out_dim_u32(in_h, kh, sh, ph, dh, "height")?;
        let out_w = conv_out_dim_u32(in_w, kw, sw, pw, dw, "width")?;

        let in_numel = checked_prod_u32(&[n, cin, in_h, in_w], "conv2d_input")?;
        let w_numel = checked_prod_u32(&[p.cout, cin_per_g, kh, kw], "conv2d_weight")?;
        let out_numel =
            checked_prod_u32(&[n, p.cout, out_h as usize, out_w as usize], "conv2d_out")?;
        self.expect_numel(input, in_numel, "Conv2d input")?;
        self.expect_numel(weight, w_numel, "Conv2d weight")?;
        if let Some(b) = bias {
            self.expect_numel(b, p.cout, "Conv2d bias")?;
        }

        let dst = self.alloc_activation(out_numel, "libimg-tensor-conv2d-out")?;
        let pipe = self.runner.conv2d_pipe();
        let bias_ref = bias.unwrap_or(weight);
        let has_bias = u32::from(bias.is_some());
        let spatial = out_h * out_w;
        let cout_g_u = to_u32(cout_per_g, "conv2d_cout_per_g")?;
        let total_bg = to_u32(n * p.groups, "conv2d_batch_groups")?;
        let max_wg = self.max_wg_per_dim();

        for (oz, wg_z) in axis_chunks(total_bg, 1, max_wg) {
            for (oy, wg_y) in axis_chunks(cout_g_u, TENSOR_TILE_EDGE, max_wg) {
                for (ox, wg_x) in axis_chunks(spatial, TENSOR_TILE_EDGE, max_wg) {
                    let words = [
                        n as u32,
                        cin as u32,
                        in_h as u32,
                        in_w as u32,
                        p.cout as u32,
                        out_h,
                        out_w,
                        kh as u32,
                        kw as u32,
                        sh as u32,
                        sw as u32,
                        ph as u32,
                        pw as u32,
                        dh as u32,
                        dw as u32,
                        p.groups as u32,
                        has_bias,
                        ox,
                        oy,
                        oz,
                    ];
                    self.encode_pass(
                        pipe,
                        "libimg-tensor-conv2d",
                        &words,
                        &[input, weight, bias_ref],
                        dst,
                        [wg_x, wg_y, wg_z],
                    )?;
                }
            }
        }
        Ok(dst)
    }

    fn dispatch_depthwise_conv2d(
        &mut self,
        input: GpuTensorRef<'a>,
        weight: GpuTensorRef<'a>,
        bias: Option<GpuTensorRef<'a>>,
        p: GpuDepthwiseConv2dParams,
    ) -> ImgResult<GpuTensorSlot> {
        let [n, c, in_h, in_w] = p.input_nchw;
        let [kh, kw] = p.kernel;
        let [sh, sw] = p.stride;
        let [ph, pw] = p.padding;
        let [dh, dw] = p.dilation;
        if n == 0 || c == 0 {
            return Err(ImgError::malformed(
                "DepthwiseConv2d batch and channels must be strictly positive",
                None,
            ));
        }
        let out_h = conv_out_dim_u32(in_h, kh, sh, ph, dh, "height")?;
        let out_w = conv_out_dim_u32(in_w, kw, sw, pw, dw, "width")?;

        let in_numel = checked_prod_u32(&[n, c, in_h, in_w], "dwconv2d_input")?;
        let w_numel = checked_prod_u32(&[c, kh, kw], "dwconv2d_weight")?;
        let out_numel = checked_prod_u32(&[n, c, out_h as usize, out_w as usize], "dwconv2d_out")?;
        self.expect_numel(input, in_numel, "DepthwiseConv2d input")?;
        self.expect_numel(weight, w_numel, "DepthwiseConv2d weight")?;
        if let Some(b) = bias {
            self.expect_numel(b, c, "DepthwiseConv2d bias")?;
        }

        let dst = self.alloc_activation(out_numel, "libimg-tensor-dwconv2d-out")?;
        let pipe = self.runner.depthwise_conv2d_pipe();
        let bias_ref = bias.unwrap_or(weight);
        let has_bias = u32::from(bias.is_some());
        let [wx, wy] = self.runner.spatial_wg;
        let total_nc = (n * c) as u32;
        let max_wg = self.max_wg_per_dim();

        for (oz, wg_z) in axis_chunks(total_nc, 1, max_wg) {
            for (oy, wg_y) in axis_chunks(out_h, wy, max_wg) {
                for (ox, wg_x) in axis_chunks(out_w, wx, max_wg) {
                    let words = [
                        n as u32,
                        c as u32,
                        in_h as u32,
                        in_w as u32,
                        out_h,
                        out_w,
                        kh as u32,
                        kw as u32,
                        sh as u32,
                        sw as u32,
                        ph as u32,
                        pw as u32,
                        dh as u32,
                        dw as u32,
                        has_bias,
                        ox,
                        oy,
                        oz,
                        0,
                        0,
                    ];
                    self.encode_pass(
                        pipe,
                        "libimg-tensor-dwconv2d",
                        &words,
                        &[input, weight, bias_ref],
                        dst,
                        [wg_x, wg_y, wg_z],
                    )?;
                }
            }
        }
        Ok(dst)
    }

    fn dispatch_matmul(
        &mut self,
        a: GpuTensorRef<'a>,
        b: GpuTensorRef<'a>,
        bias: Option<GpuTensorRef<'a>>,
        p: GpuMatMulParams,
    ) -> ImgResult<GpuTensorSlot> {
        let a_numel = checked_prod_u32(&[p.batch, p.m, p.k], "matmul_a")?;
        let b_batch = if p.broadcast_b { 1 } else { p.batch };
        let b_numel = checked_prod_u32(&[b_batch, p.k, p.n], "matmul_b")?;
        let out_numel = checked_prod_u32(&[p.batch, p.m, p.n], "matmul_out")?;
        self.expect_numel(a, a_numel, "MatMul A")?;
        self.expect_numel(b, b_numel, "MatMul B")?;
        if let Some(br) = bias {
            self.expect_numel(br, p.n, "MatMul bias")?;
        }

        let dst = self.alloc_activation(out_numel, "libimg-tensor-matmul-out")?;
        if out_numel == 0 {
            return Ok(dst);
        }
        if p.k == 0 {
            let Some(br) = bias else {
                self.clear_slot(dst)?;
                return Ok(dst);
            };
            // Bind the non-empty bias as unused read-only placeholders for A/B
            // when `k == 0` so the kernel simply broadcasts `bias[col]`.
            return self.encode_matmul_chunks(br, br, br, true, p, dst);
        }

        let bias_ref = bias.unwrap_or(b);
        self.encode_matmul_chunks(a, b, bias_ref, bias.is_some(), p, dst)
    }

    fn encode_matmul_chunks(
        &mut self,
        a: GpuTensorRef<'a>,
        b: GpuTensorRef<'a>,
        bias_ref: GpuTensorRef<'a>,
        has_bias: bool,
        p: GpuMatMulParams,
        dst: GpuTensorSlot,
    ) -> ImgResult<GpuTensorSlot> {
        let pipe = self.runner.matmul_pipe();
        let b_stride = if p.broadcast_b { 0 } else { (p.k * p.n) as u32 };
        let max_wg = self.max_wg_per_dim();
        let batch_u = p.batch as u32;
        let m_u = p.m as u32;
        let n_u = p.n as u32;
        let k_u = p.k as u32;

        for (oz, wg_z) in axis_chunks(batch_u, 1, max_wg) {
            for (oy, wg_y) in axis_chunks(m_u, TENSOR_TILE_EDGE, max_wg) {
                for (ox, wg_x) in axis_chunks(n_u, TENSOR_TILE_EDGE, max_wg) {
                    let words = [
                        batch_u,
                        m_u,
                        n_u,
                        k_u,
                        u32::from(p.transpose_b),
                        u32::from(has_bias),
                        b_stride,
                        ox,
                        oy,
                        oz,
                        0,
                        0,
                    ];
                    self.encode_pass(
                        pipe,
                        "libimg-tensor-matmul",
                        &words,
                        &[a, b, bias_ref],
                        dst,
                        [wg_x, wg_y, wg_z],
                    )?;
                }
            }
        }
        Ok(dst)
    }

    fn dispatch_folded_bn(
        &mut self,
        input: GpuTensorRef<'a>,
        scale: GpuTensorRef<'a>,
        shift: GpuTensorRef<'a>,
        [batch, channels, plane]: [usize; 3],
    ) -> ImgResult<GpuTensorSlot> {
        if channels == 0 {
            return Err(ImgError::malformed(
                "FoldedBatchNorm channels must be strictly positive",
                None,
            ));
        }
        let total = checked_prod_u32(&[batch, channels, plane], "folded_bn_input")?;
        self.expect_numel(input, total, "FoldedBatchNorm input")?;
        self.expect_numel(scale, channels, "FoldedBatchNorm scale")?;
        self.expect_numel(shift, channels, "FoldedBatchNorm shift")?;

        let dst = self.alloc_activation(total, "libimg-tensor-folded-bn-out")?;
        if total == 0 {
            return Ok(dst);
        }
        let pipe = self.runner.folded_bn_pipe();
        let total_u = total as u32;
        let max_wg = self.max_wg_per_dim();
        for (base_idx, wg_x) in axis_chunks(total_u, TENSOR_WORKGROUP_1D, max_wg) {
            let words = [total_u, channels as u32, plane as u32, base_idx];
            self.encode_pass(
                pipe,
                "libimg-tensor-folded-bn",
                &words,
                &[input, scale, shift],
                dst,
                [wg_x, 1, 1],
            )?;
        }
        Ok(dst)
    }

    fn dispatch_layer_norm(
        &mut self,
        input: GpuTensorRef<'a>,
        weight: Option<GpuTensorRef<'a>>,
        bias: Option<GpuTensorRef<'a>>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> ImgResult<GpuTensorSlot> {
        if dim == 0 {
            return Err(ImgError::malformed(
                "LayerNorm normalized axis must be non-zero",
                None,
            ));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(ImgError::malformed(
                format!("LayerNorm eps must be finite and > 0, got {eps}"),
                None,
            ));
        }
        let total = checked_prod_u32(&[rows, dim], "layer_norm_input")?;
        self.expect_numel(input, total, "LayerNorm input")?;
        if let Some(w) = weight {
            self.expect_numel(w, dim, "LayerNorm weight")?;
        }
        if let Some(b) = bias {
            self.expect_numel(b, dim, "LayerNorm bias")?;
        }

        let dst = self.alloc_activation(total, "libimg-tensor-layer-norm-out")?;
        if total == 0 {
            return Ok(dst);
        }
        let pipe = self.runner.layer_norm_pipe();
        let w_ref = weight.unwrap_or(input);
        let b_ref = bias.unwrap_or(input);
        let rows_u = rows as u32;
        let max_wg = self.max_wg_per_dim();
        for (base_row, wg_x) in axis_chunks(rows_u, 1, max_wg) {
            let words = [
                rows_u,
                dim as u32,
                u32::from(weight.is_some()),
                u32::from(bias.is_some()),
                eps.to_bits(),
                base_row,
                0,
                0,
            ];
            self.encode_pass(
                pipe,
                "libimg-tensor-layer-norm",
                &words,
                &[input, w_ref, b_ref],
                dst,
                [wg_x, 1, 1],
            )?;
        }
        Ok(dst)
    }

    fn dispatch_activation(
        &mut self,
        input: GpuTensorRef<'a>,
        kind: GpuActivation,
    ) -> ImgResult<GpuTensorSlot> {
        let total = self.ref_numel(input)?;
        let total_u = to_u32(total, "activation_total")?;
        let dst = self.alloc_activation(total, "libimg-tensor-activation-out")?;
        if total == 0 {
            return Ok(dst);
        }
        let pipe = self.runner.activation_pipe();
        let max_wg = self.max_wg_per_dim();
        for (base_idx, wg_x) in axis_chunks(total_u, TENSOR_WORKGROUP_1D, max_wg) {
            let words = [total_u, kind.mode_code(), base_idx, 0];
            self.encode_pass(
                pipe,
                "libimg-tensor-activation",
                &words,
                &[input],
                dst,
                [wg_x, 1, 1],
            )?;
        }
        Ok(dst)
    }

    fn dispatch_max_pool2d(
        &mut self,
        input: GpuTensorRef<'a>,
        p: GpuPool2dParams,
    ) -> ImgResult<GpuTensorSlot> {
        let [n, c, in_h, in_w] = p.input_nchw;
        let [kh, kw] = p.kernel;
        let [sh, sw] = p.stride;
        let [ph, pw] = p.padding;
        if kh == 0 || kw == 0 || sh == 0 || sw == 0 {
            return Err(ImgError::malformed(
                "MaxPool2d kernel and stride must be strictly positive",
                None,
            ));
        }
        if ph >= kh || pw >= kw {
            return Err(ImgError::malformed(
                format!(
                    "MaxPool2d padding {:?} must be strictly smaller than kernel {:?}",
                    p.padding, p.kernel
                ),
                None,
            ));
        }
        let out_h = conv_out_dim_u32(in_h, kh, sh, ph, 1, "height")?;
        let out_w = conv_out_dim_u32(in_w, kw, sw, pw, 1, "width")?;
        let in_numel = checked_prod_u32(&[n, c, in_h, in_w], "max_pool2d_input")?;
        let out_numel =
            checked_prod_u32(&[n, c, out_h as usize, out_w as usize], "max_pool2d_out")?;
        self.expect_numel(input, in_numel, "MaxPool2d input")?;

        let dst = self.alloc_activation(out_numel, "libimg-tensor-max-pool2d-out")?;
        if out_numel == 0 {
            return Ok(dst);
        }
        let pipe = self.runner.max_pool2d_pipe();
        let [wx, wy] = self.runner.spatial_wg;
        let total_nc = (n * c) as u32;
        let max_wg = self.max_wg_per_dim();
        for (oz, wg_z) in axis_chunks(total_nc, 1, max_wg) {
            for (oy, wg_y) in axis_chunks(out_h, wy, max_wg) {
                for (ox, wg_x) in axis_chunks(out_w, wx, max_wg) {
                    let words = [
                        total_nc,
                        in_h as u32,
                        in_w as u32,
                        out_h,
                        out_w,
                        kh as u32,
                        kw as u32,
                        sh as u32,
                        sw as u32,
                        ph as u32,
                        pw as u32,
                        ox,
                        oy,
                        oz,
                        0,
                        0,
                    ];
                    self.encode_pass(
                        pipe,
                        "libimg-tensor-max-pool2d",
                        &words,
                        &[input],
                        dst,
                        [wg_x, wg_y, wg_z],
                    )?;
                }
            }
        }
        Ok(dst)
    }

    fn dispatch_upsample_2x(
        &mut self,
        input: GpuTensorRef<'a>,
        [n, c, in_h, in_w]: [usize; 4],
    ) -> ImgResult<GpuTensorSlot> {
        let out_h = in_h
            .checked_mul(2)
            .ok_or_else(|| ImgError::overflow("upsample2x_h", Some(in_h as u64), Some(2)))?;
        let out_w = in_w
            .checked_mul(2)
            .ok_or_else(|| ImgError::overflow("upsample2x_w", Some(in_w as u64), Some(2)))?;
        let in_numel = checked_prod_u32(&[n, c, in_h, in_w], "upsample2x_input")?;
        let out_numel = checked_prod_u32(&[n, c, out_h, out_w], "upsample2x_out")?;
        self.expect_numel(input, in_numel, "UpsampleNearest2x input")?;

        let dst = self.alloc_activation(out_numel, "libimg-tensor-upsample-2x-out")?;
        if out_numel == 0 {
            return Ok(dst);
        }
        let pipe = self.runner.upsample_2x_pipe();
        let [wx, wy] = self.runner.spatial_wg;
        let total_nc = (n * c) as u32;
        let out_h_u = out_h as u32;
        let out_w_u = out_w as u32;
        let max_wg = self.max_wg_per_dim();
        for (oz, wg_z) in axis_chunks(total_nc, 1, max_wg) {
            for (oy, wg_y) in axis_chunks(out_h_u, wy, max_wg) {
                for (ox, wg_x) in axis_chunks(out_w_u, wx, max_wg) {
                    let words = [
                        total_nc,
                        in_h as u32,
                        in_w as u32,
                        out_h_u,
                        out_w_u,
                        ox,
                        oy,
                        oz,
                    ];
                    self.encode_pass(
                        pipe,
                        "libimg-tensor-upsample-2x",
                        &words,
                        &[input],
                        dst,
                        [wg_x, wg_y, wg_z],
                    )?;
                }
            }
        }
        Ok(dst)
    }

    fn dispatch_global_avg_pool(
        &mut self,
        input: GpuTensorRef<'a>,
        [n, c, h, w]: [usize; 4],
    ) -> ImgResult<GpuTensorSlot> {
        if h == 0 || w == 0 {
            return Err(ImgError::malformed(
                "GlobalAvgPool spatial dimensions must be strictly positive",
                None,
            ));
        }
        let in_numel = checked_prod_u32(&[n, c, h, w], "global_avg_pool_input")?;
        let planes = checked_prod_u32(&[n, c], "global_avg_pool_out")?;
        self.expect_numel(input, in_numel, "GlobalAvgPool input")?;

        let dst = self.alloc_activation(planes, "libimg-tensor-gap-out")?;
        if planes == 0 {
            return Ok(dst);
        }
        let pipe = self.runner.global_avg_pool_pipe();
        let planes_u = planes as u32;
        let plane_len_u = (h * w) as u32;
        let max_wg = self.max_wg_per_dim();
        for (base_plane, wg_x) in axis_chunks(planes_u, 1, max_wg) {
            let words = [planes_u, plane_len_u, base_plane, 0];
            self.encode_pass(
                pipe,
                "libimg-tensor-global-avg-pool",
                &words,
                &[input],
                dst,
                [wg_x, 1, 1],
            )?;
        }
        Ok(dst)
    }

    fn dispatch_softmax(
        &mut self,
        input: GpuTensorRef<'a>,
        outer: usize,
        axis_len: usize,
        inner: usize,
    ) -> ImgResult<GpuTensorSlot> {
        if axis_len == 0 {
            return Err(ImgError::malformed(
                "Softmax axis length must be strictly positive",
                None,
            ));
        }
        let total = checked_prod_u32(&[outer, axis_len, inner], "softmax_input")?;
        self.expect_numel(input, total, "Softmax input")?;

        let dst = self.alloc_activation(total, "libimg-tensor-softmax-out")?;
        if total == 0 {
            return Ok(dst);
        }
        let pipe = self.runner.softmax_pipe();
        let total_slices = (outer * inner) as u32;
        let max_wg = self.max_wg_per_dim();
        for (base_slice, wg_x) in axis_chunks(total_slices, 1, max_wg) {
            let words = [total_slices, axis_len as u32, inner as u32, base_slice];
            self.encode_pass(
                pipe,
                "libimg-tensor-softmax",
                &words,
                &[input],
                dst,
                [wg_x, 1, 1],
            )?;
        }
        Ok(dst)
    }

    fn dispatch_add(
        &mut self,
        a: GpuTensorRef<'a>,
        b: GpuTensorRef<'a>,
    ) -> ImgResult<GpuTensorSlot> {
        let total = self.ref_numel(a)?;
        self.expect_numel(b, total, "Add B")?;
        let total_u = to_u32(total, "add_total")?;

        let dst = self.alloc_activation(total, "libimg-tensor-add-out")?;
        if total == 0 {
            return Ok(dst);
        }
        let pipe = self.runner.add_pipe();
        let max_wg = self.max_wg_per_dim();
        for (base_idx, wg_x) in axis_chunks(total_u, TENSOR_WORKGROUP_1D, max_wg) {
            let words = [total_u, base_idx, 0, 0];
            self.encode_pass(
                pipe,
                "libimg-tensor-add",
                &words,
                &[a, b],
                dst,
                [wg_x, 1, 1],
            )?;
        }
        Ok(dst)
    }

    fn dispatch_concat(
        &mut self,
        inputs: &[GpuConcatInput<'a>],
        outer: usize,
        inner: usize,
    ) -> ImgResult<GpuTensorSlot> {
        if inputs.is_empty() {
            return Err(ImgError::malformed(
                "Concat requires at least one input tensor",
                None,
            ));
        }
        let mut out_axis = 0usize;
        for item in inputs {
            let expected = checked_prod_u32(&[outer, item.axis_len, inner], "concat_input")?;
            self.expect_numel(item.tensor, expected, "Concat input")?;
            out_axis = out_axis.checked_add(item.axis_len).ok_or_else(|| {
                ImgError::overflow(
                    "concat_axis_len",
                    Some(out_axis as u64),
                    Some(item.axis_len as u64),
                )
            })?;
        }
        let out_numel = checked_prod_u32(&[outer, out_axis, inner], "concat_out")?;
        let dst = self.alloc_activation(out_numel, "libimg-tensor-concat-out")?;
        if out_numel == 0 {
            return Ok(dst);
        }

        let pipe = self.runner.concat_pipe();
        let out_block = (out_axis * inner) as u32;
        let max_wg = self.max_wg_per_dim();
        let mut dst_offset = 0u32;
        for item in inputs {
            if item.axis_len == 0 {
                continue;
            }
            let src_span = (item.axis_len * inner) as u32;
            let total_src = (outer as u32) * src_span;
            for (base_idx, wg_x) in axis_chunks(total_src, TENSOR_WORKGROUP_1D, max_wg) {
                let words = [
                    total_src, src_span, out_block, dst_offset, base_idx, 0, 0, 0,
                ];
                self.encode_pass(
                    pipe,
                    "libimg-tensor-concat",
                    &words,
                    &[item.tensor],
                    dst,
                    [wg_x, 1, 1],
                )?;
            }
            dst_offset += src_span;
        }
        Ok(dst)
    }

    fn dispatch_cosine(
        &mut self,
        queries: GpuTensorRef<'a>,
        matrix: GpuTensorRef<'a>,
        p: GpuCosineParams,
    ) -> ImgResult<GpuTensorSlot> {
        let (q_numel, m_numel, out_numel) = validate_cosine_dims(p)?;
        self.expect_numel(queries, q_numel, "CosineSimilarity queries")?;
        self.expect_numel(matrix, m_numel, "CosineSimilarity matrix")?;

        if out_numel == 0 {
            return self.alloc_activation(0, "libimg-tensor-cosine-out");
        }
        if p.dim == 0 {
            return match p.mode {
                GpuCosineMode::PreNormalized => {
                    let dst = self.alloc_activation(out_numel, "libimg-tensor-cosine-out")?;
                    self.clear_slot(dst)?;
                    Ok(dst)
                }
                GpuCosineMode::Normalize => {
                    let byte_len = checked_f32_bytes(out_numel, "cosine_nan_out")?;
                    let aligned = align_up_copy(byte_len.max(COPY_ALIGN))?;
                    self.runner.backend.check_storage_limit(aligned)?;
                    self.ensure_headroom(aligned)?;
                    let nans = vec![f32::from_bits(CANON_QNAN_BITS); out_numel];
                    self.upload_f32(&nans)
                }
            };
        }

        let dst = self.alloc_activation(out_numel, "libimg-tensor-cosine-out")?;
        let pipe = self.runner.cosine_pipe();
        let normalize = u32::from(p.mode == GpuCosineMode::Normalize);
        let q_u = p.num_queries as u32;
        let r_u = p.rows as u32;
        let d_u = p.dim as u32;
        let max_wg = self.max_wg_per_dim();
        for (base_q, wg_y) in axis_chunks(q_u, 1, max_wg) {
            for (base_r, wg_x) in axis_chunks(r_u, TENSOR_WORKGROUP_1D, max_wg) {
                let words = [q_u, r_u, d_u, normalize, base_r, base_q, 0, 0];
                self.encode_pass(
                    pipe,
                    "libimg-tensor-cosine",
                    &words,
                    &[queries, matrix],
                    dst,
                    [wg_x, wg_y, 1],
                )?;
            }
        }
        Ok(dst)
    }

    fn dispatch_warp(
        &mut self,
        src: GpuTensorRef<'a>,
        p: GpuWarpRgbToNchwParams,
    ) -> ImgResult<GpuTensorSlot> {
        let (src_numel, out_numel) = validate_warp_dims(p, &self.budget)?;
        self.expect_numel(src, src_numel, "WarpRgbToNchw src")?;

        let dst = self.alloc_activation(out_numel, "libimg-tensor-warp-out")?;
        let pipe = self.runner.warp_pipe();
        let [a, b, tx, c, d, ty] = p.inv_affine;
        let (a_hi, a_lo) = split_f64_hi_lo(a);
        let (b_hi, b_lo) = split_f64_hi_lo(b);
        let (c_hi, c_lo) = split_f64_hi_lo(c);
        let (d_hi, d_lo) = split_f64_hi_lo(d);
        let (tx_i, tx_f) = split_translation(tx, p.src_width, p.border);
        let (ty_i, ty_f) = split_translation(ty, p.src_height, p.border);
        let filter_mode = match p.filter {
            GpuWarpFilter::Bilinear => 0u32,
            GpuWarpFilter::Nearest => 1u32,
        };
        let border_mode = match p.border {
            BorderMode::Clamp => 0u32,
            BorderMode::Zero => 1u32,
            BorderMode::Reflect => 2u32,
        };
        let inv_std = [1.0 / p.std[0], 1.0 / p.std[1], 1.0 / p.std[2]];
        let [wx, wy] = self.runner.spatial_wg;
        let max_wg = self.max_wg_per_dim();

        for (oy, wg_y) in axis_chunks(p.out_height, wy, max_wg) {
            for (ox, wg_x) in axis_chunks(p.out_width, wx, max_wg) {
                let words = [
                    p.src_width,
                    p.src_height,
                    p.src_channels,
                    p.out_width,
                    p.out_height,
                    filter_mode,
                    border_mode,
                    u32::from(p.swap_rb),
                    ox,
                    oy,
                    tx_i as u32,
                    ty_i as u32,
                    a_hi.to_bits(),
                    a_lo.to_bits(),
                    b_hi.to_bits(),
                    b_lo.to_bits(),
                    c_hi.to_bits(),
                    c_lo.to_bits(),
                    d_hi.to_bits(),
                    d_lo.to_bits(),
                    tx_f.to_bits(),
                    ty_f.to_bits(),
                    p.mean[0].to_bits(),
                    p.mean[1].to_bits(),
                    p.mean[2].to_bits(),
                    inv_std[0].to_bits(),
                    inv_std[1].to_bits(),
                    inv_std[2].to_bits(),
                    p.fill_rgb[0].to_bits(),
                    p.fill_rgb[1].to_bits(),
                    p.fill_rgb[2].to_bits(),
                    0,
                ];
                self.encode_pass(
                    pipe,
                    "libimg-tensor-warp-rgb-to-nchw",
                    &words,
                    &[src],
                    dst,
                    [wg_x, wg_y, 1],
                )?;
            }
        }
        Ok(dst)
    }

    fn dispatch_embedding_lookup(
        &mut self,
        indices: GpuTensorRef<'a>,
        table: GpuTensorRef<'a>,
        pos_table: Option<GpuTensorRef<'a>>,
        p: GpuEmbeddingLookupParams,
    ) -> ImgResult<GpuTensorSlot> {
        if p.table_rows == 0 || p.row_dim == 0 || p.table_rows > TENSOR_MAX_EXACT_F32_INDEX as usize
        {
            return Err(ImgError::malformed(
                format!(
                    "EmbeddingLookup requires table_rows in 1..={TENSOR_MAX_EXACT_F32_INDEX} and row_dim >= 1, got [{}, {}]",
                    p.table_rows, p.row_dim
                ),
                None,
            ));
        }
        if p.num_indices > 0 && (p.seq_len == 0 || !p.num_indices.is_multiple_of(p.seq_len)) {
            return Err(ImgError::malformed(
                format!(
                    "EmbeddingLookup num_indices ({}) must be a multiple of non-zero seq_len ({})",
                    p.num_indices, p.seq_len
                ),
                None,
            ));
        }
        let table_numel = checked_prod_u32(&[p.table_rows, p.row_dim], "embedding_table")?;
        let out_numel = checked_prod_u32(&[p.num_indices, p.row_dim], "embedding_out")?;
        self.expect_numel(indices, p.num_indices, "EmbeddingLookup indices")?;
        self.expect_numel(table, table_numel, "EmbeddingLookup table")?;

        match (pos_table, p.pos_rows) {
            (Some(pt), Some(pos_rows)) => {
                if pos_rows == 0 {
                    return Err(ImgError::malformed(
                        "EmbeddingLookup pos_rows must be strictly positive",
                        None,
                    ));
                }
                if p.seq_len > pos_rows {
                    return Err(ImgError::malformed_bounds(
                        format!(
                            "EmbeddingLookup sequence length ({}) exceeds positional table rows ({pos_rows})",
                            p.seq_len
                        ),
                        None,
                        pos_rows as u64,
                        p.seq_len as u64,
                    ));
                }
                let pos_numel = checked_prod_u32(&[pos_rows, p.row_dim], "embedding_pos_table")?;
                self.expect_numel(pt, pos_numel, "EmbeddingLookup pos_table")?;
            }
            (None, None) => {}
            _ => {
                return Err(ImgError::malformed(
                    "EmbeddingLookup pos_table and params.pos_rows must both be Some or both None",
                    None,
                ));
            }
        }

        if out_numel == 0 {
            return self.alloc_activation(0, "libimg-tensor-embedding-out");
        }

        let status = match self.status_slot {
            Some(s) => s,
            None => {
                let s = self.alloc_activation(1, "libimg-tensor-embedding-status")?;
                self.clear_slot(s)?;
                self.status_slot = Some(s);
                s
            }
        };
        let dst = self.alloc_activation(out_numel, "libimg-tensor-embedding-out")?;
        let pipe = self.runner.embedding_lookup_pipe();
        let pos_ref = pos_table.unwrap_or(table);
        let has_pos = u32::from(pos_table.is_some());
        let total_out_u = to_u32(out_numel, "embedding_total_out")?;
        let table_rows_u = to_u32(p.table_rows, "embedding_table_rows")?;
        let row_dim_u = to_u32(p.row_dim, "embedding_row_dim")?;
        let seq_len_u = to_u32(p.seq_len, "embedding_seq_len")?;
        let max_wg = self.max_wg_per_dim();

        for (base_idx, wg_x) in axis_chunks(total_out_u, TENSOR_WORKGROUP_1D, max_wg) {
            let words = [
                total_out_u,
                table_rows_u,
                row_dim_u,
                seq_len_u,
                has_pos,
                base_idx,
                0,
                0,
            ];
            self.encode_pass_rw(
                pipe,
                "libimg-tensor-embedding-lookup",
                &words,
                &[indices, table, pos_ref],
                &[dst, status],
                [wg_x, 1, 1],
            )?;
        }
        Ok(dst)
    }

    fn dispatch_sdpa(
        &mut self,
        q: GpuTensorRef<'a>,
        k: GpuTensorRef<'a>,
        v: GpuTensorRef<'a>,
        p: GpuAttentionParams,
    ) -> ImgResult<GpuTensorSlot> {
        if p.num_heads == 0 || p.head_dim_k == 0 || p.head_dim_v == 0 {
            return Err(ImgError::malformed(
                "ScaledDotProductAttention num_heads, head_dim_k, and head_dim_v must be strictly positive",
                None,
            ));
        }
        if p.seq_q > 0 && p.seq_k == 0 {
            return Err(ImgError::malformed(
                "ScaledDotProductAttention key/value sequence length must be > 0 when query length > 0",
                None,
            ));
        }
        let scale = match p.scale {
            Some(s) => {
                if !s.is_finite() || s <= 0.0 {
                    return Err(ImgError::malformed(
                        format!("ScaledDotProductAttention scale must be finite and > 0, got {s}"),
                        None,
                    ));
                }
                s
            }
            None => (1.0 / (p.head_dim_k as f64).sqrt()) as f32,
        };

        let q_numel = checked_prod_u32(&[p.batch, p.num_heads, p.seq_q, p.head_dim_k], "sdpa_q")?;
        let k_numel = checked_prod_u32(&[p.batch, p.num_heads, p.seq_k, p.head_dim_k], "sdpa_k")?;
        let v_numel = checked_prod_u32(&[p.batch, p.num_heads, p.seq_k, p.head_dim_v], "sdpa_v")?;
        let out_numel =
            checked_prod_u32(&[p.batch, p.num_heads, p.seq_q, p.head_dim_v], "sdpa_out")?;
        self.expect_numel(q, q_numel, "ScaledDotProductAttention Q")?;
        self.expect_numel(k, k_numel, "ScaledDotProductAttention K")?;
        self.expect_numel(v, v_numel, "ScaledDotProductAttention V")?;

        let dst = self.alloc_activation(out_numel, "libimg-tensor-sdpa-out")?;
        if out_numel == 0 {
            return Ok(dst);
        }

        let total_rows = checked_prod_u32(&[p.batch, p.num_heads, p.seq_q], "sdpa_rows")?;
        let total_rows_u = to_u32(total_rows, "sdpa_rows")?;
        let flags = u32::from(p.causal) | (u32::from(p.head_major) << 1);
        let pipe = self.runner.sdpa_pipe();
        let max_wg = self.max_wg_per_dim();
        for (base_row, wg_x) in axis_chunks(total_rows_u, 1, max_wg) {
            let words = [
                total_rows_u,
                base_row,
                p.num_heads as u32,
                p.seq_q as u32,
                p.seq_k as u32,
                p.head_dim_k as u32,
                p.head_dim_v as u32,
                flags,
                scale.to_bits(),
                0,
                0,
                0,
            ];
            self.encode_pass(
                pipe,
                "libimg-tensor-sdpa",
                &words,
                &[q, k, v],
                dst,
                [wg_x, 1, 1],
            )?;
        }
        Ok(dst)
    }
}

fn resolve_binding<'b>(
    slots: &'b [Option<SlotEntry>],
    r: GpuTensorRef<'b>,
    label: &str,
) -> ImgResult<wgpu::BufferBinding<'b>> {
    let (buf, byte_len) = match r {
        GpuTensorRef::Slot(s) => {
            let entry = slots.get(s.0).and_then(Option::as_ref).ok_or_else(|| {
                ImgError::malformed(format!("{label}: missing GpuTensorSlot({})", s.0), None)
            })?;
            let b = entry.buf.as_ref().ok_or_else(|| {
                ImgError::malformed(format!("{label}: cannot bind empty GpuTensorSlot"), None)
            })?;
            (&b.buffer, entry.byte_len)
        }
        GpuTensorRef::External(ext) => {
            let b = ext.buf.as_ref().ok_or_else(|| {
                ImgError::malformed(format!("{label}: cannot bind empty GpuTensorBuffer"), None)
            })?;
            (&b.buffer, ext.byte_len)
        }
    };
    Ok(wgpu::BufferBinding {
        buffer: buf,
        offset: 0,
        size: NonZeroU64::new(byte_len.max(COPY_ALIGN)),
    })
}

#[inline]
fn split_f64_hi_lo(v: f64) -> (f32, f32) {
    let hi = v as f32;
    if !hi.is_finite() {
        return (hi, 0.0);
    }
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}

#[inline]
fn split_translation(v: f64, len: u32, border: BorderMode) -> (i32, f32) {
    if v.abs() <= WARP_COORD_LIMIT_F64 {
        let fl = v.floor();
        return (fl as i32, (v - fl) as f32);
    }
    if border == BorderMode::Reflect && len > 1 {
        let period = 2.0 * f64::from(len - 1);
        let reduced = v.rem_euclid(period);
        let fl = reduced.floor();
        return (fl as i32, (reduced - fl) as f32);
    }
    let clamped = v.clamp(-WARP_COORD_LIMIT_F64, WARP_COORD_LIMIT_F64);
    (clamped as i32, 0.0)
}

fn to_u32(v: usize, label: &'static str) -> ImgResult<u32> {
    u32::try_from(v)
        .map_err(|_| ImgError::overflow(label, Some(v as u64), Some(u64::from(u32::MAX))))
}

fn usize_from_u64(v: u64, label: &'static str) -> ImgResult<usize> {
    usize::try_from(v).map_err(|_| ImgError::overflow(label, Some(v), None))
}

fn checked_f32_bytes(numel: usize, label: &'static str) -> ImgResult<u64> {
    let _ = to_u32(numel, label)?;
    (numel as u64)
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow(label, Some(numel as u64), Some(4)))
}

/// Checked product of `dims` fitting in both `usize` and `u32` (for WGSL 32-bit
/// indexing). Returns `Ok(0)` immediately if any dimension is `0` so
/// zero-element shapes never overflow intermediate products on 32-bit targets.
fn checked_prod_u32(dims: &[usize], label: &'static str) -> ImgResult<usize> {
    if dims.contains(&0) {
        return Ok(0);
    }
    let mut acc = 1u64;
    for &d in dims {
        acc = acc
            .checked_mul(d as u64)
            .ok_or_else(|| ImgError::overflow(label, Some(acc), Some(d as u64)))?;
        if acc > u64::from(u32::MAX) {
            return Err(ImgError::overflow(
                label,
                Some(acc),
                Some(u64::from(u32::MAX)),
            ));
        }
    }
    usize_from_u64(acc, label)
}

fn conv_out_dim_u32(
    in_d: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    axis: &str,
) -> ImgResult<u32> {
    if in_d == 0 || k == 0 || stride == 0 || dilation == 0 {
        return Err(ImgError::malformed(
            format!("spatial {axis}, kernel, stride, and dilation must be strictly positive"),
            None,
        ));
    }
    let in_u = to_u32(in_d, "conv_in_dim")?;
    let k_u = to_u32(k, "conv_kernel")?;
    let s_u = to_u32(stride, "conv_stride")?;
    let p_u = to_u32(pad, "conv_pad")?;
    let d_u = to_u32(dilation, "conv_dilation")?;
    let eff_k = (k_u - 1)
        .checked_mul(d_u)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            ImgError::overflow(
                "conv_effective_kernel",
                Some(u64::from(k_u)),
                Some(u64::from(d_u)),
            )
        })?;
    let padded = p_u
        .checked_mul(2)
        .and_then(|v| v.checked_add(in_u))
        .ok_or_else(|| {
            ImgError::overflow(
                "conv_padded_dim",
                Some(u64::from(in_u)),
                Some(u64::from(p_u)),
            )
        })?;
    if padded < eff_k {
        return Err(ImgError::malformed(
            format!("padded {axis} ({padded}) is smaller than effective kernel size ({eff_k})"),
            None,
        ));
    }
    Ok((padded - eff_k) / s_u + 1)
}

/// Partition `[0, extent)` into `(offset, workgroups)` chunks respecting
/// `max_wg` (`max_compute_workgroups_per_dimension`).
fn axis_chunks(extent: u32, wg_size: u32, max_wg: u32) -> Vec<(u32, u32)> {
    if extent == 0 {
        return Vec::new();
    }
    let ws = wg_size.max(1);
    let max_wg_safe = max_wg.max(1).min(u32::MAX / ws).max(1);
    let max_span = max_wg_safe * ws;
    let mut out = Vec::new();
    let mut off = 0u32;
    while off < extent {
        let span = (extent - off).min(max_span);
        let wg = span.div_ceil(ws);
        out.push((off, wg));
        off = off.saturating_add(span);
    }
    out
}

fn bytes_to_f32_vec(raw: &[u8], numel: usize) -> ImgResult<Vec<f32>> {
    let expected = numel
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("bytes_to_f32_vec", Some(numel as u64), Some(4)))?;
    if raw.len() != expected {
        return Err(ImgError::malformed_bounds(
            "tensor f32 readback byte length mismatch",
            None,
            expected as u64,
            raw.len() as u64,
        ));
    }
    #[cfg(target_endian = "little")]
    if let Ok(typed) = bytemuck::try_cast_slice::<u8, f32>(raw) {
        return Ok(typed.to_vec());
    }
    let mut out = Vec::with_capacity(numel);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn check_numel_eq(got: usize, expected: usize, label: &str) -> ImgResult<()> {
    if got != expected {
        return Err(ImgError::malformed_bounds(
            format!("{label} element count mismatch"),
            None,
            expected as u64,
            got as u64,
        ));
    }
    Ok(())
}

fn validate_cosine_dims(p: GpuCosineParams) -> ImgResult<(usize, usize, usize)> {
    let q_numel = checked_prod_u32(&[p.num_queries, p.dim], "cosine_queries")?;
    let m_numel = checked_prod_u32(&[p.rows, p.dim], "cosine_matrix")?;
    let out_numel = checked_prod_u32(&[p.num_queries, p.rows], "cosine_out")?;
    Ok((q_numel, m_numel, out_numel))
}

fn validate_warp_dims(
    p: GpuWarpRgbToNchwParams,
    budget: &ResourceBudget,
) -> ImgResult<(usize, usize)> {
    p.validate()?;
    let _ = budget.check_dimensions(p.src_width, p.src_height)?;
    let _ = budget.check_dimensions(p.out_width, p.out_height)?;
    let src_numel = checked_prod_u32(
        &[
            p.src_width as usize,
            p.src_height as usize,
            p.src_channels as usize,
        ],
        "warp_src",
    )?;
    let out_numel = checked_prod_u32(
        &[3, p.out_height as usize, p.out_width as usize],
        "warp_out",
    )?;
    Ok((src_numel, out_numel))
}
