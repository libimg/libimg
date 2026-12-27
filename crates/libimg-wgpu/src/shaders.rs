//! Static WGSL compute shaders and baseline-WebGPU `naga` validation.

use libimg_core::{ImgError, ImgResult};
use naga::valid::{Capabilities, ValidationFlags, Validator};

/// Canonical 2D compute workgroup edge (`16x16 = 256` invocations per workgroup).
pub const WORKGROUP_EDGE_2D: u32 = 16;

/// Baseline WebGPU compute workgroup shared-memory ceiling (`16 KiB`) honored by every
/// built-in `var<workgroup>` shader.
pub const MAX_WORKGROUP_STORAGE_BYTES: u32 = 16_384;

/// Maximum 1D convolution radius served from the `var<workgroup>` shared-memory tile
/// (`(16 + 2 * 20) * 16 * 16 + 41 * 4 = 14,500 B <= 16,384 B`); larger radii up to `512`
/// fall back to direct global-memory reads in uniform control flow.
pub const MAX_SHARED_CONVOLVE_RADIUS: u32 = 20;

/// Packed `u8` (RGBA8 or RGB8) -> normalized `[0.0, 1.0]` `vec4<f32>` compute kernel.
///
/// `params.dims`: `(width, height, channels, 0)` where `channels` is `4u` (RGBA8 little-endian
/// `0xAABBGGRR` words) or `3u` (tightly packed RGB8 bytes in little-endian `u32` words, `a = 1.0`).
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)` in pixels for chunked large-dimension dispatch.
pub const RGBA_U8_TO_F32_WGSL: &str = r#"
struct U8ToF32Params {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: U8ToF32Params;
@group(0) @binding(1) var<storage, read> src_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

const INV_255: f32 = 1.0 / 255.0;

fn load_u8(byte_idx: u32) -> u32 {
    let word = src_words[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

@compute @workgroup_size(16, 16, 1)
fn rgba_u8_to_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= params.dims.x || y >= params.dims.y) {
        return;
    }
    let idx = y * params.dims.x + x;
    if (params.dims.z == 3u) {
        let b0 = idx * 3u;
        let r = f32(load_u8(b0)) * INV_255;
        let g = f32(load_u8(b0 + 1u)) * INV_255;
        let b = f32(load_u8(b0 + 2u)) * INV_255;
        dst_rgba[idx] = vec4<f32>(r, g, b, 1.0);
    } else {
        let packed = src_words[idx];
        let r = f32(packed & 0xffu) * INV_255;
        let g = f32((packed >> 8u) & 0xffu) * INV_255;
        let b = f32((packed >> 16u) & 0xffu) * INV_255;
        let a = f32((packed >> 24u) & 0xffu) * INV_255;
        dst_rgba[idx] = vec4<f32>(r, g, b, a);
    }
}
"#;

/// Fused pointwise `OpChain` compute kernel:
/// `srgb_to_linear -> gain_bias -> color_matrix_3x3 (or 4x4 affine) -> linear_to_srgb -> clamp`,
/// plus premultiply/unpremultiply alpha stages and bit-level NaN/Inf sanitization.
pub const OPCHAIN_WGSL: &str = r#"
struct OpChainParams {
    m_row0: vec4<f32>,
    m_row1: vec4<f32>,
    m_row2: vec4<f32>,
    m_row3: vec4<f32>,
    gain: vec4<f32>,
    bias: vec4<f32>,
    matrix_bias: vec4<f32>,
    clamp_min: vec4<f32>,
    clamp_max: vec4<f32>,
    dims_flags: vec4<u32>,
    wg_offset: vec4<u32>,
}

const FLAG_SRGB_TO_LINEAR: u32 = 1u;
const FLAG_GAIN_BIAS: u32 = 2u;
const FLAG_COLOR_MATRIX: u32 = 4u;
const FLAG_LINEAR_TO_SRGB: u32 = 8u;
const FLAG_CLAMP: u32 = 16u;
const FLAG_PREMUL: u32 = 32u;
const FLAG_UNPREMUL: u32 = 64u;

@group(0) @binding(0) var<uniform> params: OpChainParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_f32(x: f32) -> f32 {
    if (!is_finite_f32(x)) {
        return 0.0;
    }
    return x;
}

fn sanitize_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        sanitize_f32(v.x),
        sanitize_f32(v.y),
        sanitize_f32(v.z),
        sanitize_f32(v.w),
    );
}

fn clamp_safe_f32(x: f32, lo: f32, hi: f32) -> f32 {
    let bits = bitcast<u32>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return lo;
    }
    if (bits == 0x7f800000u) {
        return hi;
    }
    if (bits == 0xff800000u) {
        return lo;
    }
    return clamp(x, lo, hi);
}

// IEC 61966-2-1 sRGB EOTF (sRGB -> linear light), matching libimg_ops::color.
fn srgb_to_linear_ch(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    if (x <= 0.04045) {
        return x / 12.92;
    }
    let base = max((x + 0.055) / 1.055, 0.0);
    return sanitize_f32(pow(base, 2.4));
}

// IEC 61966-2-1 inverse sRGB EOTF (linear light -> sRGB), matching libimg_ops::color.
fn linear_to_srgb_ch(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return sanitize_f32(1.055 * pow(max(x, 0.0), 1.0 / 2.4) - 0.055);
}

@compute @workgroup_size(16, 16, 1)
fn opchain(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= params.dims_flags.x || y >= params.dims_flags.y) {
        return;
    }
    let idx = y * params.dims_flags.x + x;
    let flags = params.dims_flags.z;
    var px = src_rgba[idx];

    if ((flags & FLAG_SRGB_TO_LINEAR) != 0u) {
        px = vec4<f32>(
            srgb_to_linear_ch(px.x),
            srgb_to_linear_ch(px.y),
            srgb_to_linear_ch(px.z),
            sanitize_f32(px.w),
        );
    }
    if ((flags & FLAG_GAIN_BIAS) != 0u) {
        px = sanitize_vec4(px) * params.gain + params.bias;
    }
    if ((flags & FLAG_COLOR_MATRIX) != 0u) {
        let s = sanitize_vec4(px);
        px = vec4<f32>(
            dot(params.m_row0, s) + params.matrix_bias.x,
            dot(params.m_row1, s) + params.matrix_bias.y,
            dot(params.m_row2, s) + params.matrix_bias.z,
            dot(params.m_row3, s) + params.matrix_bias.w,
        );
    }
    if ((flags & FLAG_PREMUL) != 0u) {
        let s = sanitize_vec4(px);
        px = vec4<f32>(s.x * s.w, s.y * s.w, s.z * s.w, s.w);
    }
    if ((flags & FLAG_UNPREMUL) != 0u) {
        let a = px.w;
        if (is_finite_f32(a) && a > 1e-7) {
            let inv_a = 1.0 / a;
            px = vec4<f32>(
                sanitize_f32(px.x) * inv_a,
                sanitize_f32(px.y) * inv_a,
                sanitize_f32(px.z) * inv_a,
                a,
            );
        } else {
            px = vec4<f32>(0.0, 0.0, 0.0, sanitize_f32(a));
        }
    }
    if ((flags & FLAG_LINEAR_TO_SRGB) != 0u) {
        px = vec4<f32>(
            linear_to_srgb_ch(px.x),
            linear_to_srgb_ch(px.y),
            linear_to_srgb_ch(px.z),
            sanitize_f32(px.w),
        );
    }
    if ((flags & FLAG_CLAMP) != 0u) {
        px = vec4<f32>(
            clamp_safe_f32(px.x, params.clamp_min.x, params.clamp_max.x),
            clamp_safe_f32(px.y, params.clamp_min.y, params.clamp_max.y),
            clamp_safe_f32(px.z, params.clamp_min.z, params.clamp_max.z),
            clamp_safe_f32(px.w, params.clamp_min.w, params.clamp_max.w),
        );
    }
    dst_rgba[idx] = sanitize_vec4(px);
}
"#;

/// Sparse `64x64` active-tile masked blend compute kernel (`Empty` tiles are never dispatched).
///
/// Each entry in `active_tiles` is `(tile_x, tile_y, state, slab_index)` where `state` matches
/// `libimg_ir::TileState` (`1 = Full`, `2 = PartialBinary`, `3 = PartialAlpha`).
/// Dispatched with `(4, 4, chunk_active_tiles)` workgroups (`64x64` pixels per active tile).
/// `params.info`: `(width, height, active_count, alpha_is_u16)`.
/// `params.tile_offset`: `(first_tile_index, 0, 0, 0)`.
pub const MASKED_LERP_RGBA_F32_WGSL: &str = r#"
struct MaskedLerpParams {
    info: vec4<u32>,
    tile_offset: vec4<u32>,
}

const TILE_EDGE: u32 = 64u;
const STATE_FULL: u32 = 1u;
const STATE_PARTIAL_BINARY: u32 = 2u;
const STATE_PARTIAL_ALPHA: u32 = 3u;

@group(0) @binding(0) var<uniform> params: MaskedLerpParams;
@group(0) @binding(1) var<storage, read> base_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> edited_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> active_tiles: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> binary_slab: array<u32>;
@group(0) @binding(6) var<storage, read> alpha_slab: array<u32>;

fn sanitize_f32(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    return x;
}

fn sanitize_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        sanitize_f32(v.x),
        sanitize_f32(v.y),
        sanitize_f32(v.z),
        sanitize_f32(v.w),
    );
}

fn load_alpha_norm(slab_idx: u32, lx: u32, ly: u32, is_u16: u32) -> f32 {
    let local_px = ly * TILE_EDGE + lx;
    if (is_u16 != 0u) {
        // 4096 u16 samples = 2048 packed u32 words per 64x64 tile.
        let word_idx = slab_idx * 2048u + (local_px >> 1u);
        let shift = (local_px & 1u) * 16u;
        let raw = (alpha_slab[word_idx] >> shift) & 0xffffu;
        return f32(raw) * (1.0 / 65535.0);
    }
    // 4096 u8 samples = 1024 packed u32 words per 64x64 tile.
    let word_idx = slab_idx * 1024u + (local_px >> 2u);
    let shift = (local_px & 3u) * 8u;
    let raw = (alpha_slab[word_idx] >> shift) & 0xffu;
    return f32(raw) * (1.0 / 255.0);
}

@compute @workgroup_size(16, 16, 1)
fn masked_lerp_rgba_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile_list_idx = params.tile_offset.x + gid.z;
    if (gid.x >= TILE_EDGE || gid.y >= TILE_EDGE || tile_list_idx >= params.info.z) {
        return;
    }
    let tile = active_tiles[tile_list_idx];
    let gx = tile.x * TILE_EDGE + gid.x;
    let gy = tile.y * TILE_EDGE + gid.y;
    if (gx >= params.info.x || gy >= params.info.y) {
        return;
    }
    let idx = gy * params.info.x + gx;
    let state = tile.z;
    let slab_idx = tile.w;

    if (state == STATE_FULL) {
        dst_rgba[idx] = sanitize_vec4(edited_rgba[idx]);
        return;
    }
    if (state == STATE_PARTIAL_BINARY) {
        // 64 rows * 2 u32 words (little-endian u64 row bitmask) = 128 u32 words per tile.
        let half = gid.x >> 5u;
        let bit = gid.x & 31u;
        let word = binary_slab[slab_idx * 128u + gid.y * 2u + half];
        if (((word >> bit) & 1u) != 0u) {
            dst_rgba[idx] = sanitize_vec4(edited_rgba[idx]);
        } else {
            dst_rgba[idx] = sanitize_vec4(base_rgba[idx]);
        }
        return;
    }
    if (state == STATE_PARTIAL_ALPHA) {
        let a = load_alpha_norm(slab_idx, gid.x, gid.y, params.info.w);
        let base = sanitize_vec4(base_rgba[idx]);
        let edit = sanitize_vec4(edited_rgba[idx]);
        dst_rgba[idx] = sanitize_vec4(base + (edit - base) * a);
    }
}
"#;

/// Separable 1D horizontal convolution over `array<vec4<f32>>` with tiled `var<workgroup>`
/// shared memory for `radius <= 20` (`14,500 B <= 16 KiB`) and a uniform-control-flow
/// global-memory fallback for larger radii up to `512`.
///
/// `params.dims`: `(width, height, radius, border_mode)` where `border_mode` is
/// `0 = Clamp`, `1 = Zero`, `2 = Reflect` (`weights` holds `2 * radius + 1` taps).
pub const CONVOLVE_H_WGSL: &str = r#"
struct ConvolveParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
}

const TILE: u32 = 16u;
const MAX_SHARED_RADIUS: u32 = 20u;
const SHARED_STRIDE: u32 = 56u; // TILE + 2 * MAX_SHARED_RADIUS
const MAX_SHARED_TAPS: u32 = 41u;

@group(0) @binding(0) var<uniform> params: ConvolveParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;

var<workgroup> shared_tile: array<vec4<f32>, 896>; // 16 * 56 * 16 B = 14,336 B
var<workgroup> shared_weights: array<f32, 41>;     // 164 B

fn sanitize_f32(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    return x;
}

fn sanitize_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        sanitize_f32(v.x),
        sanitize_f32(v.y),
        sanitize_f32(v.z),
        sanitize_f32(v.w),
    );
}

fn resolve_border(coord: i32, len: i32, mode: u32) -> i32 {
    if (coord >= 0 && coord < len) {
        return coord;
    }
    if (mode == 1u) {
        return -1;
    }
    if (mode == 2u) {
        if (len <= 1) {
            return 0;
        }
        let two_p = 2 * (len - 1);
        var idx = coord % two_p;
        if (idx < 0) {
            idx = idx + two_p;
        }
        if (idx >= len) {
            idx = two_p - idx;
        }
        return idx;
    }
    return clamp(coord, 0, len - 1);
}

@compute @workgroup_size(16, 16, 1)
fn convolve_h(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    let width = params.dims.x;
    let height = params.dims.y;
    let radius_u = params.dims.z;
    let radius = i32(radius_u);
    let taps = radius_u * 2u + 1u;
    let mode = params.dims.w;
    let w_i32 = i32(width);

    if (radius_u <= MAX_SHARED_RADIUS) {
        let local_idx = lid.y * TILE + lid.x;
        if (local_idx < taps && local_idx < MAX_SHARED_TAPS) {
            shared_weights[local_idx] = sanitize_f32(weights[local_idx]);
        }
        let span = TILE + radius_u * 2u;
        let x_base = i32(wg_id.x * TILE + params.wg_offset.x) - radius;
        let s_row = lid.y * SHARED_STRIDE;
        let row_base = y * width;
        for (var col: u32 = lid.x; col < span; col = col + TILE) {
            var val = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            if (y < height && width > 0u) {
                let sx = resolve_border(x_base + i32(col), w_i32, mode);
                if (sx >= 0) {
                    val = sanitize_vec4(src_rgba[row_base + u32(sx)]);
                }
            }
            shared_tile[s_row + col] = val;
        }
        workgroupBarrier();

        if (x < width && y < height) {
            var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            for (var k: u32 = 0u; k < taps; k = k + 1u) {
                acc = acc + shared_tile[s_row + lid.x + k] * shared_weights[k];
            }
            dst_rgba[row_base + x] = sanitize_vec4(acc);
        }
        return;
    }

    if (x >= width || y >= height) {
        return;
    }
    let x_i32 = i32(x);
    let row_base = y * width;
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < taps; k = k + 1u) {
        let sx = resolve_border(x_i32 + i32(k) - radius, w_i32, mode);
        if (sx >= 0) {
            acc = acc + sanitize_vec4(src_rgba[row_base + u32(sx)]) * sanitize_f32(weights[k]);
        }
    }
    dst_rgba[row_base + x] = sanitize_vec4(acc);
}
"#;

/// Separable 1D vertical convolution over `array<vec4<f32>>` with tiled `var<workgroup>`
/// shared memory for `radius <= 20` (`14,500 B <= 16 KiB`) and a uniform-control-flow
/// global-memory fallback for larger radii up to `512`.
///
/// `params.dims`: `(width, height, radius, border_mode)` where `border_mode` is
/// `0 = Clamp`, `1 = Zero`, `2 = Reflect` (`weights` holds `2 * radius + 1` taps).
pub const CONVOLVE_V_WGSL: &str = r#"
struct ConvolveParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
}

const TILE: u32 = 16u;
const MAX_SHARED_RADIUS: u32 = 20u;
const MAX_SHARED_TAPS: u32 = 41u;

@group(0) @binding(0) var<uniform> params: ConvolveParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;

var<workgroup> shared_tile: array<vec4<f32>, 896>; // 56 * 16 * 16 B = 14,336 B
var<workgroup> shared_weights: array<f32, 41>;     // 164 B

fn sanitize_f32(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    return x;
}

fn sanitize_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        sanitize_f32(v.x),
        sanitize_f32(v.y),
        sanitize_f32(v.z),
        sanitize_f32(v.w),
    );
}

fn resolve_border(coord: i32, len: i32, mode: u32) -> i32 {
    if (coord >= 0 && coord < len) {
        return coord;
    }
    if (mode == 1u) {
        return -1;
    }
    if (mode == 2u) {
        if (len <= 1) {
            return 0;
        }
        let two_p = 2 * (len - 1);
        var idx = coord % two_p;
        if (idx < 0) {
            idx = idx + two_p;
        }
        if (idx >= len) {
            idx = two_p - idx;
        }
        return idx;
    }
    return clamp(coord, 0, len - 1);
}

@compute @workgroup_size(16, 16, 1)
fn convolve_v(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    let width = params.dims.x;
    let height = params.dims.y;
    let radius_u = params.dims.z;
    let radius = i32(radius_u);
    let taps = radius_u * 2u + 1u;
    let mode = params.dims.w;
    let h_i32 = i32(height);

    if (radius_u <= MAX_SHARED_RADIUS) {
        let local_idx = lid.y * TILE + lid.x;
        if (local_idx < taps && local_idx < MAX_SHARED_TAPS) {
            shared_weights[local_idx] = sanitize_f32(weights[local_idx]);
        }
        let span = TILE + radius_u * 2u;
        let y_base = i32(wg_id.y * TILE + params.wg_offset.y) - radius;
        for (var row: u32 = lid.y; row < span; row = row + TILE) {
            var val = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            if (x < width && height > 0u) {
                let sy = resolve_border(y_base + i32(row), h_i32, mode);
                if (sy >= 0) {
                    val = sanitize_vec4(src_rgba[u32(sy) * width + x]);
                }
            }
            shared_tile[row * TILE + lid.x] = val;
        }
        workgroupBarrier();

        if (x < width && y < height) {
            var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            for (var k: u32 = 0u; k < taps; k = k + 1u) {
                acc = acc + shared_tile[(lid.y + k) * TILE + lid.x] * shared_weights[k];
            }
            dst_rgba[y * width + x] = sanitize_vec4(acc);
        }
        return;
    }

    if (x >= width || y >= height) {
        return;
    }
    let y_i32 = i32(y);
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < taps; k = k + 1u) {
        let sy = resolve_border(y_i32 + i32(k) - radius, h_i32, mode);
        if (sy >= 0) {
            acc = acc + sanitize_vec4(src_rgba[u32(sy) * width + x]) * sanitize_f32(weights[k]);
        }
    }
    dst_rgba[y * width + x] = sanitize_vec4(acc);
}
"#;

/// Barrier-free direct global-memory variant of [`CONVOLVE_H_WGSL`] used exclusively on
/// `GpuMemoryArchitecture::Software` adapters (e.g. CPU `llvmpipe`), where host RAM is
/// already L1/L2-cached and `var<workgroup>` zero-init + `workgroupBarrier()` emulation
/// incurs coroutine-lowering overhead. Identical bindings, uniform layout, and math.
pub(crate) const CONVOLVE_H_DIRECT_WGSL: &str = r#"
struct ConvolveParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: ConvolveParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;

fn sanitize_f32(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    return x;
}

fn sanitize_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        sanitize_f32(v.x),
        sanitize_f32(v.y),
        sanitize_f32(v.z),
        sanitize_f32(v.w),
    );
}

fn resolve_border(coord: i32, len: i32, mode: u32) -> i32 {
    if (coord >= 0 && coord < len) {
        return coord;
    }
    if (mode == 1u) {
        return -1;
    }
    if (mode == 2u) {
        if (len <= 1) {
            return 0;
        }
        let two_p = 2 * (len - 1);
        var idx = coord % two_p;
        if (idx < 0) {
            idx = idx + two_p;
        }
        if (idx >= len) {
            idx = two_p - idx;
        }
        return idx;
    }
    return clamp(coord, 0, len - 1);
}

@compute @workgroup_size(16, 16, 1)
fn convolve_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    let width = params.dims.x;
    let height = params.dims.y;
    if (x >= width || y >= height) {
        return;
    }
    let radius_u = params.dims.z;
    let radius = i32(radius_u);
    let taps = radius_u * 2u + 1u;
    let mode = params.dims.w;
    let w_i32 = i32(width);
    let x_i32 = i32(x);
    let row_base = y * width;
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < taps; k = k + 1u) {
        let sx = resolve_border(x_i32 + i32(k) - radius, w_i32, mode);
        if (sx >= 0) {
            acc = acc + sanitize_vec4(src_rgba[row_base + u32(sx)]) * sanitize_f32(weights[k]);
        }
    }
    dst_rgba[row_base + x] = sanitize_vec4(acc);
}
"#;

/// Barrier-free direct global-memory variant of [`CONVOLVE_V_WGSL`] used exclusively on
/// `GpuMemoryArchitecture::Software` adapters. Identical bindings, uniform layout, and math.
pub(crate) const CONVOLVE_V_DIRECT_WGSL: &str = r#"
struct ConvolveParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: ConvolveParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;

fn sanitize_f32(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    return x;
}

fn sanitize_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        sanitize_f32(v.x),
        sanitize_f32(v.y),
        sanitize_f32(v.z),
        sanitize_f32(v.w),
    );
}

fn resolve_border(coord: i32, len: i32, mode: u32) -> i32 {
    if (coord >= 0 && coord < len) {
        return coord;
    }
    if (mode == 1u) {
        return -1;
    }
    if (mode == 2u) {
        if (len <= 1) {
            return 0;
        }
        let two_p = 2 * (len - 1);
        var idx = coord % two_p;
        if (idx < 0) {
            idx = idx + two_p;
        }
        if (idx >= len) {
            idx = two_p - idx;
        }
        return idx;
    }
    return clamp(coord, 0, len - 1);
}

@compute @workgroup_size(16, 16, 1)
fn convolve_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    let width = params.dims.x;
    let height = params.dims.y;
    if (x >= width || y >= height) {
        return;
    }
    let radius_u = params.dims.z;
    let radius = i32(radius_u);
    let taps = radius_u * 2u + 1u;
    let mode = params.dims.w;
    let h_i32 = i32(height);
    let y_i32 = i32(y);
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < taps; k = k + 1u) {
        let sy = resolve_border(y_i32 + i32(k) - radius, h_i32, mode);
        if (sy >= 0) {
            acc = acc + sanitize_vec4(src_rgba[u32(sy) * width + x]) * sanitize_f32(weights[k]);
        }
    }
    dst_rgba[y * width + x] = sanitize_vec4(acc);
}
"#;

/// Normalized `[0.0, 1.0]` `vec4<f32>` -> packed `u8` (RGBA8 or tightly packed RGB8) compute kernel.
///
/// Uses bit-exact IEEE-754 classification (`NaN` / negative / `-Inf` -> `0`, `>= 1.0` / `+Inf` ->
/// `255`) and half-away-from-zero `floor(x * 255.0 + 0.5)` matching Rust `(x * 255.0).round() as u8`.
/// `params.dims`: `(width, height, channels, word_row_stride)`.
/// `params.pack_info`: `(wg_offset_x, wg_offset_y, total_bytes, total_words)`.
pub const RGBA_F32_TO_U8_WGSL: &str = r#"
struct F32ToU8Params {
    dims: vec4<u32>,
    pack_info: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: F32ToU8Params;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_words: array<u32>;

fn quantize_unorm8(x: f32) -> u32 {
    let bits = bitcast<u32>(x);
    // Reject all NaNs (qNaN/sNaN) and any negative sign (including -0.0 and -Inf) -> 0.
    if ((bits & 0x7fffffffu) > 0x7f800000u || (bits & 0x80000000u) != 0u) {
        return 0u;
    }
    // Clamp >= 1.0 and +Inf -> 255 (IEEE-754 positive floats order monotonically as u32).
    if (bits >= 0x3f800000u) {
        return 255u;
    }
    return u32(floor(x * 255.0 + 0.5));
}

fn channel_of(px: vec4<f32>, c: u32) -> f32 {
    if (c == 0u) {
        return px.x;
    }
    if (c == 1u) {
        return px.y;
    }
    return px.z;
}

@compute @workgroup_size(16, 16, 1)
fn rgba_f32_to_u8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.pack_info.x;
    let y = gid.y + params.pack_info.y;
    if (params.dims.z == 3u) {
        let stride = params.dims.w;
        if (x >= stride) {
            return;
        }
        let word_idx = y * stride + x;
        if (word_idx >= params.pack_info.w) {
            return;
        }
        let total_bytes = params.pack_info.z;
        let base_byte = word_idx * 4u;
        var packed: u32 = 0u;
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let b_idx = base_byte + k;
            if (b_idx < total_bytes) {
                let pix = b_idx / 3u;
                let ch = b_idx - pix * 3u;
                packed = packed | (quantize_unorm8(channel_of(src_rgba[pix], ch)) << (k * 8u));
            }
        }
        dst_words[word_idx] = packed;
        return;
    }

    if (x >= params.dims.x || y >= params.dims.y) {
        return;
    }
    let idx = y * params.dims.x + x;
    let px = src_rgba[idx];
    let r = quantize_unorm8(px.x);
    let g = quantize_unorm8(px.y);
    let b = quantize_unorm8(px.z);
    let a = quantize_unorm8(px.w);
    dst_words[idx] = r | (g << 8u) | (b << 16u) | (a << 24u);
}
"#;

/// Scene-referred global tone-mapping compute kernel matching `libimg_ops::PreparedToneMap`
/// (`0 = Reinhard`, `1 = Aces`, `2 = AgX`, `3 = Filmic`), preserving alpha verbatim.
///
/// `params.dims_curve`: `(width, height, curve_code, 0)`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
/// `params.coeffs`: `(exposure_gain, inv_white_sq, filmic_white_scale, chroma_preserve)`.
pub const TONEMAP_WGSL: &str = r#"
struct ToneMapParams {
    dims_curve: vec4<u32>,
    wg_offset: vec4<u32>,
    coeffs: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: ToneMapParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

const MAX_SCENE_LINEAR: f32 = 1.0e12;
const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 = 4.026069;
const AGX_INV_EV_SPAN: f32 = 1.0 / (AGX_MAX_EV - AGX_MIN_EV);

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_scaled(x: f32, gain: f32) -> f32 {
    let xb = bitcast<u32>(x);
    // NaN, negative (including -0.0 and -Inf), or +0.0 -> 0.0.
    if ((xb & 0x7fffffffu) > 0x7f800000u || (xb & 0x80000000u) != 0u || xb == 0u) {
        return 0.0;
    }
    let gb = bitcast<u32>(gain);
    if ((gb & 0x7fffffffu) > 0x7f800000u || (gb & 0x80000000u) != 0u || gb == 0u) {
        return 0.0;
    }
    if (xb == 0x7f800000u || gb == 0x7f800000u) {
        return MAX_SCENE_LINEAR;
    }
    let v = x * gain;
    let vb = bitcast<u32>(v);
    if ((vb & 0x7fffffffu) > 0x7f800000u || (vb & 0x80000000u) != 0u) {
        return 0.0;
    }
    if (vb == 0x7f800000u || v >= MAX_SCENE_LINEAR) {
        return MAX_SCENE_LINEAR;
    }
    return v;
}

fn pow_safe_22(x: f32) -> f32 {
    if (x <= 0.0) {
        return 0.0;
    }
    if (x >= 1.0) {
        return 1.0;
    }
    return clamp(pow(x, 2.2), 0.0, 1.0);
}

fn rec709_luma(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

fn aces_scalar(x: f32) -> f32 {
    if (x <= 0.0) {
        return 0.0;
    }
    if (x >= 1.0e6) {
        return 1.0;
    }
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

fn hable_partial(x_in: f32) -> f32 {
    if (x_in <= 0.0) {
        return 0.0;
    }
    let a = 0.15;
    let b = 0.50;
    let c = 0.10;
    let d = 0.20;
    let e = 0.02;
    let f = 0.30;
    let x = min(x_in, 1.0e6);
    return max(((x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f)) - e / f, 0.0);
}

fn agx_sigmoid_encoded(x: f32) -> f32 {
    if (x <= 0.0) {
        return 0.0;
    }
    let t = clamp((log2(max(x, 1.0e-10)) - AGX_MIN_EV) * AGX_INV_EV_SPAN, 0.0, 1.0);
    var p = 15.5;
    p = p * t - 40.14;
    p = p * t + 31.96;
    p = p * t - 6.868;
    p = p * t + 0.4298;
    p = p * t + 0.1191;
    p = p * t - 0.00232;
    return clamp(p, 0.0, 1.0);
}

fn eval_scalar(x: f32, curve: u32, inv_white_sq: f32, filmic_scale: f32) -> f32 {
    if (x <= 0.0) {
        return 0.0;
    }
    if (curve == 0u) {
        let xc = min(x, MAX_SCENE_LINEAR);
        let num = xc * (1.0 + xc * inv_white_sq);
        let den = 1.0 + xc;
        if (is_finite_f32(num)) {
            return clamp(num / den, 0.0, 1.0);
        }
        return 1.0;
    }
    if (curve == 1u) {
        return aces_scalar(x);
    }
    if (curve == 2u) {
        return pow_safe_22(agx_sigmoid_encoded(x));
    }
    return clamp(hable_partial(x) * filmic_scale, 0.0, 1.0);
}

fn eval_per_channel(rgb: vec3<f32>, curve: u32, inv_white_sq: f32, filmic_scale: f32) -> vec3<f32> {
    if (curve == 2u) {
        let in_r = 0.84236416 * rgb.x + 0.0784229 * rgb.y + 0.07921294 * rgb.z;
        let in_g = 0.04232981 * rgb.x + 0.8785011 * rgb.y + 0.07916906 * rgb.z;
        let in_b = 0.04237768 * rgb.x + 0.07843735 * rgb.y + 0.87918497 * rgb.z;
        let cr = agx_sigmoid_encoded(in_r);
        let cg = agx_sigmoid_encoded(in_g);
        let cb = agx_sigmoid_encoded(in_b);
        let out_r = 1.1970423 * cr - 0.09801725 * cg - 0.09902501 * cb;
        let out_g = -0.05290407 * cr + 1.1518605 * cg - 0.09895645 * cb;
        let out_b = -0.05297886 * cr - 0.09803982 * cg + 1.1510187 * cb;
        return vec3<f32>(
            pow_safe_22(clamp(out_r, 0.0, 1.0)),
            pow_safe_22(clamp(out_g, 0.0, 1.0)),
            pow_safe_22(clamp(out_b, 0.0, 1.0)),
        );
    }
    return vec3<f32>(
        eval_scalar(rgb.x, curve, inv_white_sq, filmic_scale),
        eval_scalar(rgb.y, curve, inv_white_sq, filmic_scale),
        eval_scalar(rgb.z, curve, inv_white_sq, filmic_scale),
    );
}

fn eval_luma_preserving(
    rgb: vec3<f32>,
    curve: u32,
    inv_white_sq: f32,
    filmic_scale: f32,
) -> vec3<f32> {
    let y = rec709_luma(rgb);
    if (y <= 1.0e-12) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let y_out = eval_scalar(y, curve, inv_white_sq, filmic_scale);
    if (y_out >= 1.0) {
        return vec3<f32>(1.0, 1.0, 1.0);
    }
    let s = rgb * (y_out / y);
    let max_c = max(max(s.x, s.y), s.z);
    if (max_c <= 1.0) {
        return max(s, vec3<f32>(0.0, 0.0, 0.0));
    }
    let denom = max_c - y_out;
    var t = 0.0;
    if (denom > 1.0e-12) {
        t = clamp((1.0 - y_out) / denom, 0.0, 1.0);
    }
    return clamp(
        vec3<f32>(y_out) + t * (s - vec3<f32>(y_out)),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

@compute @workgroup_size(16, 16, 1)
fn tonemap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= params.dims_curve.x || y >= params.dims_curve.y) {
        return;
    }
    let idx = y * params.dims_curve.x + x;
    let px = src_rgba[idx];
    let gain = params.coeffs.x;
    let inv_white_sq = params.coeffs.y;
    let filmic_scale = params.coeffs.z;
    let cp = params.coeffs.w;
    let curve = params.dims_curve.z;

    let r = sanitize_scaled(px.x, gain);
    let g = sanitize_scaled(px.y, gain);
    let b = sanitize_scaled(px.z, gain);
    if (r == g && g == b) {
        let v = eval_scalar(r, curve, inv_white_sq, filmic_scale);
        dst_rgba[idx] = vec4<f32>(v, v, v, px.w);
        return;
    }
    let rgb = vec3<f32>(r, g, b);
    var out_rgb: vec3<f32>;
    if (cp <= 0.0) {
        out_rgb = eval_per_channel(rgb, curve, inv_white_sq, filmic_scale);
    } else if (cp >= 1.0) {
        out_rgb = eval_luma_preserving(rgb, curve, inv_white_sq, filmic_scale);
    } else {
        let pc = eval_per_channel(rgb, curve, inv_white_sq, filmic_scale);
        let lp = eval_luma_preserving(rgb, curve, inv_white_sq, filmic_scale);
        out_rgb = clamp(pc * (1.0 - cp) + lp * cp, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    dst_rgba[idx] = vec4<f32>(out_rgb, px.w);
}
"#;

/// Separable 1D horizontal resampling driven by `libimg_ops::ResampleTable` (`Bilinear`,
/// `Bicubic`, `Lanczos3`), caching up to `64` taps per destination column in `var<workgroup>`
/// shared memory (`8,192 B <= 16 KiB`) across all 16 rows in the workgroup.
///
/// `params.dims`: `(src_width, src_height, dst_width, taps_per_pixel)`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
pub const RESAMPLE_H_WGSL: &str = r#"
struct ResampleParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
}

const TILE: u32 = 16u;
const MAX_SHARED_TAPS: u32 = 64u;
const ZERO_TAP: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> params: ResampleParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> tap_indices: array<u32>;
@group(0) @binding(4) var<storage, read> tap_weights: array<f32>;

var<workgroup> shared_idx: array<u32, 1024>; // 16 * 64 * 4 B = 4,096 B
var<workgroup> shared_wt: array<f32, 1024>;  // 16 * 64 * 4 B = 4,096 B

fn sanitize_f32(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    return x;
}

fn sanitize_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        sanitize_f32(v.x),
        sanitize_f32(v.y),
        sanitize_f32(v.z),
        sanitize_f32(v.w),
    );
}

@compute @workgroup_size(16, 16, 1)
fn resample_h(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let dx = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    let src_w = params.dims.x;
    let src_h = params.dims.y;
    let dst_w = params.dims.z;
    let taps = params.dims.w;

    if (taps <= MAX_SHARED_TAPS) {
        let s_base = lid.x * MAX_SHARED_TAPS;
        for (var k: u32 = lid.y; k < taps; k = k + TILE) {
            if (dx < dst_w) {
                let t_idx = dx * taps + k;
                shared_idx[s_base + k] = tap_indices[t_idx];
                shared_wt[s_base + k] = sanitize_f32(tap_weights[t_idx]);
            } else {
                shared_idx[s_base + k] = ZERO_TAP;
                shared_wt[s_base + k] = 0.0;
            }
        }
        workgroupBarrier();

        if (dx < dst_w && y < src_h) {
            let row_base = y * src_w;
            var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            for (var k: u32 = 0u; k < taps; k = k + 1u) {
                let sx = shared_idx[s_base + k];
                let wt = shared_wt[s_base + k];
                if (sx != ZERO_TAP && sx < src_w && wt != 0.0) {
                    acc = acc + sanitize_vec4(src_rgba[row_base + sx]) * wt;
                }
            }
            dst_rgba[y * dst_w + dx] = sanitize_vec4(acc);
        }
        return;
    }

    if (dx >= dst_w || y >= src_h) {
        return;
    }
    let row_base = y * src_w;
    let t_base = dx * taps;
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < taps; k = k + 1u) {
        let sx = tap_indices[t_base + k];
        let wt = sanitize_f32(tap_weights[t_base + k]);
        if (sx != ZERO_TAP && sx < src_w && wt != 0.0) {
            acc = acc + sanitize_vec4(src_rgba[row_base + sx]) * wt;
        }
    }
    dst_rgba[y * dst_w + dx] = sanitize_vec4(acc);
}
"#;

/// Separable 1D vertical resampling driven by `libimg_ops::ResampleTable`, caching up to
/// `64` taps per destination row in `var<workgroup>` shared memory (`8,192 B <= 16 KiB`)
/// across all 16 columns in the workgroup.
///
/// `params.dims`: `(width, src_height, dst_height, taps_per_pixel)`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
pub const RESAMPLE_V_WGSL: &str = r#"
struct ResampleParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
}

const TILE: u32 = 16u;
const MAX_SHARED_TAPS: u32 = 64u;
const ZERO_TAP: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> params: ResampleParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> tap_indices: array<u32>;
@group(0) @binding(4) var<storage, read> tap_weights: array<f32>;

var<workgroup> shared_idx: array<u32, 1024>; // 16 * 64 * 4 B = 4,096 B
var<workgroup> shared_wt: array<f32, 1024>;  // 16 * 64 * 4 B = 4,096 B

fn sanitize_f32(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    return x;
}

fn sanitize_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        sanitize_f32(v.x),
        sanitize_f32(v.y),
        sanitize_f32(v.z),
        sanitize_f32(v.w),
    );
}

@compute @workgroup_size(16, 16, 1)
fn resample_v(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let x = gid.x + params.wg_offset.x;
    let dy = gid.y + params.wg_offset.y;
    let width = params.dims.x;
    let src_h = params.dims.y;
    let dst_h = params.dims.z;
    let taps = params.dims.w;

    if (taps <= MAX_SHARED_TAPS) {
        let s_base = lid.y * MAX_SHARED_TAPS;
        for (var k: u32 = lid.x; k < taps; k = k + TILE) {
            if (dy < dst_h) {
                let t_idx = dy * taps + k;
                shared_idx[s_base + k] = tap_indices[t_idx];
                shared_wt[s_base + k] = sanitize_f32(tap_weights[t_idx]);
            } else {
                shared_idx[s_base + k] = ZERO_TAP;
                shared_wt[s_base + k] = 0.0;
            }
        }
        workgroupBarrier();

        if (x < width && dy < dst_h) {
            var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            for (var k: u32 = 0u; k < taps; k = k + 1u) {
                let sy = shared_idx[s_base + k];
                let wt = shared_wt[s_base + k];
                if (sy != ZERO_TAP && sy < src_h && wt != 0.0) {
                    acc = acc + sanitize_vec4(src_rgba[sy * width + x]) * wt;
                }
            }
            dst_rgba[dy * width + x] = sanitize_vec4(acc);
        }
        return;
    }

    if (x >= width || dy >= dst_h) {
        return;
    }
    let t_base = dy * taps;
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < taps; k = k + 1u) {
        let sy = tap_indices[t_base + k];
        let wt = sanitize_f32(tap_weights[t_base + k]);
        if (sy != ZERO_TAP && sy < src_h && wt != 0.0) {
            acc = acc + sanitize_vec4(src_rgba[sy * width + x]) * wt;
        }
    }
    dst_rgba[dy * width + x] = sanitize_vec4(acc);
}
"#;

/// Coalesced `var<workgroup>` `2x2` mipmap box-downsample kernel matching
/// `libimg_ir::downsample_box2x2_rgba_f32` (odd trailing axes absorb the final pixel).
///
/// `params.dims`: `(src_width, src_height, dst_width, dst_height)`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)` in destination pixels.
pub const MIPMAP_2X2_WGSL: &str = r#"
struct MipmapParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
}

const TILE: u32 = 16u;
const SRC_TILE: u32 = 32u;

@group(0) @binding(0) var<uniform> params: MipmapParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

var<workgroup> shared_src: array<vec4<f32>, 1024>; // 32 * 32 * 16 B = 16,384 B

fn sanitize_f32(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    return x;
}

fn sanitize_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        sanitize_f32(v.x),
        sanitize_f32(v.y),
        sanitize_f32(v.z),
        sanitize_f32(v.w),
    );
}

@compute @workgroup_size(16, 16, 1)
fn mipmap_2x2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let sw = params.dims.x;
    let sh = params.dims.y;
    let dw = params.dims.z;
    let dh = params.dims.w;
    let tile_x0 = (wg_id.x * TILE + params.wg_offset.x) * 2u;
    let tile_y0 = (wg_id.y * TILE + params.wg_offset.y) * 2u;

    for (var ry: u32 = 0u; ry < 2u; ry = ry + 1u) {
        let ly = lid.y + ry * TILE;
        let sy = tile_y0 + ly;
        for (var rx: u32 = 0u; rx < 2u; rx = rx + 1u) {
            let lx = lid.x + rx * TILE;
            let sx = tile_x0 + lx;
            var val = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            if (sx < sw && sy < sh) {
                val = sanitize_vec4(src_rgba[sy * sw + sx]);
            }
            shared_src[ly * SRC_TILE + lx] = val;
        }
    }
    workgroupBarrier();

    let dx = gid.x + params.wg_offset.x;
    let dy = gid.y + params.wg_offset.y;
    if (dx >= dw || dy >= dh) {
        return;
    }
    let x0 = dx * 2u;
    let x1 = select(x0 + 2u, sw, dx + 1u == dw);
    let y0 = dy * 2u;
    let y1 = select(y0 + 2u, sh, dy + 1u == dh);
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var sy: u32 = y0; sy < y1; sy = sy + 1u) {
        let ly = sy - tile_y0;
        for (var sx: u32 = x0; sx < x1; sx = sx + 1u) {
            let lx = sx - tile_x0;
            if (lx < SRC_TILE && ly < SRC_TILE) {
                acc = acc + shared_src[ly * SRC_TILE + lx];
            } else {
                acc = acc + sanitize_vec4(src_rgba[sy * sw + sx]);
            }
        }
    }
    let inv = 1.0 / f32((x1 - x0) * (y1 - y0));
    dst_rgba[dy * dw + dx] = sanitize_vec4(acc * inv);
}
"#;

/// SmartRAW `var<workgroup>` 2x2 Bayer CFA demosaic kernel (`0 = Bilinear`,
/// `1 = MalvarHeCutler`) over a normalized single-plane `array<f32>` with optional
/// pre-demosaic white-balance gains (`20x20` shared tile = `1,600 B`).
///
/// `params.dims`: `(width, height, pattern_xor, algo_code)` where `pattern_xor` is
/// `0 = RGGB`, `3 = BGGR`, `1 = GRBG`, `2 = GBRG`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
/// `params.wb_gains`: `(r_gain, g_gain, b_gain, 1.0)`.
pub const BAYER_DEMOSAIC_WGSL: &str = r#"
struct BayerDemosaicParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    wb_gains: vec4<f32>,
}

const TILE: u32 = 16u;
const HALO: u32 = 2u;
const S_EDGE: u32 = 20u; // TILE + 2 * HALO
const S_COUNT: u32 = 400u;

@group(0) @binding(0) var<uniform> params: BayerDemosaicParams;
@group(0) @binding(1) var<storage, read> src_cfa: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

var<workgroup> shared_cfa: array<f32, 400>; // 20 * 20 * 4 B = 1,600 B

fn sanitize_f32(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    return x;
}

// 0 = Red, 1 = GreenOnRedRow, 2 = GreenOnBlueRow, 3 = Blue.
fn bayer_ch(x: u32, y: u32, pat_xor: u32) -> u32 {
    return (((y & 1u) << 1u) | (x & 1u)) ^ pat_xor;
}

fn load_cfa_wb(x: u32, y: u32, width: u32, pat_xor: u32) -> f32 {
    let ch = bayer_ch(x, y, pat_xor);
    var gain = params.wb_gains.y;
    if (ch == 0u) {
        gain = params.wb_gains.x;
    } else if (ch == 3u) {
        gain = params.wb_gains.z;
    }
    return sanitize_f32(sanitize_f32(src_cfa[y * width + x]) * gain);
}

fn mirror2_opt(coord: i32, len: i32) -> i32 {
    if (coord >= 0 && coord < len) {
        return coord;
    }
    if (coord >= -2 && coord < 0) {
        return coord + 2;
    }
    if (coord >= len && coord < len + 2) {
        return coord - 2;
    }
    return -1;
}

fn tap(lx: u32, ly: u32, dx: i32, dy: i32) -> f32 {
    let sx = u32(i32(lx + HALO) + dx);
    let sy = u32(i32(ly + HALO) + dy);
    return shared_cfa[sy * S_EDGE + sx];
}

@compute @workgroup_size(16, 16, 1)
fn bayer_demosaic(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let width = params.dims.x;
    let height = params.dims.y;
    let pat_xor = params.dims.z;
    let algo = params.dims.w;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;

    if (width >= 2u && height >= 2u) {
        let local_idx = lid.y * TILE + lid.x;
        let x_base = i32(wg_id.x * TILE + params.wg_offset.x) - i32(HALO);
        let y_base = i32(wg_id.y * TILE + params.wg_offset.y) - i32(HALO);
        let w_i32 = i32(width);
        let h_i32 = i32(height);
        for (var i: u32 = local_idx; i < S_COUNT; i = i + 256u) {
            let ty = i / S_EDGE;
            let tx = i - ty * S_EDGE;
            let sx = mirror2_opt(x_base + i32(tx), w_i32);
            let sy = mirror2_opt(y_base + i32(ty), h_i32);
            var v = 0.0;
            if (sx >= 0 && sy >= 0) {
                v = load_cfa_wb(u32(sx), u32(sy), width, pat_xor);
            }
            shared_cfa[i] = v;
        }
        workgroupBarrier();

        if (x >= width || y >= height) {
            return;
        }
        let lx = lid.x;
        let ly = lid.y;
        let c = tap(lx, ly, 0, 0);
        let ch = bayer_ch(x, y, pat_xor);
        var rgb = vec3<f32>(c, c, c);

        if (algo == 0u) {
            if (ch == 0u) {
                let g = 0.5 * (0.5 * (tap(lx, ly, -1, 0) + tap(lx, ly, 1, 0))
                    + 0.5 * (tap(lx, ly, 0, -1) + tap(lx, ly, 0, 1)));
                let b = 0.5 * (0.5 * (tap(lx, ly, -1, -1) + tap(lx, ly, 1, -1))
                    + 0.5 * (tap(lx, ly, -1, 1) + tap(lx, ly, 1, 1)));
                rgb = vec3<f32>(c, g, b);
            } else if (ch == 3u) {
                let g = 0.5 * (0.5 * (tap(lx, ly, -1, 0) + tap(lx, ly, 1, 0))
                    + 0.5 * (tap(lx, ly, 0, -1) + tap(lx, ly, 0, 1)));
                let r = 0.5 * (0.5 * (tap(lx, ly, -1, -1) + tap(lx, ly, 1, -1))
                    + 0.5 * (tap(lx, ly, -1, 1) + tap(lx, ly, 1, 1)));
                rgb = vec3<f32>(r, g, c);
            } else if (ch == 1u) {
                let r = 0.5 * (tap(lx, ly, -1, 0) + tap(lx, ly, 1, 0));
                let b = 0.5 * (tap(lx, ly, 0, -1) + tap(lx, ly, 0, 1));
                rgb = vec3<f32>(r, c, b);
            } else {
                let r = 0.5 * (tap(lx, ly, 0, -1) + tap(lx, ly, 0, 1));
                let b = 0.5 * (tap(lx, ly, -1, 0) + tap(lx, ly, 1, 0));
                rgb = vec3<f32>(r, c, b);
            }
        } else {
            if (ch == 0u || ch == 3u) {
                let g_bilin = 0.5 * (0.5 * (tap(lx, ly, -1, 0) + tap(lx, ly, 1, 0))
                    + 0.5 * (tap(lx, ly, 0, -1) + tap(lx, ly, 0, 1)));
                let lap = (c - tap(lx, ly, -2, 0))
                    + (c - tap(lx, ly, 2, 0))
                    + (c - tap(lx, ly, 0, -2))
                    + (c - tap(lx, ly, 0, 2));
                let g = g_bilin + 0.125 * lap;
                let d_bilin = 0.5 * (0.5 * (tap(lx, ly, -1, -1) + tap(lx, ly, 1, -1))
                    + 0.5 * (tap(lx, ly, -1, 1) + tap(lx, ly, 1, 1)));
                let opp = d_bilin + 0.1875 * lap;
                if (ch == 0u) {
                    rgb = vec3<f32>(c, g, opp);
                } else {
                    rgb = vec3<f32>(opp, g, c);
                }
            } else {
                let diag_diff = (c - tap(lx, ly, -1, -1))
                    + (c - tap(lx, ly, 1, -1))
                    + (c - tap(lx, ly, -1, 1))
                    + (c - tap(lx, ly, 1, 1));
                let h_diff = (c - tap(lx, ly, -2, 0)) + (c - tap(lx, ly, 2, 0));
                let v_diff = (c - tap(lx, ly, 0, -2)) + (c - tap(lx, ly, 0, 2));
                let h_est = 0.5 * (tap(lx, ly, -1, 0) + tap(lx, ly, 1, 0))
                    + 0.125 * (h_diff + diag_diff - 0.5 * v_diff);
                let v_est = 0.5 * (tap(lx, ly, 0, -1) + tap(lx, ly, 0, 1))
                    + 0.125 * (v_diff + diag_diff - 0.5 * h_diff);
                if (ch == 1u) {
                    rgb = vec3<f32>(h_est, c, v_est);
                } else {
                    rgb = vec3<f32>(v_est, c, h_est);
                }
            }
        }
        dst_rgba[y * width + x] = vec4<f32>(
            sanitize_f32(rgb.x),
            sanitize_f32(rgb.y),
            sanitize_f32(rgb.z),
            1.0,
        );
        return;
    }

    if (x >= width || y >= height) {
        return;
    }
    let center = load_cfa_wb(x, y, width, pat_xor);
    if (width == 1u && height == 1u) {
        dst_rgba[0u] = vec4<f32>(center, center, center, 1.0);
        return;
    }
    var neighbor = 0.0;
    if (width == 1u) {
        let ym = select(y - 1u, 1u, y == 0u);
        let yp = select(y + 1u, y - 1u, y + 1u >= height);
        neighbor = 0.5 * (load_cfa_wb(0u, ym, width, pat_xor) + load_cfa_wb(0u, yp, width, pat_xor));
    } else {
        let xm = select(x - 1u, 1u, x == 0u);
        let xp = select(x + 1u, x - 1u, x + 1u >= width);
        neighbor = 0.5 * (load_cfa_wb(xm, 0u, width, pat_xor) + load_cfa_wb(xp, 0u, width, pat_xor));
    }
    let ch = bayer_ch(x, y, pat_xor);
    var rgb = vec3<f32>(center, center, center);
    if (ch == 0u) {
        rgb = vec3<f32>(center, neighbor, neighbor);
    } else if (ch == 3u) {
        rgb = vec3<f32>(neighbor, neighbor, center);
    } else if (ch == 1u) {
        if (width == 1u) {
            rgb = vec3<f32>(center, center, neighbor);
        } else {
            rgb = vec3<f32>(neighbor, center, center);
        }
    } else {
        if (width == 1u) {
            rgb = vec3<f32>(neighbor, center, center);
        } else {
            rgb = vec3<f32>(center, center, neighbor);
        }
    }
    dst_rgba[y * width + x] = vec4<f32>(rgb, 1.0);
}
"#;

/// SmartRAW `var<workgroup>` highlight channel recovery kernel (`0 = Clip`,
/// `1 = ColorRatio`, `2 = Lch`) matching `libimg_raw::recover_highlights_rgba_f32`
/// (`20x20` shared RGBA tile = `6,400 B <= 16 KiB` for the `5x5` unclipped neighbor window).
///
/// `params.dims`: `(width, height, mode_code, 0)`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
/// `params.clip_strength`: `(clip_r, clip_g, clip_b, strength)`.
pub const HIGHLIGHT_RECOVER_WGSL: &str = r#"
struct HighlightRecoverParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    clip_strength: vec4<f32>,
}

const TILE: u32 = 16u;
const HALO: u32 = 2u;
const S_EDGE: u32 = 20u;
const S_COUNT: u32 = 400u;

@group(0) @binding(0) var<uniform> params: HighlightRecoverParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

var<workgroup> shared_rgb: array<vec4<f32>, 400>; // 20 * 20 * 16 B = 6,400 B

fn is_pos_inf(x: f32) -> bool {
    return bitcast<u32>(x) == 0x7f800000u;
}

fn sanitize_nonneg(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if ((b & 0x7f800000u) == 0x7f800000u || (b & 0x80000000u) != 0u) {
        return 0.0;
    }
    return x;
}

fn rec709_luma(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

fn clip_blend_ch(raw_c: f32, o_c: f32, min_clip: f32, strength: f32, inv_s: f32) -> f32 {
    if (is_pos_inf(raw_c)) {
        return min_clip;
    }
    let rec = min(o_c, min_clip);
    if (strength >= 1.0) {
        return rec;
    }
    return o_c * inv_s + rec * strength;
}

@compute @workgroup_size(16, 16, 1)
fn highlight_recover(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let width = params.dims.x;
    let height = params.dims.y;
    let mode = params.dims.z;
    let clip = params.clip_strength.xyz;
    let strength = params.clip_strength.w;
    let inv_s = 1.0 - strength;
    let min_clip = min(min(clip.x, clip.y), clip.z);
    let max_clip = max(max(clip.x, clip.y), clip.z);
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;

    if (strength <= 0.0) {
        if (x < width && y < height) {
            let idx = y * width + x;
            dst_rgba[idx] = src_rgba[idx];
        }
        return;
    }

    if (mode == 0u) {
        if (x >= width || y >= height) {
            return;
        }
        let idx = y * width + x;
        let raw = src_rgba[idx];
        let o = vec3<f32>(sanitize_nonneg(raw.x), sanitize_nonneg(raw.y), sanitize_nonneg(raw.z));
        let any_clip = is_pos_inf(raw.x) || is_pos_inf(raw.y) || is_pos_inf(raw.z)
            || o.x >= min_clip || o.y >= min_clip || o.z >= min_clip;
        if (any_clip) {
            dst_rgba[idx] = vec4<f32>(
                clip_blend_ch(raw.x, o.x, min_clip, strength, inv_s),
                clip_blend_ch(raw.y, o.y, min_clip, strength, inv_s),
                clip_blend_ch(raw.z, o.z, min_clip, strength, inv_s),
                raw.w,
            );
        } else {
            dst_rgba[idx] = raw;
        }
        return;
    }

    let local_idx = lid.y * TILE + lid.x;
    let x_base = i32(wg_id.x * TILE + params.wg_offset.x) - i32(HALO);
    let y_base = i32(wg_id.y * TILE + params.wg_offset.y) - i32(HALO);
    let w_i32 = i32(width);
    let h_i32 = i32(height);
    for (var i: u32 = local_idx; i < S_COUNT; i = i + 256u) {
        let ty = i / S_EDGE;
        let tx = i - ty * S_EDGE;
        let sx = x_base + i32(tx);
        let sy = y_base + i32(ty);
        var val = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        if (sx >= 0 && sx < w_i32 && sy >= 0 && sy < h_i32) {
            let p = src_rgba[u32(sy) * width + u32(sx)];
            val = vec4<f32>(sanitize_nonneg(p.x), sanitize_nonneg(p.y), sanitize_nonneg(p.z), 0.0);
        }
        shared_rgb[i] = val;
    }
    workgroupBarrier();

    if (x >= width || y >= height) {
        return;
    }
    let idx = y * width + x;
    let raw = src_rgba[idx];
    let orig = vec3<f32>(sanitize_nonneg(raw.x), sanitize_nonneg(raw.y), sanitize_nonneg(raw.z));
    let is_clip = vec3<bool>(orig.x >= clip.x, orig.y >= clip.y, orig.z >= clip.z);
    let n_clip = select(0u, 1u, is_clip.x) + select(0u, 1u, is_clip.y) + select(0u, 1u, is_clip.z);
    if (n_clip == 0u) {
        dst_rgba[idx] = raw;
        return;
    }

    var ratio_rec = orig;
    if (n_clip == 3u) {
        let white = max(max(max_clip, orig.x), max(orig.y, orig.z));
        ratio_rec = vec3<f32>(white, white, white);
    } else {
        var sum = vec3<f32>(0.0, 0.0, 0.0);
        var weight_sum = 0.0;
        for (var dy: u32 = 0u; dy < 5u; dy = dy + 1u) {
            let row = (lid.y + dy) * S_EDGE;
            for (var dx: u32 = 0u; dx < 5u; dx = dx + 1u) {
                let np = shared_rgb[row + lid.x + dx].xyz;
                if (np.x > 1.0e-4 && np.y > 1.0e-4 && np.z > 1.0e-4
                    && np.x < clip.x && np.y < clip.y && np.z < clip.z) {
                    let wt = rec709_luma(np);
                    sum = sum + np * wt;
                    weight_sum = weight_sum + wt;
                }
            }
        }
        var max_unclipped = 0.0;
        var unclip_sum = 0.0;
        var unclip_cnt = 0.0;
        for (var c: u32 = 0u; c < 3u; c = c + 1u) {
            if (!is_clip[c]) {
                max_unclipped = max(max_unclipped, orig[c]);
                unclip_sum = unclip_sum + orig[c];
                unclip_cnt = unclip_cnt + 1.0;
            }
        }
        var unclip_mean = 0.0;
        if (unclip_cnt > 0.0) {
            unclip_mean = unclip_sum / unclip_cnt;
        }
        for (var c: u32 = 0u; c < 3u; c = c + 1u) {
            if (!is_clip[c]) {
                continue;
            }
            var est = unclip_mean;
            if (weight_sum > 1.0e-6) {
                var acc = 0.0;
                var cnt = 0.0;
                for (var u: u32 = 0u; u < 3u; u = u + 1u) {
                    if (!is_clip[u] && sum[u] > 1.0e-6) {
                        let ratio = clamp(sum[c] / sum[u], 0.25, 4.0);
                        acc = acc + orig[u] * ratio;
                        cnt = cnt + 1.0;
                    }
                }
                if (cnt > 0.0) {
                    est = acc / cnt;
                }
            }
            let cap = max(max_unclipped * 2.0, clip[c]);
            ratio_rec[c] = clamp(est, clip[c], cap);
        }
    }

    var rec = ratio_rec;
    if (mode == 2u) {
        let l_rec = rec709_luma(ratio_rec);
        let cr = ratio_rec.x - l_rec;
        let cb = ratio_rec.z - l_rec;
        let chroma = sqrt(cr * cr + cb * cb);
        if (chroma <= 1.0e-9 || n_clip == 3u) {
            rec = vec3<f32>(l_rec, l_rec, l_rec);
        } else {
            let span = max(max_clip - min_clip, 1.0e-4);
            let sat_frac = clamp((l_rec - min_clip) / span, 0.0, 1.0);
            let chan_factor = f32(3u - n_clip) / 3.0;
            let fade = (1.0 - 0.85 * sat_frac) * chan_factor;
            let r = max(l_rec + cr * fade, 0.0);
            let b = max(l_rec + cb * fade, 0.0);
            let g = max((l_rec - 0.2126 * r - 0.0722 * b) / 0.7152, 0.0);
            rec = vec3<f32>(
                select(r, max(r, clip.x), is_clip.x),
                select(g, max(g, clip.y), is_clip.y),
                select(b, max(b, clip.z), is_clip.z),
            );
        }
    }

    let blended = orig * inv_s + rec * strength;
    dst_rgba[idx] = vec4<f32>(
        select(blended.x, max(blended.x, clip.x), is_clip.x),
        select(blended.y, max(blended.y, clip.y), is_clip.y),
        select(blended.z, max(blended.z, clip.z), is_clip.z),
        raw.w,
    );
}
"#;

/// Static metadata for a built-in WGSL compute shader module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderDescriptor {
    pub name: &'static str,
    pub entry_point: &'static str,
    pub source: &'static str,
    pub workgroup_size: [u32; 3],
}

/// Complete table of built-in `libimg-wgpu` WGSL compute shaders.
pub const ALL_SHADERS: &[ShaderDescriptor] = &[
    ShaderDescriptor {
        name: "rgba_u8_to_f32",
        entry_point: "rgba_u8_to_f32",
        source: RGBA_U8_TO_F32_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "opchain",
        entry_point: "opchain",
        source: OPCHAIN_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "masked_lerp_rgba_f32",
        entry_point: "masked_lerp_rgba_f32",
        source: MASKED_LERP_RGBA_F32_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "convolve_h",
        entry_point: "convolve_h",
        source: CONVOLVE_H_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "convolve_v",
        entry_point: "convolve_v",
        source: CONVOLVE_V_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "rgba_f32_to_u8",
        entry_point: "rgba_f32_to_u8",
        source: RGBA_F32_TO_U8_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "tonemap",
        entry_point: "tonemap",
        source: TONEMAP_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "resample_h",
        entry_point: "resample_h",
        source: RESAMPLE_H_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "resample_v",
        entry_point: "resample_v",
        source: RESAMPLE_V_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "mipmap_2x2",
        entry_point: "mipmap_2x2",
        source: MIPMAP_2X2_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "bayer_demosaic",
        entry_point: "bayer_demosaic",
        source: BAYER_DEMOSAIC_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "highlight_recover",
        entry_point: "highlight_recover",
        source: HIGHLIGHT_RECOVER_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
];

/// Summary of a WGSL compute module that passed `naga` parsing and strict WebGPU validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedShader {
    pub name: String,
    pub entry_points: Vec<String>,
    pub workgroup_sizes: Vec<[u32; 3]>,
    pub global_binding_count: usize,
    pub workgroup_storage_bytes: u32,
}

/// Parse `source` with `naga::front::wgsl::parse_str` and validate it against strict baseline
/// WebGPU capabilities (`Capabilities::empty()`, `ValidationFlags::all()`).
pub fn validate_wgsl(name: &str, source: &str) -> ImgResult<ValidatedShader> {
    let module = naga::front::wgsl::parse_str(source).map_err(|err| {
        ImgError::malformed(
            format!(
                "WGSL parse error in shader '{name}': {}",
                err.emit_to_string(source)
            ),
            None,
        )
    })?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let _info = validator.validate(&module).map_err(|err| {
        ImgError::malformed(
            format!("WGSL validation error in shader '{name}': {err}"),
            None,
        )
    })?;

    let mut entry_points = Vec::with_capacity(module.entry_points.len());
    let mut workgroup_sizes = Vec::with_capacity(module.entry_points.len());
    for ep in &module.entry_points {
        if ep.stage != naga::ShaderStage::Compute {
            return Err(ImgError::malformed(
                format!(
                    "shader '{name}' entry point '{}' must be @compute, got {:?}",
                    ep.name, ep.stage
                ),
                None,
            ));
        }
        entry_points.push(ep.name.clone());
        workgroup_sizes.push(ep.workgroup_size);
    }
    if entry_points.is_empty() {
        return Err(ImgError::malformed(
            format!("shader '{name}' defines zero @compute entry points"),
            None,
        ));
    }
    let global_binding_count = module
        .global_variables
        .iter()
        .filter(|(_, gv)| gv.binding.is_some())
        .count();

    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).map_err(|err| {
        ImgError::malformed(format!("WGSL layout error in shader '{name}': {err}"), None)
    })?;
    let mut workgroup_storage_bytes = 0u32;
    for (_, gv) in module.global_variables.iter() {
        if gv.space == naga::AddressSpace::WorkGroup {
            let layout = layouter[gv.ty];
            let aligned = layout.alignment.round_up(workgroup_storage_bytes);
            workgroup_storage_bytes = aligned.saturating_add(layout.size);
        }
    }

    Ok(ValidatedShader {
        name: name.to_string(),
        entry_points,
        workgroup_sizes,
        global_binding_count,
        workgroup_storage_bytes,
    })
}

/// Validate every built-in `libimg-wgpu` compute shader via `naga` and confirm expected entry
/// points and workgroup dimensions.
pub fn validate_all_shaders() -> ImgResult<Vec<ValidatedShader>> {
    let mut out = Vec::with_capacity(ALL_SHADERS.len());
    for desc in ALL_SHADERS {
        let validated = validate_wgsl(desc.name, desc.source)?;
        if validated.entry_points != [desc.entry_point] {
            return Err(ImgError::malformed(
                format!(
                    "shader '{}' expected entry point '{}', got {:?}",
                    desc.name, desc.entry_point, validated.entry_points
                ),
                None,
            ));
        }
        if validated.workgroup_sizes != [desc.workgroup_size] {
            return Err(ImgError::malformed(
                format!(
                    "shader '{}' expected workgroup_size {:?}, got {:?}",
                    desc.name, desc.workgroup_size, validated.workgroup_sizes
                ),
                None,
            ));
        }
        if validated.workgroup_storage_bytes > MAX_WORKGROUP_STORAGE_BYTES {
            return Err(ImgError::malformed_bounds(
                format!(
                    "shader '{}' workgroup storage exceeds baseline WebGPU 16 KiB limit",
                    desc.name
                ),
                None,
                u64::from(MAX_WORKGROUP_STORAGE_BYTES),
                u64::from(validated.workgroup_storage_bytes),
            ));
        }
        out.push(validated);
    }
    Ok(out)
}

pub(crate) const SOFTWARE_DIRECT_SHADERS: &[ShaderDescriptor] = &[
    ShaderDescriptor {
        name: "convolve_h_direct",
        entry_point: "convolve_h",
        source: CONVOLVE_H_DIRECT_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "convolve_v_direct",
        entry_point: "convolve_v",
        source: CONVOLVE_V_DIRECT_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
];

/// Validate the barrier-free direct convolution shaders used on `Software` GPU adapters.
pub(crate) fn validate_software_shaders() -> ImgResult<()> {
    for desc in SOFTWARE_DIRECT_SHADERS {
        let validated = validate_wgsl(desc.name, desc.source)?;
        if validated.entry_points != [desc.entry_point] {
            return Err(ImgError::malformed(
                format!(
                    "shader '{}' expected entry point '{}', got {:?}",
                    desc.name, desc.entry_point, validated.entry_points
                ),
                None,
            ));
        }
        if validated.workgroup_sizes != [desc.workgroup_size]
            || validated.workgroup_storage_bytes != 0
        {
            return Err(ImgError::malformed(
                format!(
                    "software shader '{}' expected {:?} with 0 workgroup bytes, got {:?} / {}",
                    desc.name,
                    desc.workgroup_size,
                    validated.workgroup_sizes,
                    validated.workgroup_storage_bytes
                ),
                None,
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::front::wgsl;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    #[test]
    fn every_builtin_wgsl_shader_passes_strict_naga_validation() {
        let expected: [(&str, usize, bool); 12] = [
            ("rgba_u8_to_f32", 3, false),
            ("opchain", 3, false),
            ("masked_lerp_rgba_f32", 7, false),
            ("convolve_h", 4, true),
            ("convolve_v", 4, true),
            ("rgba_f32_to_u8", 3, false),
            ("tonemap", 3, false),
            ("resample_h", 5, true),
            ("resample_v", 5, true),
            ("mipmap_2x2", 3, true),
            ("bayer_demosaic", 3, true),
            ("highlight_recover", 3, true),
        ];
        assert_eq!(ALL_SHADERS.len(), expected.len());

        for (desc, &(expected_name, _, _)) in ALL_SHADERS.iter().zip(&expected) {
            assert_eq!(desc.name, expected_name);
            assert_eq!(desc.entry_point, expected_name);
            // Parse via naga WGSL frontend and validate with zero optional capabilities
            // (baseline WebGPU portable across Metal, Vulkan, DX12, and browser WebGPU).
            let module = wgsl::parse_str(desc.source).unwrap_or_else(|e| {
                panic!(
                    "{}: parse failed: {}",
                    desc.name,
                    e.emit_to_string(desc.source)
                )
            });
            let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
            let info = validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}: validation failed: {e}", desc.name));
            assert_eq!(module.entry_points.len(), 1);
            let _ep_info = info.get_entry_point(0);
            let ep = &module.entry_points[0];
            assert_eq!(ep.stage, naga::ShaderStage::Compute);
            assert_eq!(ep.name, desc.entry_point);
            assert_eq!(ep.workgroup_size, desc.workgroup_size);
        }

        let summary = validate_all_shaders().expect("validate_all_shaders must succeed");
        assert_eq!(summary.len(), expected.len());
        for (s, &(name, bindings, uses_wg_mem)) in summary.iter().zip(&expected) {
            assert_eq!(s.name, name);
            assert_eq!(s.global_binding_count, bindings, "{name} bindings");
            assert!(
                s.workgroup_storage_bytes <= MAX_WORKGROUP_STORAGE_BYTES,
                "{name}: {} > {MAX_WORKGROUP_STORAGE_BYTES}",
                s.workgroup_storage_bytes
            );
            assert_eq!(
                s.workgroup_storage_bytes > 0,
                uses_wg_mem,
                "{name} workgroup memory"
            );
        }

        validate_software_shaders().expect("validate_software_shaders must succeed");
        for desc in SOFTWARE_DIRECT_SHADERS {
            let s = validate_wgsl(desc.name, desc.source).expect("direct shader valid");
            assert_eq!(s.global_binding_count, 4);
            assert_eq!(s.workgroup_storage_bytes, 0);
            assert!(!desc.source.contains("workgroupBarrier"));
        }
    }

    #[test]
    fn every_builtin_wgsl_shader_translates_cleanly_to_metal_msl() {
        use naga::back::msl::{
            BindTarget, BindingMap, EntryPointResourceMap, EntryPointResources, Options,
            PipelineOptions, write_string,
        };

        for lang_version in [(2, 3), (3, 0)] {
            for desc in ALL_SHADERS.iter().chain(SOFTWARE_DIRECT_SHADERS.iter()) {
                let module = wgsl::parse_str(desc.source).unwrap_or_else(|e| {
                    panic!(
                        "{}: parse failed: {}",
                        desc.name,
                        e.emit_to_string(desc.source)
                    )
                });
                let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
                let info = validator
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}: validation failed: {e}", desc.name));

                let mut resources = BindingMap::default();
                let mut has_wg_mem = false;
                for (_, gv) in module.global_variables.iter() {
                    if gv.space == naga::AddressSpace::WorkGroup {
                        has_wg_mem = true;
                    }
                    if let Some(rb) = gv.binding {
                        let mutable = matches!(
                            gv.space,
                            naga::AddressSpace::Storage { access }
                                if access.contains(naga::StorageAccess::STORE)
                        );
                        resources.insert(
                            rb,
                            BindTarget {
                                buffer: Some(u8::try_from(rb.binding).expect("slot fits u8")),
                                mutable,
                                ..BindTarget::default()
                            },
                        );
                    }
                }
                let mut per_entry_point_map = EntryPointResourceMap::new();
                per_entry_point_map.insert(
                    desc.entry_point.to_string(),
                    EntryPointResources {
                        resources,
                        immediates_buffer: None,
                        sizes_buffer: Some(30),
                    },
                );
                let options = Options {
                    lang_version,
                    per_entry_point_map,
                    fake_missing_bindings: false,
                    zero_initialize_workgroup_memory: true,
                    force_loop_bounding: true,
                    ..Options::default()
                };
                let pipeline_options = PipelineOptions {
                    entry_point: Some((naga::ShaderStage::Compute, desc.entry_point.to_string())),
                    ..PipelineOptions::default()
                };
                let (msl, translation) = write_string(&module, &info, &options, &pipeline_options)
                    .unwrap_or_else(|e| {
                        panic!(
                            "{}: MSL {}.{} translation failed: {e}",
                            desc.name, lang_version.0, lang_version.1
                        )
                    });
                assert!(
                    msl.contains("kernel void "),
                    "{}: missing Metal compute entry point in MSL {}.{}",
                    desc.name,
                    lang_version.0,
                    lang_version.1
                );
                assert_eq!(
                    translation.entry_point_names.len(),
                    1,
                    "{}: expected 1 translated entry point",
                    desc.name
                );
                assert!(
                    translation.entry_point_names[0].is_ok(),
                    "{}: entry point name error: {:?}",
                    desc.name,
                    translation.entry_point_names[0]
                );
                if has_wg_mem {
                    assert!(
                        msl.contains("threadgroup "),
                        "{}: expected Metal threadgroup memory",
                        desc.name
                    );
                    assert!(
                        msl.contains("threadgroup_barrier"),
                        "{}: expected Metal threadgroup_barrier",
                        desc.name
                    );
                }
            }
        }
    }

    #[test]
    fn validate_wgsl_rejects_malformed_type_invalid_and_non_compute_shaders() {
        // Syntax error
        assert!(validate_wgsl("bad_syntax", "@compute fn broken( {").is_err());
        // Type mismatch rejected by naga::valid::Validator
        let bad_types = r#"
            @group(0) @binding(0) var<storage, read_write> out: array<f32>;
            @compute @workgroup_size(8, 1, 1)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                out[gid.x] = gid;
            }
        "#;
        assert!(validate_wgsl("bad_types", bad_types).is_err());
        // Non-compute stage rejected
        let vertex_only = r#"
            @vertex
            fn vs_main() -> @builtin(position) vec4<f32> {
                return vec4<f32>(0.0, 0.0, 0.0, 1.0);
            }
        "#;
        assert!(validate_wgsl("vertex_only", vertex_only).is_err());
        // Empty module with zero entry points rejected
        assert!(validate_wgsl("empty", "const X: u32 = 1u;").is_err());
    }
}
