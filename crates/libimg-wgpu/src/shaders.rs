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

/// Maximum 1D guided-filter box-mean radius served from the `var<workgroup>` shared-memory
/// tile in `ltm_box_h`/`ltm_box_v` (`(16 + 2 * 56) * 16 * 8 = 16,384 B`); radii `57..=64`
/// fall back to direct global-memory reads in uniform control flow.
pub const MAX_SHARED_BOX_RADIUS: u32 = 56;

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
/// (`0 = Reinhard`, `1 = Aces`, `2 = AgX`, `3 = Filmic`, `4 = AgXSoft`, `5 = AgXPunchy`,
/// `6 = FilmicShoulder`, `7 = FlatLog`), preserving alpha verbatim.
///
/// `params.dims_curve`: `(width, height, curve_code, param_a_bits)`.
/// `params.wg_offset`: `(offset_x, offset_y, param_b_bits, param_c_bits)`.
/// `params.coeffs`: `(exposure_gain, inv_white_sq, white_scale, chroma_preserve)`.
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

fn pow_safe(x: f32, p: f32) -> f32 {
    if (x <= 0.0) {
        return 0.0;
    }
    if (x >= 1.0) {
        return 1.0;
    }
    if (p == 1.0) {
        return x;
    }
    return clamp(pow(x, p), 0.0, 1.0);
}

fn agx_sigmoid_encoded(x: f32, inv_ev_span: f32, power: f32) -> f32 {
    if (x <= 0.0) {
        return 0.0;
    }
    let t = clamp((log2(max(x, 1.0e-10)) - AGX_MIN_EV) * inv_ev_span, 0.0, 1.0);
    var p = 15.5;
    p = p * t - 40.14;
    p = p * t + 31.96;
    p = p * t - 6.868;
    p = p * t + 0.4298;
    p = p * t + 0.1191;
    p = p * t - 0.00232;
    return pow_safe(clamp(p, 0.0, 1.0), power);
}

fn filmic_shoulder_partial(x_in: f32, knee: f32) -> f32 {
    if (x_in <= 0.0) {
        return 0.0;
    }
    let x = min(x_in, 1.0e6);
    let c = 0.015;
    if (x <= knee) {
        return (x * x) / (x + c);
    }
    let kc = knee + c;
    let gk = (knee * knee) / kc;
    let slope = (knee * (knee + 2.0 * c)) / (kc * kc);
    let head = 1.0 - gk;
    let u = slope * (x - knee) / head;
    return gk + head * (u / (1.0 + u));
}

fn flat_log_partial(x_in: f32, inv_b: f32) -> f32 {
    if (x_in <= 0.0) {
        return 0.0;
    }
    return log2(1.0 + min(x_in, MAX_SCENE_LINEAR) * inv_b);
}

fn sigmoid_partial(x_in: f32, contrast: f32, inv_m: f32, power: f32) -> f32 {
    if (x_in <= 0.0) {
        return 0.0;
    }
    let z = min(min(x_in, 1.0e6) * inv_m, 1.0e6);
    if (z <= 0.0) {
        return 0.0;
    }
    let u = pow(z, contrast);
    let base = clamp(u / (1.0 + u), 0.0, 1.0);
    return pow_safe(base, power);
}

fn eval_scalar(
    x: f32,
    curve: u32,
    inv_white_sq: f32,
    white_scale: f32,
    extra: vec3<f32>,
) -> f32 {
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
        return pow_safe_22(agx_sigmoid_encoded(x, AGX_INV_EV_SPAN, 1.0));
    }
    if (curve == 4u || curve == 5u) {
        return pow_safe_22(agx_sigmoid_encoded(x, extra.x, extra.y));
    }
    if (curve == 6u) {
        return clamp(filmic_shoulder_partial(x, extra.x) * white_scale, 0.0, 1.0);
    }
    if (curve == 7u) {
        return clamp(flat_log_partial(x, extra.x) * white_scale, 0.0, 1.0);
    }
    if (curve == 8u) {
        return clamp(sigmoid_partial(x, extra.x, extra.y, extra.z) * white_scale, 0.0, 1.0);
    }
    return clamp(hable_partial(x) * white_scale, 0.0, 1.0);
}

fn eval_per_channel(
    rgb: vec3<f32>,
    curve: u32,
    inv_white_sq: f32,
    white_scale: f32,
    extra: vec3<f32>,
) -> vec3<f32> {
    if (curve == 2u || curve == 4u || curve == 5u) {
        let inv_span = select(extra.x, AGX_INV_EV_SPAN, curve == 2u);
        let power = select(extra.y, 1.0, curve == 2u);
        let sat = select(extra.z, 1.0, curve == 2u);
        let in_r = 0.84236416 * rgb.x + 0.0784229 * rgb.y + 0.07921294 * rgb.z;
        let in_g = 0.04232981 * rgb.x + 0.8785011 * rgb.y + 0.07916906 * rgb.z;
        let in_b = 0.04237768 * rgb.x + 0.07843735 * rgb.y + 0.87918497 * rgb.z;
        var curved = vec3<f32>(
            agx_sigmoid_encoded(in_r, inv_span, power),
            agx_sigmoid_encoded(in_g, inv_span, power),
            agx_sigmoid_encoded(in_b, inv_span, power),
        );
        if (sat != 1.0) {
            let l = rec709_luma(curved);
            curved = vec3<f32>(l) + sat * (curved - vec3<f32>(l));
        }
        let out_r = 1.1970423 * curved.x - 0.09801725 * curved.y - 0.09902501 * curved.z;
        let out_g = -0.05290407 * curved.x + 1.1518605 * curved.y - 0.09895645 * curved.z;
        let out_b = -0.05297886 * curved.x - 0.09803982 * curved.y + 1.1510187 * curved.z;
        return vec3<f32>(
            pow_safe_22(clamp(out_r, 0.0, 1.0)),
            pow_safe_22(clamp(out_g, 0.0, 1.0)),
            pow_safe_22(clamp(out_b, 0.0, 1.0)),
        );
    }
    if (curve == 8u) {
        let y = rec709_luma(rgb);
        let c_min = min(min(rgb.x, rgb.y), rgb.z);
        let c_max = max(max(rgb.x, rgb.y), rgb.z);
        let span = c_max - c_min;
        if (span <= 1.0e-12) {
            return vec3<f32>(eval_scalar(y, curve, inv_white_sq, white_scale, extra));
        }
        let keep = 0.92;
        let in_min = max(y + keep * (c_min - y), 0.0);
        let in_max = max(y + keep * (c_max - y), 0.0);
        let lo = eval_scalar(in_min, curve, inv_white_sq, white_scale, extra);
        let hi = eval_scalar(in_max, curve, inv_white_sq, white_scale, extra);
        let d = hi - lo;
        let pre = vec3<f32>(lo) + ((rgb - vec3<f32>(c_min)) / span) * d;
        let y_out = rec709_luma(pre);
        var boost = 1.0 / keep;
        if (hi > y_out + 1.0e-12) {
            boost = min(boost, (1.0 - y_out) / (hi - y_out));
        }
        if (y_out > lo + 1.0e-12) {
            boost = min(boost, y_out / (y_out - lo));
        }
        boost = max(boost, 0.0);
        return clamp(vec3<f32>(y_out) + boost * (pre - vec3<f32>(y_out)), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return vec3<f32>(
        eval_scalar(rgb.x, curve, inv_white_sq, white_scale, extra),
        eval_scalar(rgb.y, curve, inv_white_sq, white_scale, extra),
        eval_scalar(rgb.z, curve, inv_white_sq, white_scale, extra),
    );
}

fn eval_luma_preserving(
    rgb: vec3<f32>,
    curve: u32,
    inv_white_sq: f32,
    white_scale: f32,
    extra: vec3<f32>,
) -> vec3<f32> {
    let y = rec709_luma(rgb);
    if (y <= 1.0e-12) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let y_out = eval_scalar(y, curve, inv_white_sq, white_scale, extra);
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
    let white_scale = params.coeffs.z;
    let cp = params.coeffs.w;
    let curve = params.dims_curve.z;
    let extra = vec3<f32>(
        bitcast<f32>(params.dims_curve.w),
        bitcast<f32>(params.wg_offset.z),
        bitcast<f32>(params.wg_offset.w),
    );

    let r = sanitize_scaled(px.x, gain);
    let g = sanitize_scaled(px.y, gain);
    let b = sanitize_scaled(px.z, gain);
    if (r == g && g == b) {
        let v = eval_scalar(r, curve, inv_white_sq, white_scale, extra);
        dst_rgba[idx] = vec4<f32>(v, v, v, px.w);
        return;
    }
    let rgb = vec3<f32>(r, g, b);
    var out_rgb: vec3<f32>;
    if (cp <= 0.0) {
        out_rgb = eval_per_channel(rgb, curve, inv_white_sq, white_scale, extra);
    } else if (cp >= 1.0) {
        out_rgb = eval_luma_preserving(rgb, curve, inv_white_sq, white_scale, extra);
    } else {
        let pc = eval_per_channel(rgb, curve, inv_white_sq, white_scale, extra);
        let lp = eval_luma_preserving(rgb, curve, inv_white_sq, white_scale, extra);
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

/// SmartRAW `var<workgroup>` pre-demosaic CFA denoise kernel matching
/// `libimg_raw::denoise_cfa_plane` for both 2x2 Bayer and 6x6 X-Trans mosaics
/// (`20x20` raw-bit tile = `1,600 B <= 16 KiB`).
///
/// `params.dims_mode`: `(width, height, pass_mode, pat_code)` where `pass_mode` is
/// `0 = impulse`, `1 = green_equilibration`, `2 = luma`, `3 = copy`, and `pat_code`
/// is `0..=3` (Bayer `pat_xor`) or `4` (6x6 X-Trans packed in `xtrans_bits`).
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
/// `params.coeffs`: `(threshold_or_eq, inv_2sr2, keep, 0.0)`.
/// `params.xtrans_bits`: 36 row-major 2-bit RGB indices (`0..16` in `.x`, `16..32` in `.y`, `32..36` in `.z`).
pub const CFA_DENOISE_WGSL: &str = r#"
struct CfaDenoiseParams {
    dims_mode: vec4<u32>,
    wg_offset: vec4<u32>,
    coeffs: vec4<f32>,
    xtrans_bits: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: CfaDenoiseParams;
@group(0) @binding(1) var<storage, read> src_cfa: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_cfa: array<f32>;

const HALO: u32 = 2u;
const S_EDGE: u32 = 20u;
const QNAN_BITS: u32 = 0x7fc00000u;

var<workgroup> shared_cfa: array<u32, 400>; // 20 * 20 * 4 B = 1,600 B

fn is_finite_bits(b: u32) -> bool {
    return (b & 0x7f800000u) != 0x7f800000u;
}

fn is_finite_f32(x: f32) -> bool {
    return is_finite_bits(bitcast<u32>(x));
}

fn cfa_rgb_ch(x: u32, y: u32, pat_code: u32, xb: vec4<u32>) -> u32 {
    if (pat_code < 4u) {
        let p = (((y & 1u) << 1u) | (x & 1u)) ^ pat_code;
        if (p == 0u) {
            return 0u;
        }
        if (p == 3u) {
            return 2u;
        }
        return 1u;
    }
    let cell = (y % 6u) * 6u + (x % 6u);
    if (cell < 16u) {
        return (xb.x >> (cell * 2u)) & 3u;
    }
    if (cell < 32u) {
        return (xb.y >> ((cell - 16u) * 2u)) & 3u;
    }
    return (xb.z >> ((cell - 32u) * 2u)) & 3u;
}

@compute @workgroup_size(16, 16, 1)
fn cfa_denoise(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let width = params.dims_mode.x;
    let height = params.dims_mode.y;
    let mode = params.dims_mode.z;
    let pat_code = params.dims_mode.w;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;

    if (mode == 3u) {
        if (x < width && y < height) {
            let idx = y * width + x;
            dst_cfa[idx] = src_cfa[idx];
        }
        return;
    }

    let base_x = i32(wg_id.x * 16u + params.wg_offset.x) - i32(HALO);
    let base_y = i32(wg_id.y * 16u + params.wg_offset.y) - i32(HALO);
    let tid = lid.y * 16u + lid.x;
    for (var i = tid; i < 400u; i = i + 256u) {
        let sy = i / S_EDGE;
        let sx = i - sy * S_EDGE;
        let gx = base_x + i32(sx);
        let gy = base_y + i32(sy);
        if (gx >= 0 && gy >= 0 && u32(gx) < width && u32(gy) < height) {
            shared_cfa[i] = bitcast<u32>(src_cfa[u32(gy) * width + u32(gx)]);
        } else {
            shared_cfa[i] = QNAN_BITS;
        }
    }
    workgroupBarrier();

    if (x >= width || y >= height) {
        return;
    }

    let idx = y * width + x;
    let cx = lid.x + HALO;
    let cy = lid.y + HALO;
    let vb = shared_cfa[cy * S_EDGE + cx];
    let v_fin = is_finite_bits(vb);
    let v = select(0.0, bitcast<f32>(vb), v_fin);
    let ch = cfa_rgb_ch(x, y, pat_code, params.xtrans_bits);

    if (mode == 0u) {
        var nbrs: array<f32, 24>;
        var n = 0u;
        for (var dy = -2; dy <= 2; dy = dy + 1) {
            let ny = i32(y) + dy;
            if (ny < 0 || u32(ny) >= height) {
                continue;
            }
            let sy = u32(i32(cy) + dy);
            for (var dx = -2; dx <= 2; dx = dx + 1) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                let nx = i32(x) + dx;
                if (nx < 0 || u32(nx) >= width) {
                    continue;
                }
                if (cfa_rgb_ch(u32(nx), u32(ny), pat_code, params.xtrans_bits) == ch) {
                    let nb = shared_cfa[sy * S_EDGE + u32(i32(cx) + dx)];
                    if (is_finite_bits(nb)) {
                        nbrs[n] = bitcast<f32>(nb);
                        n = n + 1u;
                    }
                }
            }
        }
        if (n >= 2u) {
            for (var i = 1u; i < n; i = i + 1u) {
                let key = nbrs[i];
                var j = i;
                loop {
                    if (j == 0u) {
                        break;
                    }
                    let prev = nbrs[j - 1u];
                    if (prev <= key) {
                        break;
                    }
                    nbrs[j] = prev;
                    j = j - 1u;
                }
                nbrs[j] = key;
            }
            var med = nbrs[n / 2u];
            if ((n & 1u) == 0u) {
                let a = nbrs[n / 2u - 1u];
                let b = nbrs[n / 2u];
                let s = a + b;
                med = select(0.5 * a + 0.5 * b, 0.5 * s, is_finite_f32(s));
            }
            if (!v_fin) {
                dst_cfa[idx] = med;
            } else {
                let outside = v < nbrs[0u] || v > nbrs[n - 1u];
                let thresh = params.coeffs.x * (max(med, 0.0) + 0.05);
                dst_cfa[idx] = select(v, med, outside && abs(v - med) > thresh);
            }
        } else if (v_fin) {
            dst_cfa[idx] = v;
        } else if (n == 1u) {
            dst_cfa[idx] = nbrs[0u];
        } else {
            dst_cfa[idx] = 0.0;
        }
        return;
    }

    if (mode == 1u) {
        if (ch != 1u || pat_code >= 4u) {
            dst_cfa[idx] = v;
            return;
        }
        var sum = 0.0;
        var cnt = 0u;
        let d0 = shared_cfa[(cy - 1u) * S_EDGE + (cx - 1u)];
        let d1 = shared_cfa[(cy - 1u) * S_EDGE + (cx + 1u)];
        let d2 = shared_cfa[(cy + 1u) * S_EDGE + (cx - 1u)];
        let d3 = shared_cfa[(cy + 1u) * S_EDGE + (cx + 1u)];
        if (is_finite_bits(d0)) { sum = sum + bitcast<f32>(d0); cnt = cnt + 1u; }
        if (is_finite_bits(d1)) { sum = sum + bitcast<f32>(d1); cnt = cnt + 1u; }
        if (is_finite_bits(d2)) { sum = sum + bitcast<f32>(d2); cnt = cnt + 1u; }
        if (is_finite_bits(d3)) { sum = sum + bitcast<f32>(d3); cnt = cnt + 1u; }
        var out_v = v;
        if (cnt > 0u && is_finite_f32(sum)) {
            let g_diag = sum / f32(cnt);
            let diff = abs(v - g_diag);
            let mid = 0.5 * (v + g_diag);
            let thresh = params.coeffs.x * (max(mid, 0.0) + 0.01);
            if (is_finite_f32(diff) && is_finite_f32(mid) && diff < thresh && thresh > 0.0) {
                let w_blend = 1.0 - diff / thresh;
                let cand = v + w_blend * (mid - v);
                if (is_finite_f32(cand)) {
                    out_v = cand;
                }
            }
        }
        dst_cfa[idx] = out_v;
        return;
    }

    // mode == 2u: same-channel 5x5 edge-preserving bilateral luma smoothing.
    let inv_2sr2 = params.coeffs.y;
    let keep = params.coeffs.z;
    var acc = v;
    var wsum = 1.0;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let ny = i32(y) + dy;
        if (ny < 0 || u32(ny) >= height) {
            continue;
        }
        let sy = u32(i32(cy) + dy);
        let fdy = f32(dy);
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let nx = i32(x) + dx;
            if (nx < 0 || u32(nx) >= width) {
                continue;
            }
            if (cfa_rgb_ch(u32(nx), u32(ny), pat_code, params.xtrans_bits) != ch) {
                continue;
            }
            let nb = shared_cfa[sy * S_EDGE + u32(i32(cx) + dx)];
            if (!is_finite_bits(nb)) {
                continue;
            }
            let nv = bitcast<f32>(nb);
            let fdx = f32(dx);
            let dv = nv - v;
            let arg = -0.125 * (fdx * fdx + fdy * fdy) - dv * dv * inv_2sr2;
            if (is_finite_f32(arg) && arg > -104.0) {
                let wt = exp(arg);
                if (wt > 0.0) {
                    acc = acc + nv * wt;
                    wsum = wsum + wt;
                }
            }
        }
    }
    let filtered = select(v, acc / wsum, is_finite_f32(acc));
    let cand = select(filtered + keep * (v - filtered), filtered, keep == 0.0);
    dst_cfa[idx] = select(v, cand, is_finite_f32(cand));
}
"#;

/// SmartRAW `var<workgroup>` 6x6 X-Trans inverse-distance-weighted bilinear demosaic
/// kernel matching `libimg_raw::DemosaicAlgorithm::XTransBilinear` (`20x20` tile =
/// `1,600 B <= 16 KiB`, serving `radius = 2` from shared memory with a `radius = 5`
/// global-memory fallback for tiny/border crops lacking a same-channel tap).
///
/// `params.dims`: `(width, height, 0, 0)`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
/// `params.wb_gains`: `(wb_r, wb_g, wb_b, 0.0)`.
/// `params.xtrans_bits`: 36 row-major 2-bit RGB indices (`0..16` in `.x`, `16..32` in `.y`, `32..36` in `.z`).
pub const XTRANS_DEMOSAIC_WGSL: &str = r#"
struct XTransDemosaicParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    wb_gains: vec4<f32>,
    xtrans_bits: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: XTransDemosaicParams;
@group(0) @binding(1) var<storage, read> src_cfa: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

const HALO: u32 = 2u;
const S_EDGE: u32 = 20u;
const QNAN_BITS: u32 = 0x7fc00000u;

var<workgroup> shared_cfa: array<u32, 400>; // 20 * 20 * 4 B = 1,600 B

fn is_finite_bits(b: u32) -> bool {
    return (b & 0x7f800000u) != 0x7f800000u;
}

fn xtrans_ch(x: u32, y: u32, xb: vec4<u32>) -> u32 {
    let cell = (y % 6u) * 6u + (x % 6u);
    if (cell < 16u) {
        return (xb.x >> (cell * 2u)) & 3u;
    }
    if (cell < 32u) {
        return (xb.y >> ((cell - 16u) * 2u)) & 3u;
    }
    return (xb.z >> ((cell - 32u) * 2u)) & 3u;
}

fn load_wb_bits(x: u32, y: u32, width: u32, xb: vec4<u32>) -> u32 {
    let raw = src_cfa[y * width + x];
    if (!is_finite_bits(bitcast<u32>(raw))) {
        return QNAN_BITS;
    }
    let ch = xtrans_ch(x, y, xb);
    var gain = params.wb_gains.y;
    if (ch == 0u) {
        gain = params.wb_gains.x;
    } else if (ch == 2u) {
        gain = params.wb_gains.z;
    }
    let scaled = raw * gain;
    let sb = bitcast<u32>(scaled);
    return select(QNAN_BITS, sb, is_finite_bits(sb));
}

fn idw_channel(
    x: u32,
    y: u32,
    cx: u32,
    cy: u32,
    width: u32,
    height: u32,
    ch: u32,
    fallback: f32,
    xb: vec4<u32>,
) -> f32 {
    var has_base = false;
    var base = 0.0;
    var diff_sum = 0.0;
    var w_sum = 0.0;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let ny = i32(y) + dy;
        if (ny < 0 || u32(ny) >= height) {
            continue;
        }
        let sy = u32(i32(cy) + dy);
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let nx = i32(x) + dx;
            if (nx < 0 || u32(nx) >= width) {
                continue;
            }
            if (xtrans_ch(u32(nx), u32(ny), xb) != ch) {
                continue;
            }
            let nb = shared_cfa[sy * S_EDGE + u32(i32(cx) + dx)];
            if (!is_finite_bits(nb)) {
                continue;
            }
            let val = bitcast<f32>(nb);
            let wt = 1.0 / f32(dx * dx + dy * dy);
            if (!has_base) {
                base = val;
                has_base = true;
            }
            diff_sum = diff_sum + wt * (val - base);
            w_sum = w_sum + wt;
        }
    }
    if (has_base && w_sum > 0.0) {
        let out_v = base + diff_sum / w_sum;
        return select(base, out_v, is_finite_bits(bitcast<u32>(out_v)));
    }

    for (var dy = -5; dy <= 5; dy = dy + 1) {
        let ny = i32(y) + dy;
        if (ny < 0 || u32(ny) >= height) {
            continue;
        }
        for (var dx = -5; dx <= 5; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let nx = i32(x) + dx;
            if (nx < 0 || u32(nx) >= width) {
                continue;
            }
            if (xtrans_ch(u32(nx), u32(ny), xb) != ch) {
                continue;
            }
            let nb = load_wb_bits(u32(nx), u32(ny), width, xb);
            if (!is_finite_bits(nb)) {
                continue;
            }
            let val = bitcast<f32>(nb);
            let wt = 1.0 / f32(dx * dx + dy * dy);
            if (!has_base) {
                base = val;
                has_base = true;
            }
            diff_sum = diff_sum + wt * (val - base);
            w_sum = w_sum + wt;
        }
    }
    if (has_base && w_sum > 0.0) {
        let out_v = base + diff_sum / w_sum;
        return select(base, out_v, is_finite_bits(bitcast<u32>(out_v)));
    }
    return fallback;
}

@compute @workgroup_size(16, 16, 1)
fn xtrans_demosaic(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let width = params.dims.x;
    let height = params.dims.y;
    let xb = params.xtrans_bits;
    let base_x = i32(wg_id.x * 16u + params.wg_offset.x) - i32(HALO);
    let base_y = i32(wg_id.y * 16u + params.wg_offset.y) - i32(HALO);
    let tid = lid.y * 16u + lid.x;
    for (var i = tid; i < 400u; i = i + 256u) {
        let sy = i / S_EDGE;
        let sx = i - sy * S_EDGE;
        let gx = base_x + i32(sx);
        let gy = base_y + i32(sy);
        if (gx >= 0 && gy >= 0 && u32(gx) < width && u32(gy) < height) {
            shared_cfa[i] = load_wb_bits(u32(gx), u32(gy), width, xb);
        } else {
            shared_cfa[i] = QNAN_BITS;
        }
    }
    workgroupBarrier();

    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= width || y >= height) {
        return;
    }

    let cx = lid.x + HALO;
    let cy = lid.y + HALO;
    let cb = shared_cfa[cy * S_EDGE + cx];
    let center = select(0.0, bitcast<f32>(cb), is_finite_bits(cb));
    let native = xtrans_ch(x, y, xb);
    var rgb = vec3<f32>(center, center, center);
    if (native != 0u) {
        rgb.x = idw_channel(x, y, cx, cy, width, height, 0u, center, xb);
    }
    if (native != 1u) {
        rgb.y = idw_channel(x, y, cx, cy, width, height, 1u, center, xb);
    }
    if (native != 2u) {
        rgb.z = idw_channel(x, y, cx, cy, width, height, 2u, center, xb);
    }
    dst_rgba[y * width + x] = vec4<f32>(rgb, 1.0);
}
"#;

/// SmartRAW `var<workgroup>` post-demosaic 5x5 edge-preserving bilateral luminance and
/// luma-guided opponent chroma denoise kernel matching `libimg_raw::denoise_rgba_f32`
/// (`20x20` `(Y, Cr, Cb, valid)` tile = `6,400 B <= 16 KiB`), preserving alpha verbatim.
///
/// `params.dims_flags`: `(width, height, flags, 0)` (`bit 0 = do_luma`, `bit 1 = do_chroma`).
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
/// `params.sigmas`: `(inv_2sy2, inv_2sc2, inv_2sl2, 0.0)`.
/// `params.blends`: `(s_cr, s_cb, luma_blend, 0.0)`.
pub const RAW_DENOISE_WGSL: &str = r#"
struct RawDenoiseParams {
    dims_flags: vec4<u32>,
    wg_offset: vec4<u32>,
    sigmas: vec4<f32>,
    blends: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: RawDenoiseParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

const HALO: u32 = 2u;
const S_EDGE: u32 = 20u;

var<workgroup> shared_ycc: array<vec4<f32>, 400>; // 20 * 20 * 16 B = 6,400 B

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

@compute @workgroup_size(16, 16, 1)
fn raw_denoise(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let width = params.dims_flags.x;
    let height = params.dims_flags.y;
    let flags = params.dims_flags.z;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;

    if (flags == 0u) {
        if (x < width && y < height) {
            let idx = y * width + x;
            dst_rgba[idx] = src_rgba[idx];
        }
        return;
    }

    let base_x = i32(wg_id.x * 16u + params.wg_offset.x) - i32(HALO);
    let base_y = i32(wg_id.y * 16u + params.wg_offset.y) - i32(HALO);
    let tid = lid.y * 16u + lid.x;
    for (var i = tid; i < 400u; i = i + 256u) {
        let sy = i / S_EDGE;
        let sx = i - sy * S_EDGE;
        let gx = base_x + i32(sx);
        let gy = base_y + i32(sy);
        var entry = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        if (gx >= 0 && gy >= 0 && u32(gx) < width && u32(gy) < height) {
            let px = src_rgba[u32(gy) * width + u32(gx)];
            if (is_finite_f32(px.x) && is_finite_f32(px.y) && is_finite_f32(px.z)) {
                let lum = 0.2126 * px.x + 0.7152 * px.y + 0.0722 * px.z;
                let cr = px.x - lum;
                let cb = px.z - lum;
                if (is_finite_f32(lum) && is_finite_f32(cr) && is_finite_f32(cb)) {
                    entry = vec4<f32>(lum, cr, cb, 1.0);
                }
            }
        }
        shared_ycc[i] = entry;
    }
    workgroupBarrier();

    if (x >= width || y >= height) {
        return;
    }

    let idx = y * width + x;
    let alpha = src_rgba[idx].w;
    let cx = lid.x + HALO;
    let cy = lid.y + HALO;
    let center = shared_ycc[cy * S_EDGE + cx];
    let yc = center.x;
    let crc = center.y;
    let cbc = center.z;
    let do_luma = (flags & 1u) != 0u;
    let do_chroma = (flags & 2u) != 0u;
    let inv_2sy2 = params.sigmas.x;
    let inv_2sc2 = params.sigmas.y;
    let inv_2sl2 = params.sigmas.z;

    var y_acc = yc;
    var y_wsum = 1.0;
    var cr_acc = crc;
    var cb_acc = cbc;
    var wsum = 1.0;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let sy = u32(i32(cy) + dy);
        let fdy = f32(dy);
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let nb = shared_ycc[sy * S_EDGE + u32(i32(cx) + dx)];
            if (nb.w == 0.0) {
                continue;
            }
            let fdx = f32(dx);
            let d2 = fdx * fdx + fdy * fdy;
            let d_y = nb.x - yc;
            let dy2 = d_y * d_y;
            if (do_luma) {
                let arg_l = -0.125 * d2 - dy2 * inv_2sl2;
                if (is_finite_f32(arg_l) && arg_l > -104.0) {
                    let wt_l = exp(arg_l);
                    if (wt_l > 0.0) {
                        y_acc = y_acc + nb.x * wt_l;
                        y_wsum = y_wsum + wt_l;
                    }
                }
            }
            if (do_chroma) {
                let d_cr = nb.y - crc;
                let d_cb = nb.z - cbc;
                let arg_c = -0.125 * d2 - dy2 * inv_2sy2 - (d_cr * d_cr + d_cb * d_cb) * inv_2sc2;
                if (is_finite_f32(arg_c) && arg_c > -104.0) {
                    let wt = exp(arg_c);
                    if (wt > 0.0) {
                        cr_acc = cr_acc + nb.y * wt;
                        cb_acc = cb_acc + nb.z * wt;
                        wsum = wsum + wt;
                    }
                }
            }
        }
    }

    let s_cr = params.blends.x;
    let s_cb = params.blends.y;
    let luma_blend = params.blends.z;
    var y_f = yc;
    if (do_luma && is_finite_f32(y_acc)) {
        y_f = yc * (1.0 - luma_blend) + (y_acc / y_wsum) * luma_blend;
    }
    var cr_f = crc;
    var cb_f = cbc;
    if (do_chroma && is_finite_f32(cr_acc) && is_finite_f32(cb_acc)) {
        cr_f = crc * (1.0 - s_cr) + (cr_acc / wsum) * s_cr;
        cb_f = cbc * (1.0 - s_cb) + (cb_acc / wsum) * s_cb;
    }
    let r = y_f + cr_f;
    let b = y_f + cb_f;
    let g = (y_f - 0.2126 * r - 0.0722 * b) / 0.7152;
    if (is_finite_f32(r) && is_finite_f32(g) && is_finite_f32(b)) {
        dst_rgba[idx] = vec4<f32>(r, g, b, alpha);
    } else {
        dst_rgba[idx] = vec4<f32>(0.0, 0.0, 0.0, alpha);
    }
}
"#;

/// Local tone-mapping pass 1: extract exposure-scaled log-luminance moments `(L, L^2)`
/// into `array<vec2<f32>>` matching `libimg_ops::tonemap::apply_local_tone_map_rgba_f32`.
///
/// `params.dims_gain`: `(width, height, exp_gain_bits, 0)`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
pub const LTM_PREP_WGSL: &str = r#"
struct LtmPrepParams {
    dims_gain: vec4<u32>,
    wg_offset: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: LtmPrepParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_pair: array<vec2<f32>>;

const MAX_SCENE_LINEAR: f32 = 1.0e12;
const LOG_LUMA_EPS: f32 = 1.0e-5;

fn sanitize_scaled(x: f32, gain: f32) -> f32 {
    let xb = bitcast<u32>(x);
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

@compute @workgroup_size(16, 16, 1)
fn ltm_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.dims_gain.x;
    let height = params.dims_gain.y;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= width || y >= height) {
        return;
    }
    let idx = y * width + x;
    let px = src_rgba[idx];
    let gain = bitcast<f32>(params.dims_gain.z);
    let r = sanitize_scaled(px.x, gain);
    let g = sanitize_scaled(px.y, gain);
    let b = sanitize_scaled(px.z, gain);
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let l = log(lum + LOG_LUMA_EPS);
    dst_pair[idx] = vec2<f32>(l, l * l);
}
"#;

/// Local tone-mapping horizontal separable box mean over `array<vec2<f32>>` with
/// clamped-to-image window bounds, anchor-shifted Kahan summation, and `var<workgroup>`
/// shared-memory tiling for `radius <= 56` (`16 * 128 * 8 = 16,384 B`).
///
/// `params.dims_rad`: `(width, height, radius, 0)`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
pub const LTM_BOX_H_WGSL: &str = r#"
struct LtmBoxParams {
    dims_rad: vec4<u32>,
    wg_offset: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: LtmBoxParams;
@group(0) @binding(1) var<storage, read> src_pair: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_pair: array<vec2<f32>>;

const MAX_SHARED_RADIUS: u32 = 56u;
const S_STRIDE: u32 = 128u;

var<workgroup> shared_box: array<vec2<f32>, 2048>; // 16 * 128 * 8 B = 16,384 B

@compute @workgroup_size(16, 16, 1)
fn ltm_box_h(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let width = params.dims_rad.x;
    let height = params.dims_rad.y;
    if (width == 0u || height == 0u) {
        return;
    }
    let rx = min(params.dims_rad.z, width - 1u);
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;

    if (rx <= MAX_SHARED_RADIUS) {
        let span = 16u + 2u * rx;
        let base_x = i32(wg_id.x * 16u + params.wg_offset.x) - i32(rx);
        let row_s = lid.y * S_STRIDE;
        for (var sx = lid.x; sx < span; sx = sx + 16u) {
            let gx = base_x + i32(sx);
            if (y < height && gx >= 0 && u32(gx) < width) {
                shared_box[row_s + sx] = src_pair[y * width + u32(gx)];
            } else {
                shared_box[row_s + sx] = vec2<f32>(0.0, 0.0);
            }
        }
        workgroupBarrier();
        if (x >= width || y >= height) {
            return;
        }
        let lo = select(0u, x - rx, x > rx);
        let hi = min(x + rx, width - 1u);
        let s_lo = u32(i32(lo) - base_x);
        let s_hi = u32(i32(hi) - base_x);
        let anchor = shared_box[row_s + s_lo];
        var sum = vec2<f32>(0.0, 0.0);
        var comp = vec2<f32>(0.0, 0.0);
        for (var k = s_lo + 1u; k <= s_hi; k = k + 1u) {
            let d = (shared_box[row_s + k] - anchor) - comp;
            let t = sum + d;
            comp = (t - sum) - d;
            sum = t;
        }
        let cnt = f32(hi - lo + 1u);
        dst_pair[y * width + x] = anchor + sum / cnt;
        return;
    }

    if (x >= width || y >= height) {
        return;
    }
    let lo = select(0u, x - rx, x > rx);
    let hi = min(x + rx, width - 1u);
    let row_off = y * width;
    let anchor = src_pair[row_off + lo];
    var sum = vec2<f32>(0.0, 0.0);
    var comp = vec2<f32>(0.0, 0.0);
    for (var k = lo + 1u; k <= hi; k = k + 1u) {
        let d = (src_pair[row_off + k] - anchor) - comp;
        let t = sum + d;
        comp = (t - sum) - d;
        sum = t;
    }
    let cnt = f32(hi - lo + 1u);
    dst_pair[row_off + x] = anchor + sum / cnt;
}
"#;

/// Local tone-mapping vertical separable box mean over `array<vec2<f32>>` with
/// `var<workgroup>` shared-memory tiling for `radius <= 56` (`128 * 16 * 8 = 16,384 B`)
/// and optional fused self-guided linear-coefficient output (`mode == 1`).
///
/// `params.dims_rad`: `(width, height, radius, mode)` (`0 = mean`, `1 = (a, b)` coeffs).
/// `params.wg_offset`: `(offset_x, offset_y, edge_eps_bits, 0)`.
pub const LTM_BOX_V_WGSL: &str = r#"
struct LtmBoxParams {
    dims_rad: vec4<u32>,
    wg_offset: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: LtmBoxParams;
@group(0) @binding(1) var<storage, read> src_pair: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_pair: array<vec2<f32>>;

const MAX_SHARED_RADIUS: u32 = 56u;

var<workgroup> shared_box: array<vec2<f32>, 2048>; // 128 * 16 * 8 B = 16,384 B

fn finalize_pair(m: vec2<f32>, mode: u32, eps: f32) -> vec2<f32> {
    if (mode == 1u) {
        let mean_i = m.x;
        let var_i = max(m.y - mean_i * mean_i, 0.0);
        let ai = var_i / (var_i + eps);
        return vec2<f32>(ai, (1.0 - ai) * mean_i);
    }
    return m;
}

@compute @workgroup_size(16, 16, 1)
fn ltm_box_v(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let width = params.dims_rad.x;
    let height = params.dims_rad.y;
    if (width == 0u || height == 0u) {
        return;
    }
    let ry = min(params.dims_rad.z, height - 1u);
    let mode = params.dims_rad.w;
    let eps = bitcast<f32>(params.wg_offset.z);
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;

    if (ry <= MAX_SHARED_RADIUS) {
        let span = 16u + 2u * ry;
        let base_y = i32(wg_id.y * 16u + params.wg_offset.y) - i32(ry);
        for (var sy = lid.y; sy < span; sy = sy + 16u) {
            let gy = base_y + i32(sy);
            if (x < width && gy >= 0 && u32(gy) < height) {
                shared_box[sy * 16u + lid.x] = src_pair[u32(gy) * width + x];
            } else {
                shared_box[sy * 16u + lid.x] = vec2<f32>(0.0, 0.0);
            }
        }
        workgroupBarrier();
        if (x >= width || y >= height) {
            return;
        }
        let lo = select(0u, y - ry, y > ry);
        let hi = min(y + ry, height - 1u);
        let s_lo = u32(i32(lo) - base_y);
        let s_hi = u32(i32(hi) - base_y);
        let anchor = shared_box[s_lo * 16u + lid.x];
        var sum = vec2<f32>(0.0, 0.0);
        var comp = vec2<f32>(0.0, 0.0);
        for (var k = s_lo + 1u; k <= s_hi; k = k + 1u) {
            let d = (shared_box[k * 16u + lid.x] - anchor) - comp;
            let t = sum + d;
            comp = (t - sum) - d;
            sum = t;
        }
        let m = anchor + sum / f32(hi - lo + 1u);
        dst_pair[y * width + x] = finalize_pair(m, mode, eps);
        return;
    }

    if (x >= width || y >= height) {
        return;
    }
    let lo = select(0u, y - ry, y > ry);
    let hi = min(y + ry, height - 1u);
    let anchor = src_pair[lo * width + x];
    var sum = vec2<f32>(0.0, 0.0);
    var comp = vec2<f32>(0.0, 0.0);
    for (var k = lo + 1u; k <= hi; k = k + 1u) {
        let d = (src_pair[k * width + x] - anchor) - comp;
        let t = sum + d;
        comp = (t - sum) - d;
        sum = t;
    }
    let m = anchor + sum / f32(hi - lo + 1u);
    dst_pair[y * width + x] = finalize_pair(m, mode, eps);
}
"#;

/// Local tone-mapping gain-application pass: combines smoothed guided-filter `(a, b)`
/// coefficients with exposure-scaled `src_rgba` to apply shadow lift, highlight
/// compression, and local detail gain prior to the shared [`TONEMAP_WGSL`] pass.
///
/// `params.dims`: `(width, height, 0, 0)`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
/// `params.coeffs`: `(exp_gain, shadow_scale, highlight_scale, detail_gain)`.
pub const LTM_APPLY_WGSL: &str = r#"
struct LtmApplyParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    coeffs: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: LtmApplyParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ab_pair: array<vec2<f32>>;

const MAX_SCENE_LINEAR: f32 = 1.0e12;
const LOG_LUMA_EPS: f32 = 1.0e-5;
const LN_MID_GRAY: f32 = -1.7147984;
const LOG2_E: f32 = 1.44269504;

fn sanitize_scaled(x: f32, gain: f32) -> f32 {
    let xb = bitcast<u32>(x);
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

@compute @workgroup_size(16, 16, 1)
fn ltm_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.dims.x;
    let height = params.dims.y;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= width || y >= height) {
        return;
    }
    let idx = y * width + x;
    let px = src_rgba[idx];
    let exp_gain = params.coeffs.x;
    let sr = sanitize_scaled(px.x, exp_gain);
    let sg = sanitize_scaled(px.y, exp_gain);
    let sb = sanitize_scaled(px.z, exp_gain);
    let lum = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
    let li = log(lum + LOG_LUMA_EPS);
    let ab = ab_pair[idx];
    let base = ab.x * li + ab.y;
    let detail = li - base;
    let ev = (base - LN_MID_GRAY) * LOG2_E;
    let sw = 1.0 / (1.0 + exp(clamp(ev + 1.0, -20.0, 20.0)));
    let hw = 1.0 / (1.0 + exp(clamp(1.0 - ev, -20.0, 20.0)));
    let base_adj = base + params.coeffs.y * sw + params.coeffs.z * hw;
    let delta_l = clamp(base_adj + detail * params.coeffs.w - li, -8.0, 8.0);
    let local_gain = exp(delta_l);
    dst_rgba[idx] = vec4<f32>(sr * local_gain, sg * local_gain, sb * local_gain, px.w);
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
    ShaderDescriptor {
        name: "cfa_denoise",
        entry_point: "cfa_denoise",
        source: CFA_DENOISE_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "xtrans_demosaic",
        entry_point: "xtrans_demosaic",
        source: XTRANS_DEMOSAIC_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "raw_denoise",
        entry_point: "raw_denoise",
        source: RAW_DENOISE_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "ltm_prep",
        entry_point: "ltm_prep",
        source: LTM_PREP_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "ltm_box_h",
        entry_point: "ltm_box_h",
        source: LTM_BOX_H_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "ltm_box_v",
        entry_point: "ltm_box_v",
        source: LTM_BOX_V_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "ltm_apply",
        entry_point: "ltm_apply",
        source: LTM_APPLY_WGSL,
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

/// Rewrite a shared-memory-free pointwise WGSL shader's canonical
/// `@compute @workgroup_size(16, 16, 1)` attribute to `wg` and re-validate via `naga`.
pub(crate) fn specialize_pointwise_workgroup(
    name: &str,
    source: &str,
    wg: [u32; 2],
) -> ImgResult<String> {
    const CANON: &str = "@compute @workgroup_size(16, 16, 1)";
    let [wx, wy] = wg;
    if wx == 0 || wy == 0 || wx.saturating_mul(wy) > 1024 {
        return Err(ImgError::malformed(
            format!("invalid specialized workgroup [{wx}, {wy}] for shader '{name}'"),
            None,
        ));
    }
    if source.matches(CANON).count() != 1 {
        return Err(ImgError::malformed(
            format!("shader '{name}' does not contain a unique canonical workgroup attribute"),
            None,
        ));
    }
    let replaced = source.replacen(
        CANON,
        &format!("@compute @workgroup_size({wx}, {wy}, 1)"),
        1,
    );
    let validated = validate_wgsl(name, &replaced)?;
    if validated.workgroup_sizes != [[wx, wy, 1]] || validated.workgroup_storage_bytes != 0 {
        return Err(ImgError::malformed(
            format!(
                "specialized shader '{name}' expected [{wx}, {wy}, 1] with 0 workgroup bytes, got {:?} / {}",
                validated.workgroup_sizes, validated.workgroup_storage_bytes
            ),
            None,
        ));
    }
    Ok(replaced)
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::front::wgsl;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    #[test]
    fn every_builtin_wgsl_shader_passes_strict_naga_validation() {
        let expected: [(&str, usize, bool); 19] = [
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
            ("cfa_denoise", 3, true),
            ("xtrans_demosaic", 3, true),
            ("raw_denoise", 3, true),
            ("ltm_prep", 3, false),
            ("ltm_box_h", 3, true),
            ("ltm_box_v", 3, true),
            ("ltm_apply", 4, false),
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
