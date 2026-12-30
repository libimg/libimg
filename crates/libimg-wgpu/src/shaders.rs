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

macro_rules! opchain_core_wgsl {
    () => {
        r#"
const FLAG_SRGB_TO_LINEAR: u32 = 1u;
const FLAG_GAIN_BIAS: u32 = 2u;
const FLAG_COLOR_MATRIX: u32 = 4u;
const FLAG_LINEAR_TO_SRGB: u32 = 8u;
const FLAG_CLAMP: u32 = 16u;
const FLAG_PREMUL: u32 = 32u;
const FLAG_UNPREMUL: u32 = 64u;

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

fn apply_opchain_px(
    px_in: vec4<f32>,
    flags: u32,
    m_row0: vec4<f32>,
    m_row1: vec4<f32>,
    m_row2: vec4<f32>,
    m_row3: vec4<f32>,
    gain: vec4<f32>,
    bias: vec4<f32>,
    matrix_bias: vec4<f32>,
    clamp_min: vec4<f32>,
    clamp_max: vec4<f32>,
) -> vec4<f32> {
    var px = px_in;

    if ((flags & FLAG_SRGB_TO_LINEAR) != 0u) {
        px = vec4<f32>(
            srgb_to_linear_ch(px.x),
            srgb_to_linear_ch(px.y),
            srgb_to_linear_ch(px.z),
            sanitize_f32(px.w),
        );
    }
    if ((flags & FLAG_GAIN_BIAS) != 0u) {
        px = sanitize_vec4(px) * gain + bias;
    }
    if ((flags & FLAG_COLOR_MATRIX) != 0u) {
        let s = sanitize_vec4(px);
        px = vec4<f32>(
            dot(m_row0, s) + matrix_bias.x,
            dot(m_row1, s) + matrix_bias.y,
            dot(m_row2, s) + matrix_bias.z,
            dot(m_row3, s) + matrix_bias.w,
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
            clamp_safe_f32(px.x, clamp_min.x, clamp_max.x),
            clamp_safe_f32(px.y, clamp_min.y, clamp_max.y),
            clamp_safe_f32(px.z, clamp_min.z, clamp_max.z),
            clamp_safe_f32(px.w, clamp_min.w, clamp_max.w),
        );
    }
    return sanitize_vec4(px);
}
"#
    };
}

/// Fused pointwise `OpChain` compute kernel:
/// `srgb_to_linear -> gain_bias -> color_matrix_3x3 (or 4x4 affine) -> linear_to_srgb -> clamp`,
/// plus premultiply/unpremultiply alpha stages and bit-level NaN/Inf sanitization.
pub const OPCHAIN_WGSL: &str = concat!(
    r#"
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
"#,
    opchain_core_wgsl!(),
    r#"
@compute @workgroup_size(16, 16, 1)
fn opchain(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= params.dims_flags.x || y >= params.dims_flags.y) {
        return;
    }
    let idx = y * params.dims_flags.x + x;
    dst_rgba[idx] = apply_opchain_px(
        src_rgba[idx],
        params.dims_flags.z,
        params.m_row0,
        params.m_row1,
        params.m_row2,
        params.m_row3,
        params.gain,
        params.bias,
        params.matrix_bias,
        params.clamp_min,
        params.clamp_max,
    );
}
"#
);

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

macro_rules! tonemap_core_wgsl {
    () => {
        r#"
const MAX_SCENE_LINEAR: f32 = 1.0e12;
const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 = 4.026069;
const AGX_INV_EV_SPAN: f32 = 1.0 / (AGX_MAX_EV - AGX_MIN_EV);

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

fn apply_tonemap_px(px: vec4<f32>, curve: u32, coeffs: vec4<f32>, extra: vec3<f32>) -> vec4<f32> {
    let gain = coeffs.x;
    let inv_white_sq = coeffs.y;
    let white_scale = coeffs.z;
    let cp = coeffs.w;

    let r = sanitize_scaled(px.x, gain);
    let g = sanitize_scaled(px.y, gain);
    let b = sanitize_scaled(px.z, gain);
    if (r == g && g == b) {
        let v = eval_scalar(r, curve, inv_white_sq, white_scale, extra);
        return vec4<f32>(v, v, v, px.w);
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
    return vec4<f32>(out_rgb, px.w);
}
"#
    };
}

/// Scene-referred global tone-mapping compute kernel matching `libimg_ops::PreparedToneMap`
/// (`0 = Reinhard`, `1 = Aces`, `2 = AgX`, `3 = Filmic`, `4 = AgXSoft`, `5 = AgXPunchy`,
/// `6 = FilmicShoulder`, `7 = FlatLog`, `8 = Sigmoid`), preserving alpha verbatim.
///
/// `params.dims_curve`: `(width, height, curve_code, param_a_bits)`.
/// `params.wg_offset`: `(offset_x, offset_y, param_b_bits, param_c_bits)`.
/// `params.coeffs`: `(exposure_gain, inv_white_sq, white_scale, chroma_preserve)`.
pub const TONEMAP_WGSL: &str = concat!(
    r#"
struct ToneMapParams {
    dims_curve: vec4<u32>,
    wg_offset: vec4<u32>,
    coeffs: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: ToneMapParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}
"#,
    tonemap_core_wgsl!(),
    r#"
@compute @workgroup_size(16, 16, 1)
fn tonemap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= params.dims_curve.x || y >= params.dims_curve.y) {
        return;
    }
    let idx = y * params.dims_curve.x + x;
    let extra = vec3<f32>(
        bitcast<f32>(params.dims_curve.w),
        bitcast<f32>(params.wg_offset.z),
        bitcast<f32>(params.wg_offset.w),
    );
    dst_rgba[idx] = apply_tonemap_px(src_rgba[idx], params.dims_curve.z, params.coeffs, extra);
}
"#
);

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

/// SmartRAW adaptive pre-demosaic 5x5 impulse hot/dead-pixel suppression kernel
/// for Bayer (`pat_code = 0..3`) and 6x6 X-Trans (`pat_code = 4`) CFA planes,
/// matching `libimg_raw::suppress_hot_pixels_cfa`.
///
/// `params.dims_mode`: `(width, height, pat_code, suppress_dead)`.
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
/// `params.coeffs`: `(threshold, strength, 0.0, 0.0)`.
/// `params.xtrans_bits`: `(bits0, bits1, bits2, 0)`.
pub const HOT_PIXEL_WGSL: &str = r#"
struct HotPixelParams {
    dims_mode: vec4<u32>,
    wg_offset: vec4<u32>,
    coeffs: vec4<f32>,
    xtrans_bits: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: HotPixelParams;
@group(0) @binding(1) var<storage, read> src_cfa: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_cfa: array<f32>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_nonneg(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    return x;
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
fn hot_pixel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.dims_mode.x;
    let height = params.dims_mode.y;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= width || y >= height) {
        return;
    }
    let idx = y * width + x;
    let raw = src_cfa[idx];
    let threshold = params.coeffs.x;
    let strength = params.coeffs.y;
    if (threshold == 0.0 || strength == 0.0) {
        dst_cfa[idx] = raw;
        return;
    }
    let pat_code = params.dims_mode.z;
    let suppress_dead = params.dims_mode.w != 0u;
    let xb = params.xtrans_bits;
    let ch = cfa_rgb_ch(x, y, pat_code, xb);

    let y0 = select(0u, y - 2u, y >= 2u);
    let y1 = min(y + 3u, height);
    let x0 = select(0u, x - 2u, x >= 2u);
    let x1 = min(x + 3u, width);

    var nbrs: array<f32, 24>;
    var n = 0u;
    for (var ny = y0; ny < y1; ny = ny + 1u) {
        let row = ny * width;
        for (var nx = x0; nx < x1; nx = nx + 1u) {
            if (nx == x && ny == y) {
                continue;
            }
            let nv = src_cfa[row + nx];
            if (!is_finite_f32(nv)) {
                continue;
            }
            if (cfa_rgb_ch(nx, ny, pat_code, xb) == ch && n < 24u) {
                nbrs[n] = max(nv, 0.0);
                n = n + 1u;
            }
        }
    }
    if (n == 0u) {
        dst_cfa[idx] = sanitize_nonneg(raw);
        return;
    }
    for (var i = 1u; i < n; i = i + 1u) {
        let key = nbrs[i];
        var j = i;
        loop {
            if (j == 0u || nbrs[j - 1u] <= key) {
                break;
            }
            nbrs[j] = nbrs[j - 1u];
            j = j - 1u;
        }
        nbrs[j] = key;
    }
    var med = nbrs[n / 2u];
    if ((n & 1u) == 0u) {
        med = 0.5 * (nbrs[n / 2u - 1u] + nbrs[n / 2u]);
    }
    if (!is_finite_f32(raw)) {
        dst_cfa[idx] = med;
        return;
    }
    let v = max(raw, 0.0);
    if (n < 3u) {
        dst_cfa[idx] = v;
        return;
    }
    let hi = select(nbrs[n - 1u], nbrs[n - 2u], n >= 4u);
    let lo = select(nbrs[0u], nbrs[1u], n >= 4u);
    let iqr = max(nbrs[(3u * (n - 1u)) / 4u] - nbrs[(n - 1u) / 4u], 0.0);
    let margin = threshold * (med + 0.02) + 0.5 * iqr;
    let is_hot = v > hi + margin && v > nbrs[n - 1u];
    let is_dead = suppress_dead && (v + margin < lo) && (v < nbrs[0u]);
    if (is_hot || is_dead) {
        dst_cfa[idx] = sanitize_nonneg(v * (1.0 - strength) + med * strength);
    } else {
        dst_cfa[idx] = v;
    }
}
"#;

/// SmartRAW 4-pass Ratio Corrected Demosaicing (RCD) kernel for 2x2 Bayer
/// planes (`width >= 2, height >= 2`), matching `libimg_raw` `DemosaicAlgorithm::Rcd`.
///
/// `params.dims`: `(width, height, pat_xor, pass)` (`0 = vh_dir`, `1 = green`,
/// `2 = diag R@B/B@R`, `3 = cardinal R/B@G`).
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
/// `params.wb_gains`: `(r, g, b, 0.0)`.
pub const BAYER_RCD_WGSL: &str = r#"
struct BayerRcdParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    wb_gains: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: BayerRcdParams;
@group(0) @binding(1) var<storage, read> src_cfa: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> prev: array<vec4<f32>>;

const EPS: f32 = 1.0e-5;
const EPS_SQ: f32 = 1.0e-12;
const F32_SAFE_MAX: f32 = 3.4028234e38;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn clamp_finite(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    return min(x, F32_SAFE_MAX);
}

fn mirror_bayer(coord: i32, len: i32) -> u32 {
    if (coord >= 0 && coord < len) {
        return u32(coord);
    }
    let last = len - 1;
    let period = 2 * last;
    var r = coord % period;
    if (r < 0) {
        r = r + period;
    }
    if (r > last) {
        r = period - r;
    }
    return u32(r);
}

fn bayer_ch(x: u32, y: u32, pat_xor: u32) -> u32 {
    return (((y & 1u) << 1u) | (x & 1u)) ^ pat_xor;
}

fn load_cfa_wb(x: u32, y: u32, width: u32, pat_xor: u32) -> f32 {
    let raw = src_cfa[y * width + x];
    if (!is_finite_f32(raw) || raw <= 0.0) {
        return 0.0;
    }
    let ch = bayer_ch(x, y, pat_xor);
    var gain = params.wb_gains.y;
    if (ch == 0u) {
        gain = params.wb_gains.x;
    } else if (ch == 3u) {
        gain = params.wb_gains.z;
    }
    let v = raw * gain;
    if (!is_finite_f32(v)) {
        return 1.0e30;
    }
    return min(v, 1.0e30);
}

fn tap_cfa(x: i32, y: i32, dx: i32, dy: i32, w: i32, h: i32, pat_xor: u32) -> f32 {
    let sx = mirror_bayer(x + dx, w);
    let sy = mirror_bayer(y + dy, h);
    return load_cfa_wb(sx, sy, u32(w), pat_xor);
}

fn tap_prev(x: i32, y: i32, dx: i32, dy: i32, w: i32, h: i32) -> vec4<f32> {
    let sx = mirror_bayer(x + dx, w);
    let sy = mirror_bayer(y + dy, h);
    return prev[sy * u32(w) + sx];
}

fn safe_disc(a: f32, b: f32) -> f32 {
    let s = a + b;
    if (!is_finite_f32(s) || s <= EPS_SQ) {
        return 0.5;
    }
    return clamp(a / s, 0.0, 1.0);
}

fn safe_disc_pair_sq(a: f32, b: f32) -> f32 {
    let m = max(a, b);
    if (!is_finite_f32(m)) {
        return 0.5;
    }
    if (m > 1.0e12) {
        let inv = 1.0 / m;
        let sa = a * inv;
        let sb = b * inv;
        return safe_disc(sa * sa, sb * sb);
    }
    return safe_disc(a * a, b * b);
}

fn safe_disc_vh(vd: f32, hd: f32, vt: f32, ht: f32) -> f32 {
    let m = max(max(vd, hd), max(vt, ht));
    if (!is_finite_f32(m)) {
        return 0.5;
    }
    if (m > 1.0e12) {
        let inv = 1.0 / m;
        let svd = vd * inv;
        let shd = hd * inv;
        let svt = vt * inv;
        let sht = ht * inv;
        return safe_disc(svd * svd + 0.0625 * svt * svt, shd * shd + 0.0625 * sht * sht);
    }
    return safe_disc(vd * vd + 0.0625 * vt * vt, hd * hd + 0.0625 * ht * ht);
}

fn green_ratio_est(g_n: f32, c: f32, c_2: f32) -> f32 {
    if (c == c_2) {
        return g_n;
    }
    let ratio = (2.0 * (c + EPS)) / (c + c_2 + 2.0 * EPS);
    return g_n * ratio;
}

fn chroma_est(c_n: f32, g_n: f32, g_c: f32) -> f32 {
    if (g_c == g_n) {
        return c_n;
    }
    let ratio = c_n * ((g_c + EPS) / (g_n + EPS));
    let cap = c_n + 2.0 * max(g_c - g_n, 0.0);
    if (is_finite_f32(ratio)) {
        return clamp(ratio, 0.0, cap);
    }
    return cap;
}

@compute @workgroup_size(16, 16, 1)
fn bayer_rcd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.dims.x;
    let height = params.dims.y;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= width || y >= height) {
        return;
    }
    let pat_xor = params.dims.z;
    let pass_id = params.dims.w;
    let w = i32(width);
    let h = i32(height);
    let ix = i32(x);
    let iy = i32(y);
    let idx = y * width + x;
    let ch = bayer_ch(x, y, pat_xor);

    if (pass_id == 0u) {
        let c = load_cfa_wb(x, y, width, pat_xor);
        let n1 = tap_cfa(ix, iy, 0, -1, w, h, pat_xor);
        let s1 = tap_cfa(ix, iy, 0, 1, w, h, pat_xor);
        let w1 = tap_cfa(ix, iy, -1, 0, w, h, pat_xor);
        let e1 = tap_cfa(ix, iy, 1, 0, w, h, pat_xor);
        let n2 = tap_cfa(ix, iy, 0, -2, w, h, pat_xor);
        let s2 = tap_cfa(ix, iy, 0, 2, w, h, pat_xor);
        let w2 = tap_cfa(ix, iy, -2, 0, w, h, pat_xor);
        let e2 = tap_cfa(ix, iy, 2, 0, w, h, pat_xor);
        let nw = tap_cfa(ix, iy, -1, -1, w, h, pat_xor);
        let ne = tap_cfa(ix, iy, 1, -1, w, h, pat_xor);
        let sw = tap_cfa(ix, iy, -1, 1, w, h, pat_xor);
        let se = tap_cfa(ix, iy, 1, 1, w, h, pat_xor);
        let v_diff = abs(n1 - s1) + abs(2.0 * c - n2 - s2) + 0.5 * (abs(nw - sw) + abs(ne - se));
        let h_diff = abs(w1 - e1) + abs(2.0 * c - w2 - e2) + 0.5 * (abs(nw - ne) + abs(sw - se));
        let v_x = abs(c - 0.5 * (n1 + s1));
        let h_x = abs(c - 0.5 * (w1 + e1));
        let v_tie = max(v_x - h_x, 0.0);
        let h_tie = max(h_x - v_x, 0.0);
        dst[idx] = vec4<f32>(safe_disc_vh(v_diff, h_diff, v_tie, h_tie), 0.0, 0.0, 0.0);
        return;
    }

    if (pass_id == 1u) {
        let c = load_cfa_wb(x, y, width, pat_xor);
        if (ch == 1u || ch == 2u) {
            dst[idx] = vec4<f32>(0.0, c, 0.0, 1.0);
            return;
        }
        let g_n = tap_cfa(ix, iy, 0, -1, w, h, pat_xor);
        let g_s = tap_cfa(ix, iy, 0, 1, w, h, pat_xor);
        let g_w = tap_cfa(ix, iy, -1, 0, w, h, pat_xor);
        let g_e = tap_cfa(ix, iy, 1, 0, w, h, pat_xor);
        let c_n2 = tap_cfa(ix, iy, 0, -2, w, h, pat_xor);
        let c_s2 = tap_cfa(ix, iy, 0, 2, w, h, pat_xor);
        let c_w2 = tap_cfa(ix, iy, -2, 0, w, h, pat_xor);
        let c_e2 = tap_cfa(ix, iy, 2, 0, w, h, pat_xor);
        let g_n3 = tap_cfa(ix, iy, 0, -3, w, h, pat_xor);
        let g_s3 = tap_cfa(ix, iy, 0, 3, w, h, pat_xor);
        let g_w3 = tap_cfa(ix, iy, -3, 0, w, h, pat_xor);
        let g_e3 = tap_cfa(ix, iy, 3, 0, w, h, pat_xor);
        let ns_mid = 0.5 * abs(g_n - g_s);
        let we_mid = 0.5 * abs(g_w - g_e);
        let n_grad = EPS + abs(c - c_n2) + abs(g_n - g_n3) + ns_mid;
        let s_grad = EPS + abs(c - c_s2) + abs(g_s - g_s3) + ns_mid;
        let w_grad = EPS + abs(c - c_w2) + abs(g_w - g_w3) + we_mid;
        let e_grad = EPS + abs(c - c_e2) + abs(g_e - g_e3) + we_mid;
        let n_est = green_ratio_est(g_n, c, c_n2);
        let s_est = green_ratio_est(g_s, c, c_s2);
        let w_est = green_ratio_est(g_w, c, c_w2);
        let e_est = green_ratio_est(g_e, c, c_e2);
        // Accumulate offsets relative to `g_n` (and evaluate the smaller-weight
        // side of each directional lerp) to avoid double-rounding `1.0 + O(EPS)`
        // on flat-green clipped edges where Pass 4 divides `|g_c - g_n|` by `EPS`.
        let n_d = n_est - g_n;
        let s_d = s_est - g_n;
        let w_d = w_est - g_n;
        let e_d = e_est - g_n;
        var v_d = n_d + (s_d - n_d) * safe_disc(n_grad, s_grad);
        if (s_grad < n_grad) {
            v_d = s_d + (n_d - s_d) * safe_disc(s_grad, n_grad);
        }
        var h_d = w_d + (e_d - w_d) * safe_disc(w_grad, e_grad);
        if (e_grad < w_grad) {
            h_d = e_d + (w_d - e_d) * safe_disc(e_grad, w_grad);
        }
        let vh = 0.5 * prev[idx].x + 0.125 * (
            tap_prev(ix, iy, 0, -1, w, h).x
            + tap_prev(ix, iy, 0, 1, w, h).x
            + tap_prev(ix, iy, -1, 0, w, h).x
            + tap_prev(ix, iy, 1, 0, w, h).x
        );
        let g = clamp_finite(g_n + (v_d + (h_d - v_d) * vh));
        if (ch == 0u) {
            dst[idx] = vec4<f32>(c, g, 0.0, 1.0);
        } else {
            dst[idx] = vec4<f32>(0.0, g, c, 1.0);
        }
        return;
    }

    if (pass_id == 2u) {
        var p = prev[idx];
        if (ch == 1u || ch == 2u) {
            dst[idx] = p;
            return;
        }
        let g_c = p.y;
        let c_nw = tap_cfa(ix, iy, -1, -1, w, h, pat_xor);
        let c_se = tap_cfa(ix, iy, 1, 1, w, h, pat_xor);
        let c_ne = tap_cfa(ix, iy, 1, -1, w, h, pat_xor);
        let c_sw = tap_cfa(ix, iy, -1, 1, w, h, pat_xor);
        let g_nw = tap_prev(ix, iy, -1, -1, w, h).y;
        let g_se = tap_prev(ix, iy, 1, 1, w, h).y;
        let g_ne = tap_prev(ix, iy, 1, -1, w, h).y;
        let g_sw = tap_prev(ix, iy, -1, 1, w, h).y;
        let p_mid = 0.5 * abs(c_nw - c_se);
        let q_mid = 0.5 * abs(c_ne - c_sw);
        let nw_grad = EPS + abs(g_c - g_nw) + abs(g_nw - tap_prev(ix, iy, -2, -2, w, h).y) + p_mid;
        let se_grad = EPS + abs(g_c - g_se) + abs(g_se - tap_prev(ix, iy, 2, 2, w, h).y) + p_mid;
        let ne_grad = EPS + abs(g_c - g_ne) + abs(g_ne - tap_prev(ix, iy, 2, -2, w, h).y) + q_mid;
        let sw_grad = EPS + abs(g_c - g_sw) + abs(g_sw - tap_prev(ix, iy, -2, 2, w, h).y) + q_mid;
        let p_diff = abs(g_nw - g_se) + abs(c_nw - c_se) + abs(2.0 * g_c - g_nw - g_se);
        let q_diff = abs(g_ne - g_sw) + abs(c_ne - c_sw) + abs(2.0 * g_c - g_ne - g_sw);
        let pq = safe_disc_pair_sq(p_diff, q_diff);
        let p_a = chroma_est(c_nw, g_nw, g_c);
        let p_b = chroma_est(c_se, g_se, g_c);
        let q_a = chroma_est(c_ne, g_ne, g_c);
        let q_b = chroma_est(c_sw, g_sw, g_c);
        let p_est = p_a + (p_b - p_a) * safe_disc(nw_grad, se_grad);
        let q_est = q_a + (q_b - q_a) * safe_disc(ne_grad, sw_grad);
        let opp = clamp_finite(p_est + (q_est - p_est) * pq);
        if (ch == 0u) {
            p.z = opp;
        } else {
            p.x = opp;
        }
        dst[idx] = p;
        return;
    }

    var p = prev[idx];
    if (ch == 0u || ch == 3u) {
        dst[idx] = p;
        return;
    }
    let pn = tap_prev(ix, iy, 0, -1, w, h);
    let ps = tap_prev(ix, iy, 0, 1, w, h);
    let pw = tap_prev(ix, iy, -1, 0, w, h);
    let pe = tap_prev(ix, iy, 1, 0, w, h);
    let g_c = p.y;
    let ns_g = abs(pn.y - ps.y);
    let we_g = abs(pw.y - pe.y);
    let v_t = safe_disc(EPS + abs(g_c - pn.y) + 0.5 * ns_g, EPS + abs(g_c - ps.y) + 0.5 * ns_g);
    let h_t = safe_disc(EPS + abs(g_c - pw.y) + 0.5 * we_g, EPS + abs(g_c - pe.y) + 0.5 * we_g);
    let v_g_diff = ns_g + abs(2.0 * g_c - pn.y - ps.y);
    let h_g_diff = we_g + abs(2.0 * g_c - pw.y - pe.y);

    let r_vh = safe_disc_pair_sq(v_g_diff + abs(pn.x - ps.x), h_g_diff + abs(pw.x - pe.x));
    let r_vn = chroma_est(pn.x, pn.y, g_c);
    let r_vs = chroma_est(ps.x, ps.y, g_c);
    let r_hw = chroma_est(pw.x, pw.y, g_c);
    let r_he = chroma_est(pe.x, pe.y, g_c);
    let r_v = r_vn + (r_vs - r_vn) * v_t;
    let r_h = r_hw + (r_he - r_hw) * h_t;
    p.x = clamp_finite(r_v + (r_h - r_v) * r_vh);

    let b_vh = safe_disc_pair_sq(v_g_diff + abs(pn.z - ps.z), h_g_diff + abs(pw.z - pe.z));
    let b_vn = chroma_est(pn.z, pn.y, g_c);
    let b_vs = chroma_est(ps.z, ps.y, g_c);
    let b_hw = chroma_est(pw.z, pw.y, g_c);
    let b_he = chroma_est(pe.z, pe.y, g_c);
    let b_v = b_vn + (b_vs - b_vn) * v_t;
    let b_h = b_hw + (b_he - b_hw) * h_t;
    p.z = clamp_finite(b_v + (b_h - b_v) * b_vh);
    p.w = 1.0;
    dst[idx] = p;
}
"#;

/// SmartRAW 6-pass AMaZE (and `DualRcdAmaze` when `wg_offset.z != 0`) kernel
/// for 2x2 Bayer planes (`width >= 2, height >= 2`), matching `libimg_raw`
/// `DemosaicAlgorithm::{Amaze, DualRcdAmaze}`.
///
/// `params.dims`: `(width, height, pat_xor, pass)` (`0 = hv`, `1 = var`,
/// `2 = lmmse_green`, `3 = nyq_refine`, `4 = diag_chroma`, `5 = card_emit`).
/// `params.wg_offset`: `(offset_x, offset_y, blend_rcd, 0)`.
/// `params.wb_gains`: `(r, g, b, 0.0)`.
pub const BAYER_AMAZE_WGSL: &str = r#"
struct BayerAmazeParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    wb_gains: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: BayerAmazeParams;
@group(0) @binding(1) var<storage, read> src_cfa: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux_a: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> aux_b: array<vec4<f32>>;

const EPS: f32 = 1.0e-5;
const MAX_SAMPLE: f32 = 1.0e12;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_nonneg(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    return x;
}

fn mirror_bayer(coord: i32, len: i32) -> u32 {
    if (coord >= 0 && coord < len) {
        return u32(coord);
    }
    let last = len - 1;
    let period = 2 * last;
    var r = coord % period;
    if (r < 0) {
        r = r + period;
    }
    if (r > last) {
        r = period - r;
    }
    return u32(r);
}

fn bayer_ch(x: u32, y: u32, pat_xor: u32) -> u32 {
    return (((y & 1u) << 1u) | (x & 1u)) ^ pat_xor;
}

fn load_cfa_wb(x: u32, y: u32, width: u32, pat_xor: u32) -> f32 {
    let raw = src_cfa[y * width + x];
    if (!is_finite_f32(raw) || raw <= 0.0) {
        return 0.0;
    }
    let ch = bayer_ch(x, y, pat_xor);
    var gain = params.wb_gains.y;
    if (ch == 0u) {
        gain = params.wb_gains.x;
    } else if (ch == 3u) {
        gain = params.wb_gains.z;
    }
    let v = raw * gain;
    if (!is_finite_f32(v)) {
        return MAX_SAMPLE;
    }
    return clamp(v, 0.0, MAX_SAMPLE);
}

fn tap_cfa(x: i32, y: i32, dx: i32, dy: i32, w: i32, h: i32, pat_xor: u32) -> f32 {
    return load_cfa_wb(mirror_bayer(x + dx, w), mirror_bayer(y + dy, h), u32(w), pat_xor);
}

fn tap_a(x: i32, y: i32, dx: i32, dy: i32, w: i32, h: i32) -> vec4<f32> {
    return aux_a[mirror_bayer(y + dy, h) * u32(w) + mirror_bayer(x + dx, w)];
}

fn tap_b(x: i32, y: i32, dx: i32, dy: i32, w: i32, h: i32) -> vec4<f32> {
    return aux_b[mirror_bayer(y + dy, h) * u32(w) + mirror_bayer(x + dx, w)];
}

fn safe_disc(a: f32, b: f32) -> f32 {
    let s = a + b;
    if (is_finite_f32(s) && s > 1.0e-12) {
        return clamp(a / s, 0.0, 1.0);
    }
    return 0.5;
}

fn lmmse_1d(cd_m: f32, cd_0: f32, cd_p: f32, mu_m: f32, mu_0: f32, mu_p: f32) -> vec2<f32> {
    let dm = mu_m - mu_0;
    let dp = mu_p - mu_0;
    let dmp = mu_p - mu_m;
    let sig = dm * dm + dp * dp + 0.5 * (dmp * dmp);
    let em = cd_m - mu_m;
    let e0 = cd_0 - mu_0;
    let ep = cd_p - mu_p;
    let err = em * em + e0 * e0 + ep * ep;
    let den = err + sig + 1.0e-8;
    var k = 0.5;
    if (is_finite_f32(den) && den > 0.0) {
        k = clamp(err / den, 0.0, 1.0);
    }
    return vec2<f32>(cd_0 + k * (mu_0 - cd_0), k);
}

fn interp_card_cd(
    gc: f32, vg: f32, hg: f32, vt: f32, ht: f32,
    dn: f32, ds: f32, dw: f32, de: f32,
) -> f32 {
    let vd = vg + abs(dn - ds);
    let hd = hg + abs(dw - de);
    let s = vd + hd;
    var vh = 0.5;
    if (is_finite_f32(s) && s > 1.0e-6) {
        let rv = vd / s;
        let rh = hd / s;
        vh = safe_disc(rv * rv, rh * rh);
    }
    let ve = dn + (ds - dn) * vt;
    let he = dw + (de - dw) * ht;
    return sanitize_nonneg(gc - (ve + (he - ve) * vh));
}

fn blend_dual(a: f32, r: f32, rcd_w: f32) -> f32 {
    let rs = select(a, max(r, 0.0), is_finite_f32(r));
    return sanitize_nonneg(a + (rs - a) * rcd_w);
}

@compute @workgroup_size(16, 16, 1)
fn bayer_amaze(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.dims.x;
    let height = params.dims.y;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= width || y >= height) {
        return;
    }
    let pat_xor = params.dims.z;
    let pass_id = params.dims.w;
    let w = i32(width);
    let h = i32(height);
    let ix = i32(x);
    let iy = i32(y);
    let idx = y * width + x;
    let ch = bayer_ch(x, y, pat_xor);
    let is_chroma = (ch == 0u || ch == 3u);

    if (pass_id == 0u) {
        let c = load_cfa_wb(x, y, width, pat_xor);
        let sgn = select(-1.0, 1.0, is_chroma);
        let w3 = tap_cfa(ix, iy, -3, 0, w, h, pat_xor);
        let w2 = tap_cfa(ix, iy, -2, 0, w, h, pat_xor);
        let w1 = tap_cfa(ix, iy, -1, 0, w, h, pat_xor);
        let e1 = tap_cfa(ix, iy, 1, 0, w, h, pat_xor);
        let e2 = tap_cfa(ix, iy, 2, 0, w, h, pat_xor);
        let e3 = tap_cfa(ix, iy, 3, 0, w, h, pat_xor);
        let n3 = tap_cfa(ix, iy, 0, -3, w, h, pat_xor);
        let n2 = tap_cfa(ix, iy, 0, -2, w, h, pat_xor);
        let n1 = tap_cfa(ix, iy, 0, -1, w, h, pat_xor);
        let s1 = tap_cfa(ix, iy, 0, 1, w, h, pat_xor);
        let s2 = tap_cfa(ix, iy, 0, 2, w, h, pat_xor);
        let s3 = tap_cfa(ix, iy, 0, 3, w, h, pat_xor);

        let we_abs = abs(w1 - e1);
        let we_mid = 0.5 * we_abs;
        let t_h = safe_disc(
            EPS + abs(c - w2) + abs(w1 - w3) + we_mid,
            EPS + abs(c - e2) + abs(e1 - e3) + we_mid,
        );
        let est_w = w1 + 0.5 * (c - w2);
        let est_e = e1 + 0.5 * (c - e2);
        let cd_h = sgn * ((est_w + (est_e - est_w) * t_h) - c);
        let dh = we_abs + abs(c - 0.5 * (w2 + e2));

        let ns_abs = abs(n1 - s1);
        let ns_mid = 0.5 * ns_abs;
        let t_v = safe_disc(
            EPS + abs(c - n2) + abs(n1 - n3) + ns_mid,
            EPS + abs(c - s2) + abs(s1 - s3) + ns_mid,
        );
        let est_n = n1 + 0.5 * (c - n2);
        let est_s = s1 + 0.5 * (c - s2);
        let cd_v = sgn * ((est_n + (est_s - est_n) * t_v) - c);
        let dv = ns_abs + abs(c - 0.5 * (n2 + s2));
        dst[idx] = vec4<f32>(cd_h, cd_v, dh, dv);
        return;
    }

    if (pass_id == 1u) {
        let hm2 = tap_a(ix, iy, -2, 0, w, h).x;
        let hm1 = tap_a(ix, iy, -1, 0, w, h).x;
        let c0 = aux_a[idx];
        let hp1 = tap_a(ix, iy, 1, 0, w, h).x;
        let hp2 = tap_a(ix, iy, 2, 0, w, h).x;
        let mu_h = 0.0625 * (hm2 + hp2) + 0.25 * (hm1 + hp1) + 0.375 * c0.x;
        let eh = abs(c0.x - hm1) + abs(c0.x - hp1) + 0.5 * (abs(hm1 - hm2) + abs(hp1 - hp2));

        let vm2 = tap_a(ix, iy, 0, -2, w, h).y;
        let vm1 = tap_a(ix, iy, 0, -1, w, h).y;
        let vp1 = tap_a(ix, iy, 0, 1, w, h).y;
        let vp2 = tap_a(ix, iy, 0, 2, w, h).y;
        let mu_v = 0.0625 * (vm2 + vp2) + 0.25 * (vm1 + vp1) + 0.375 * c0.y;
        let ev = abs(c0.y - vm1) + abs(c0.y - vp1) + 0.5 * (abs(vm1 - vm2) + abs(vp1 - vp2));
        dst[idx] = vec4<f32>(eh, ev, mu_h, mu_v);
        return;
    }

    if (pass_id == 2u) {
        let c = load_cfa_wb(x, y, width, pat_xor);
        if (!is_chroma) {
            dst[idx] = vec4<f32>(c, 0.0, 0.0, 0.0);
            return;
        }
        let a0 = aux_a[idx];
        let al = tap_a(ix, iy, -1, 0, w, h);
        let ar = tap_a(ix, iy, 1, 0, w, h);
        let au = tap_a(ix, iy, 0, -1, w, h);
        let ad = tap_a(ix, iy, 0, 1, w, h);
        let a_diag = tap_a(ix, iy, -1, -1, w, h).zw + tap_a(ix, iy, 1, -1, w, h).zw
            + tap_a(ix, iy, -1, 1, w, h).zw + tap_a(ix, iy, 1, 1, w, h).zw;
        let d_sum = 2.0 * a0.zw + (al.zw + ar.zw + au.zw + ad.zw) + 0.5 * a_diag;

        let b0 = aux_b[idx];
        let bl = tap_b(ix, iy, -1, 0, w, h);
        let br = tap_b(ix, iy, 1, 0, w, h);
        let bu = tap_b(ix, iy, 0, -1, w, h);
        let bd = tap_b(ix, iy, 0, 1, w, h);
        let b_diag = tap_b(ix, iy, -1, -1, w, h).xy + tap_b(ix, iy, 1, -1, w, h).xy
            + tap_b(ix, iy, -1, 1, w, h).xy + tap_b(ix, iy, 1, 1, w, h).xy;
        let e_sum = 2.0 * b0.xy + (bl.xy + br.xy + bu.xy + bd.xy) + 0.5 * b_diag;

        let ah = e_sum.x + 0.25 * d_sum.x;
        let av = e_sum.y + 0.25 * d_sum.y;
        let lh = lmmse_1d(al.x, a0.x, ar.x, bl.z, b0.z, br.z);
        let lv = lmmse_1d(au.y, a0.y, ad.y, bu.w, b0.w, bd.w);
        let s = ah + av;
        var w_h = 0.5;
        if (is_finite_f32(s) && s > 1.0e-6) {
            let rh = ah / s;
            let rv = av / s;
            let h2 = rh * rh;
            let v2 = rv * rv;
            w_h = safe_disc(v2 * v2, h2 * h2);
        }
        let osc_h = abs(a0.x - b0.z);
        let osc_v = abs(a0.y - b0.w);
        let osc_min = min(osc_h, osc_v);
        let osc_max = max(osc_h, osc_v);
        var nyq = 0.0;
        if (osc_min > 1.0e-3) {
            nyq = (osc_min / (osc_max + EPS)) * min(lh.y, lv.y);
        }
        let d = lv.x + (lh.x - lv.x) * w_h;
        dst[idx] = vec4<f32>(sanitize_nonneg(c + d), d, nyq, 0.0);
        return;
    }

    if (pass_id == 3u) {
        let p = aux_a[idx];
        if (!is_chroma || p.z <= 1.0e-4) {
            dst[idx] = p;
            return;
        }
        let cc = load_cfa_wb(x, y, width, pat_xor);
        let gc = p.x;
        let wn = 1.0 / (1.0e-4 + abs(cc - tap_cfa(ix, iy, 0, -2, w, h, pat_xor))
            + abs(gc - tap_a(ix, iy, 0, -1, w, h).x));
        let ws = 1.0 / (1.0e-4 + abs(cc - tap_cfa(ix, iy, 0, 2, w, h, pat_xor))
            + abs(gc - tap_a(ix, iy, 0, 1, w, h).x));
        let ww = 1.0 / (1.0e-4 + abs(cc - tap_cfa(ix, iy, -2, 0, w, h, pat_xor))
            + abs(gc - tap_a(ix, iy, -1, 0, w, h).x));
        let we = 1.0 / (1.0e-4 + abs(cc - tap_cfa(ix, iy, 2, 0, w, h, pat_xor))
            + abs(gc - tap_a(ix, iy, 1, 0, w, h).x));
        let wsum = wn + ws + ww + we;
        var avg = p.y;
        if (is_finite_f32(wsum) && wsum > 0.0) {
            avg = (wn * tap_a(ix, iy, 0, -2, w, h).y
                + ws * tap_a(ix, iy, 0, 2, w, h).y
                + ww * tap_a(ix, iy, -2, 0, w, h).y
                + we * tap_a(ix, iy, 2, 0, w, h).y) / wsum;
        }
        let d = p.y + 0.5 * p.z * (avg - p.y);
        dst[idx] = vec4<f32>(sanitize_nonneg(cc + d), d, p.z, 0.0);
        return;
    }

    if (pass_id == 4u) {
        let p = aux_a[idx];
        if (!is_chroma) {
            dst[idx] = vec4<f32>(p.x, 0.0, 0.0, 0.0);
            return;
        }
        let gc = p.x;
        let cc = load_cfa_wb(x, y, width, pat_xor);
        let nw = tap_a(ix, iy, -1, -1, w, h);
        let se = tap_a(ix, iy, 1, 1, w, h);
        let ne = tap_a(ix, iy, 1, -1, w, h);
        let sw = tap_a(ix, iy, -1, 1, w, h);
        let p_cd = abs(nw.y - se.y);
        let q_cd = abs(ne.y - sw.y);
        let nw_g = EPS + abs(gc - nw.x) + abs(cc - tap_cfa(ix, iy, -2, -2, w, h, pat_xor)) + 0.5 * p_cd;
        let se_g = EPS + abs(gc - se.x) + abs(cc - tap_cfa(ix, iy, 2, 2, w, h, pat_xor)) + 0.5 * p_cd;
        let ne_g = EPS + abs(gc - ne.x) + abs(cc - tap_cfa(ix, iy, 2, -2, w, h, pat_xor)) + 0.5 * q_cd;
        let sw_g = EPS + abs(gc - sw.x) + abs(cc - tap_cfa(ix, iy, -2, 2, w, h, pat_xor)) + 0.5 * q_cd;
        let p_diff = p_cd + abs(nw.x - se.x) + abs(2.0 * gc - nw.x - se.x);
        let q_diff = q_cd + abs(ne.x - sw.x) + abs(2.0 * gc - ne.x - sw.x);
        let ps = p_diff + q_diff;
        var pq = 0.5;
        if (is_finite_f32(ps) && ps > 1.0e-6) {
            let rp = p_diff / ps;
            let rq = q_diff / ps;
            pq = safe_disc(rp * rp, rq * rq);
        }
        let p_est = nw.y + (se.y - nw.y) * safe_disc(nw_g, se_g);
        let q_est = ne.y + (sw.y - ne.y) * safe_disc(ne_g, sw_g);
        let d_opp = p_est + (q_est - p_est) * pq;
        if (ch == 0u) {
            dst[idx] = vec4<f32>(gc, p.y, d_opp, p.z);
        } else {
            dst[idx] = vec4<f32>(gc, d_opp, p.y, p.z);
        }
        return;
    }

    let p = aux_a[idx];
    let pn = tap_a(ix, iy, 0, -1, w, h);
    let ps = tap_a(ix, iy, 0, 1, w, h);
    let pw = tap_a(ix, iy, -1, 0, w, h);
    let pe = tap_a(ix, iy, 1, 0, w, h);
    let gc = p.x;
    let do_blend = params.wg_offset.z != 0u;
    var rgb = vec3<f32>(0.0);
    var nq = 0.0;
    if (is_chroma) {
        let cc = load_cfa_wb(x, y, width, pat_xor);
        if (ch == 0u) {
            rgb = vec3<f32>(cc, gc, sanitize_nonneg(gc - p.z));
        } else {
            rgb = vec3<f32>(sanitize_nonneg(gc - p.y), gc, cc);
        }
        nq = p.w;
    } else {
        let ns_g = abs(pn.x - ps.x);
        let we_g = abs(pw.x - pe.x);
        let vt = safe_disc(EPS + abs(gc - pn.x) + 0.5 * ns_g, EPS + abs(gc - ps.x) + 0.5 * ns_g);
        let ht = safe_disc(EPS + abs(gc - pw.x) + 0.5 * we_g, EPS + abs(gc - pe.x) + 0.5 * we_g);
        let vg = ns_g + abs(2.0 * gc - pn.x - ps.x);
        let hg = we_g + abs(2.0 * gc - pw.x - pe.x);
        let r = interp_card_cd(gc, vg, hg, vt, ht, pn.y, ps.y, pw.y, pe.y);
        let b = interp_card_cd(gc, vg, hg, vt, ht, pn.z, ps.z, pw.z, pe.z);
        rgb = vec3<f32>(r, gc, b);
        if (do_blend) {
            nq = 0.25 * (pn.w + ps.w + pw.w + pe.w);
        }
    }
    if (do_blend) {
        let inv = 1.0 / (gc + 0.25);
        let grad = (abs(pe.x - pw.x) + abs(ps.x - pn.x)) * inv;
        let hf = (abs(2.0 * gc - pw.x - pe.x) + abs(2.0 * gc - pn.x - ps.x)) * inv;
        let edge_score = max(grad - 0.5 * hf, 0.0);
        let t = clamp((edge_score - 0.12) / (0.55 - 0.12), 0.0, 1.0);
        let rcd_w = (t * t * (3.0 - 2.0 * t)) * (1.0 - 0.85 * clamp(nq, 0.0, 1.0));
        let rcd = aux_b[idx];
        rgb = vec3<f32>(
            blend_dual(rgb.x, rcd.x, rcd_w),
            blend_dual(rgb.y, rcd.y, rcd_w),
            blend_dual(rgb.z, rcd.z, rcd_w),
        );
    }
    dst[idx] = vec4<f32>(rgb, 1.0);
}
"#;

/// SmartRAW multi-scale guided highlight recovery kernel (4x4 pull-push
/// reference pyramid + shifted-mean 7x7 regularized guided affine fit),
/// matching `libimg_raw` `HighlightRecoveryMode::Guided`.
///
/// `params.dims`: `(dst_w, dst_h, src_w, src_h)`.
/// `params.wg_offset`: `(offset_x, offset_y, mode, 0)` (`0 = seed L0`,
/// `1 = pull`, `2 = push`, `3 = apply`).
/// `params.offsets`: `(src_off, dst_off, aux_off, 0)` for modes 1–3;
/// `(src_origin_x, src_origin_y, dst_origin_cx, dst_origin_cy)` for mode 0.
/// `params.grid`: `(grid_w, grid_h, tile_origin_x, tile_origin_y)`.
/// `params.clip_strength`: `(clip_r, clip_g, clip_b, strength)`.
pub const GUIDED_HIGHLIGHT_WGSL: &str = r#"
struct GuidedHighlightParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    offsets: vec4<u32>,
    grid: vec4<u32>,
    clip_strength: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: GuidedHighlightParams;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux: array<vec4<f32>>;

const MAX_SAMPLE: f32 = 1.0e12;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_guided(x: f32, pos_inf_fb: f32) -> f32 {
    let b = bitcast<u32>(x);
    if ((b & 0x7f800000u) == 0x7f800000u) {
        if (b == 0x7f800000u) {
            return clamp(pos_inf_fb, 0.0, MAX_SAMPLE);
        }
        return 0.0;
    }
    if (x <= 0.0) {
        return 0.0;
    }
    return min(x, MAX_SAMPLE);
}

fn is_unclipped_valid(p: vec4<f32>, clip: vec3<f32>) -> bool {
    return is_finite_f32(p.x) && is_finite_f32(p.y) && is_finite_f32(p.z)
        && p.x > 1.0e-4 && p.y > 1.0e-4 && p.z > 1.0e-4
        && p.x < clip.x && p.y < clip.y && p.z < clip.z;
}

fn sample_src_bilinear(base: u32, gw: u32, gh: u32, fx: f32, fy: f32) -> vec4<f32> {
    let x = clamp(fx, 0.0, f32(gw - 1u));
    let y = clamp(fy, 0.0, f32(gh - 1u));
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, gw - 1u);
    let y1 = min(y0 + 1u, gh - 1u);
    let tx = x - f32(x0);
    let ty = y - f32(y0);
    let p00 = src[base + y0 * gw + x0];
    let p10 = src[base + y0 * gw + x1];
    let p01 = src[base + y1 * gw + x0];
    let p11 = src[base + y1 * gw + x1];
    let top = p00 + (p10 - p00) * tx;
    let bot = p01 + (p11 - p01) * tx;
    return top + (bot - top) * ty;
}

fn sample_aux_bilinear(base: u32, gw: u32, gh: u32, fx: f32, fy: f32) -> vec4<f32> {
    let x = clamp(fx, 0.0, f32(gw - 1u));
    let y = clamp(fy, 0.0, f32(gh - 1u));
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, gw - 1u);
    let y1 = min(y0 + 1u, gh - 1u);
    let tx = x - f32(x0);
    let ty = y - f32(y0);
    let p00 = aux[base + y0 * gw + x0];
    let p10 = aux[base + y0 * gw + x1];
    let p01 = aux[base + y1 * gw + x0];
    let p11 = aux[base + y1 * gw + x1];
    let top = p00 + (p10 - p00) * tx;
    let bot = p01 + (p11 - p01) * tx;
    return top + (bot - top) * ty;
}

fn unclipped_guide(rgb: vec3<f32>, ic: vec3<bool>) -> f32 {
    var s = 0.0;
    var n = 0.0;
    if (!ic.x) { s = s + rgb.x; n = n + 1.0; }
    if (!ic.y) { s = s + rgb.y; n = n + 1.0; }
    if (!ic.z) { s = s + rgb.z; n = n + 1.0; }
    if (n > 0.0) { return s / n; }
    return 0.0;
}

@compute @workgroup_size(16, 16, 1)
fn guided_highlight(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_w = params.dims.x;
    let dst_h = params.dims.y;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= dst_w || y >= dst_h) {
        return;
    }
    let src_w = params.dims.z;
    let src_h = params.dims.w;
    let mode = params.wg_offset.z;
    let clip_raw = params.clip_strength.xyz;

    if (mode == 0u) {
        let x0 = params.offsets.x + x * 4u;
        let y0 = params.offsets.y + y * 4u;
        let x1 = min(x0 + 4u, src_w);
        let y1 = min(y0 + 4u, src_h);
        let min_clip = max(min(clip_raw.x, min(clip_raw.y, clip_raw.z)), 1.0e-6);
        var sum = vec3<f32>(0.0);
        var wsum = 0.0;
        var cnt = 0u;
        for (var py = y0; py < y1; py = py + 1u) {
            let row = py * src_w;
            for (var px = x0; px < x1; px = px + 1u) {
                let p = src[row + px];
                if (is_unclipped_valid(p, clip_raw)) {
                    let lum = min(0.2126 * p.x + 0.7152 * p.y + 0.0722 * p.z, MAX_SAMPLE);
                    let wt = clamp(lum / min_clip, 1.0e-3, 4.0);
                    let inv_l = wt / max(lum, 1.0e-9);
                    sum = sum + p.xyz * inv_l;
                    wsum = wsum + wt;
                    cnt = cnt + 1u;
                }
            }
        }
        let d_idx = (params.offsets.w + y) * params.grid.x + (params.offsets.z + x);
        if (wsum > 1.0e-9 && cnt > 0u) {
            let area = f32(max((y1 - y0) * (x1 - x0), 1u));
            let conf = clamp(f32(cnt) / area, 0.0, 1.0);
            dst[d_idx] = vec4<f32>(sum / wsum, conf);
        } else {
            dst[d_idx] = vec4<f32>(0.0);
        }
        return;
    }

    if (mode == 1u) {
        let src_off = params.offsets.x;
        let dst_off = params.offsets.y;
        let py0 = y * 2u;
        let py1 = min(py0 + 2u, src_h);
        let px0 = x * 2u;
        let px1 = min(px0 + 2u, src_w);
        var sum = vec3<f32>(0.0);
        var wsum = 0.0;
        var max_c = 0.0;
        for (var py = py0; py < py1; py = py + 1u) {
            for (var px = px0; px < px1; px = px + 1u) {
                let v = src[src_off + py * src_w + px];
                if (v.w > 0.0) {
                    sum = sum + v.xyz * v.w;
                    wsum = wsum + v.w;
                    max_c = max(max_c, v.w);
                }
            }
        }
        let d_idx = dst_off + y * dst_w + x;
        if (wsum > 1.0e-9) {
            let area = f32(max((py1 - py0) * (px1 - px0), 1u));
            let conf = clamp(0.5 * (wsum / area) + 0.5 * max_c, 0.0, 1.0);
            dst[d_idx] = vec4<f32>(sum / wsum, conf);
        } else {
            dst[d_idx] = vec4<f32>(0.0);
        }
        return;
    }

    if (mode == 2u) {
        let d_idx = params.offsets.y + y * dst_w + x;
        let cell = dst[d_idx];
        let fc = cell.w;
        if (fc >= 0.999) {
            return;
        }
        let fx = (f32(x) + 0.5) * 0.5 - 0.5;
        let fy = (f32(y) + 0.5) * 0.5 - 0.5;
        let par = sample_src_bilinear(params.offsets.x, src_w, src_h, fx, fy);
        let rem = (1.0 - fc) * (par.w * 0.72);
        let tot = fc + rem;
        if (tot > 1.0e-9) {
            dst[d_idx] = vec4<f32>((cell.xyz * fc + par.xyz * rem) / tot, clamp(tot, 0.0, 1.0));
        }
        return;
    }

    // mode == 3: apply guided highlight recovery.
    let idx = y * dst_w + x;
    let raw = src[idx];
    let strength = params.clip_strength.w;
    if (strength == 0.0) {
        dst[idx] = raw;
        return;
    }
    let clip = min(clip_raw, vec3<f32>(MAX_SAMPLE));
    let min_clip = min(clip.x, min(clip.y, clip.z));
    let max_clip = max(clip.x, max(clip.y, clip.z));
    let orig = vec3<f32>(
        sanitize_guided(raw.x, max_clip),
        sanitize_guided(raw.y, max_clip),
        sanitize_guided(raw.z, max_clip),
    );
    let ic = vec3<bool>(orig.x >= clip.x, orig.y >= clip.y, orig.z >= clip.z);
    let n_clip = select(0u, 1u, ic.x) + select(0u, 1u, ic.y) + select(0u, 1u, ic.z);
    if (n_clip == 0u) {
        if (!is_finite_f32(raw.x) || !is_finite_f32(raw.y) || !is_finite_f32(raw.z)) {
            dst[idx] = vec4<f32>(orig, raw.w);
        } else {
            dst[idx] = raw;
        }
        return;
    }
    let inv_s = 1.0 - strength;
    if (n_clip == 3u) {
        let white = max(max_clip, max(orig.x, max(orig.y, orig.z)));
        let out_rgb = max(orig * inv_s + vec3<f32>(white * strength), clip);
        dst[idx] = vec4<f32>(out_rgb, raw.w);
        return;
    }

    let gp = unclipped_guide(orig, ic);
    var max_unclipped = 0.0;
    if (!ic.x) { max_unclipped = max(max_unclipped, orig.x); }
    if (!ic.y) { max_unclipped = max(max_unclipped, orig.y); }
    if (!ic.z) { max_unclipped = max(max_unclipped, orig.z); }

    let y0 = select(0u, y - 3u, y >= 3u);
    let y1 = min(y + 4u, dst_h);
    let x0 = select(0u, x - 3u, x >= 3u);
    let x1 = min(x + 4u, dst_w);
    let min_clip_safe = max(min_clip, 1.0e-6);

    // Shifted one-pass accumulation avoids f32 cancellation in var_g / cov_gc.
    var has_base = false;
    var g_base = 0.0;
    var c_base = vec3<f32>(0.0);
    var wsum = 0.0;
    var spatial_wt = 0.0;
    var sg = 0.0;
    var sgg = 0.0;
    var sc = vec3<f32>(0.0);
    var sgc = vec3<f32>(0.0);
    for (var ny = y0; ny < y1; ny = ny + 1u) {
        let dy = f32(i32(ny) - i32(y));
        let row = ny * dst_w;
        for (var nx = x0; nx < x1; nx = nx + 1u) {
            let np = src[row + nx];
            if (is_unclipped_valid(np, clip_raw)) {
                let dx = f32(i32(nx) - i32(x));
                let sw = 1.0 / (1.0 + 0.5 * (dx * dx + dy * dy));
                let lum = 0.2126 * np.x + 0.7152 * np.y + 0.0722 * np.z;
                let wt = sw * (0.25 + min(lum / min_clip_safe, 2.0));
                let gq = unclipped_guide(np.xyz, ic);
                if (!has_base) {
                    has_base = true;
                    g_base = gq;
                    c_base = np.xyz;
                }
                let dg = gq - g_base;
                let dc = np.xyz - c_base;
                wsum = wsum + wt;
                spatial_wt = spatial_wt + sw;
                sg = sg + wt * dg;
                sgg = sgg + wt * dg * dg;
                sc = sc + dc * wt;
                sgc = sgc + dc * (wt * dg);
            }
        }
    }

    let fx = (f32(x + params.grid.z) + 0.5) * 0.25 - 0.5;
    let fy = (f32(y + params.grid.w) + 0.5) * 0.25 - 0.5;
    let cref = sample_aux_bilinear(params.offsets.z, params.grid.x, params.grid.y, fx, fy);
    let conf = clamp(cref.w, 0.0, 1.0);
    let ref_g = unclipped_guide(cref.xyz, ic);
    let local_w = spatial_wt / (spatial_wt + 1.5);
    let span = max(max_clip - min_clip, 1.0e-4);
    let sat_t = clamp((gp - min_clip) / span, 0.0, 1.0);
    let neutral_pull = 0.35 * sat_t * sat_t * (1.0 - 0.5 * local_w);

    var mg_d = 0.0;
    var mean_g = 0.0;
    var var_g = 0.0;
    var eps = 1.0;
    if (wsum > 1.0e-9) {
        mg_d = sg / wsum;
        mean_g = g_base + mg_d;
        var_g = max(sgg / wsum - mg_d * mg_d, 0.0);
        eps = 0.01 * (mean_g * mean_g + 1.0e-4);
    }

    var out_rgb = orig;
    for (var c = 0u; c < 3u; c = c + 1u) {
        if (!ic[c]) {
            continue;
        }
        var r_coarse = 1.0;
        if (conf > 1.0e-6 && ref_g > 1.0e-6) {
            let raw_r = clamp(cref[c] / ref_g, 0.35, 3.0);
            r_coarse = 1.0 + (raw_r - 1.0) * conf;
        }
        let est_coarse = gp * r_coarse;
        var est = est_coarse;
        if (wsum > 1.0e-9 && mean_g > 1.0e-6) {
            let mc_d = sc[c] / wsum;
            let mean_c = c_base[c] + mc_d;
            let cov_gc = sgc[c] / wsum - mg_d * mc_d;
            let r_prior = clamp(mean_c / mean_g, 0.25, 4.0);
            let a = clamp((cov_gc + eps * r_prior) / (var_g + eps), 0.25, 4.0);
            let b = mean_c - a * mean_g;
            let est_local = a * gp + b;
            est = est_coarse + (est_local - est_coarse) * local_w;
        }
        est = est + (gp - est) * neutral_pull;
        let cap = min(max(max_unclipped * 2.5, clip[c]), MAX_SAMPLE);
        var rec = clip[c];
        if (is_finite_f32(est)) {
            rec = clamp(est, clip[c], cap);
        }
        let blended = max(orig[c] * inv_s + rec * strength, clip[c]);
        out_rgb[c] = max(blended, clip_raw[c]);
    }
    dst[idx] = vec4<f32>(out_rgb, raw.w);
}
"#;

/// SmartRAW radial lateral CA estimation/warp and edge-gated purple/green
/// chromatic defringing kernel, matching `libimg_raw::defringe_rgba_f32`.
///
/// `params.dims`: `(width, height, mode, flags)` (`0 = auto_ca_est` 1x1 wg,
/// `1 = radial CA warp / passthrough`, `2 = 5x5 purple/green defringe`;
/// `flags & 1` adds `ca_buf[0].xy` to manual CA offsets).
/// `params.wg_offset`: `(offset_x, offset_y, 0, 0)`.
/// `params.global_geom`: `(full_w, full_h, origin_x, origin_y)`.
/// `params.inner_rect`: `(ix0, iy0, ix1, iy1)` in global coordinates (mode 0).
/// `params.coeffs`: `(strength, edge_threshold, lateral_ca_red, lateral_ca_blue)`.
pub const DEFRINGE_WGSL: &str = r#"
struct DefringeParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    global_geom: vec4<u32>,
    inner_rect: vec4<u32>,
    coeffs: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: DefringeParams;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ca_buf: array<vec4<f32>>;

var<workgroup> shared_ca: array<vec4<f32>, 512>; // 512 * 16 B = 8,192 B

const MAX_AUTO_CA: f32 = 0.005;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_finite(x: f32) -> f32 {
    if (!is_finite_f32(x)) {
        return 0.0;
    }
    return x;
}

fn sanitize_nonneg(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    return x;
}

fn ca_px_ok(q: vec4<f32>) -> bool {
    return is_finite_f32(q.x) && is_finite_f32(q.y) && is_finite_f32(q.z)
        && q.x >= 0.0 && q.y >= 0.0 && q.z >= 0.0
        && q.x < 0.95 && q.y < 0.95 && q.z < 0.95;
}

// Split the sub-pixel shift `(off_x, off_y)` into integer + fractional parts
// before adding the local pixel coordinate `(px, py)` so tiled and untiled
// executions produce bit-identical interpolation weights even on 50+ MP frames.
fn sample_ch_offset(w: u32, h: u32, ch: u32, px: u32, py: u32, off_x: f32, off_y: f32) -> f32 {
    let lim_x = f32(w);
    let lim_y = f32(h);
    let ox = clamp(sanitize_finite(off_x), -lim_x, lim_x);
    let oy = clamp(sanitize_finite(off_y), -lim_y, lim_y);
    let ix = i32(floor(ox));
    let iy = i32(floor(oy));
    let bx = i32(px) + ix;
    let by = i32(py) + iy;
    let last_x = i32(w - 1u);
    let last_y = i32(h - 1u);
    var x0 = 0u;
    var x1 = 0u;
    var fx = 0.0;
    if (bx >= last_x) {
        x0 = w - 1u;
        x1 = w - 1u;
    } else if (bx >= 0) {
        x0 = u32(bx);
        x1 = x0 + 1u;
        fx = ox - f32(ix);
    }
    var y0 = 0u;
    var y1 = 0u;
    var fy = 0.0;
    if (by >= last_y) {
        y0 = h - 1u;
        y1 = h - 1u;
    } else if (by >= 0) {
        y0 = u32(by);
        y1 = y0 + 1u;
        fy = oy - f32(iy);
    }
    let v00 = sanitize_finite(src[y0 * w + x0][ch]);
    let v10 = sanitize_finite(src[y0 * w + x1][ch]);
    let v01 = sanitize_finite(src[y1 * w + x0][ch]);
    let v11 = sanitize_finite(src[y1 * w + x1][ch]);
    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    return sanitize_finite(top + fy * (bot - top));
}

fn fringe_score(r: f32, g: f32, b: f32) -> f32 {
    let rg = r - g;
    let bg = b - g;
    var purple = 0.0;
    if (bg > 0.0 && rg >= -0.1 * bg) {
        purple = min(max(rg, 0.0), bg) + 0.35 * bg;
    }
    let green = max(g - max(r, b), 0.0);
    return max(purple, green);
}

fn smoothstep_f(e0: f32, e1: f32, x: f32) -> f32 {
    if (e1 <= e0) {
        return select(0.0, 1.0, x >= e1);
    }
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn rec709_luma(r: f32, g: f32, b: f32) -> f32 {
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

@compute @workgroup_size(16, 16, 1)
fn defringe(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let width = params.dims.x;
    let height = params.dims.y;
    let mode = params.dims.z;

    if (mode == 0u) {
        let tid = lid.y * 16u + lid.x;
        let full_w = params.global_geom.x;
        let full_h = params.global_geom.y;
        let ox = params.global_geom.z;
        let oy = params.global_geom.w;
        let cx = 0.5 * f32(full_w);
        let cy = 0.5 * f32(full_h);
        let half_diag = sqrt(cx * cx + cy * cy);
        let inv_scale = 1.0 / max(half_diag, 1.0);

        var num_r = 0.0; var c_nr = 0.0;
        var den_r = 0.0; var c_dr = 0.0;
        var cnt_r = 0.0;
        var num_b = 0.0; var c_nb = 0.0;
        var den_b = 0.0; var c_db = 0.0;
        var cnt_b = 0.0;

        if (full_w >= 16u && full_h >= 16u) {
            let min_r2 = (0.15 * half_diag) * (0.15 * half_diag);
            let step = max(max(full_w, full_h) / 512u, 1u);
            let ix0 = params.inner_rect.x;
            let iy0 = params.inner_rect.y;
            let x_end = min(params.inner_rect.z, full_w - 2u);
            let y_end = min(params.inner_rect.w, full_h - 2u);
            let x_start = select(2u, 2u + ((ix0 - 2u + step - 1u) / step) * step, ix0 > 2u);
            let y_start = select(2u, 2u + ((iy0 - 2u + step - 1u) / step) * step, iy0 > 2u);
            if (x_start < x_end && y_start < y_end) {
                let nx = (x_end - x_start + step - 1u) / step;
                let ny = (y_end - y_start + step - 1u) / step;
                let total = nx * ny;
                for (var s_i = tid; s_i < total; s_i = s_i + 256u) {
                    let sy_i = s_i / nx;
                    let sx_i = s_i - sy_i * nx;
                    let gx_u = x_start + sx_i * step;
                    let gy_u = y_start + sy_i * step;
                    let lx = gx_u - ox;
                    let ly = gy_u - oy;
                    if (lx < 2u || lx + 2u >= width || ly < 2u || ly + 2u >= height) {
                        continue;
                    }
                    let dx = (f32(gx_u) + 0.5) - cx;
                    let dy = (f32(gy_u) + 0.5) - cy;
                    let r2 = dx * dx + dy * dy;
                    if (r2 < min_r2) {
                        continue;
                    }
                    let idx = ly * width + lx;
                    let p = src[idx];
                    let pl = src[idx - 1u];
                    let pr = src[idx + 1u];
                    let pu = src[idx - width];
                    let pd = src[idx + width];
                    let pl2 = src[idx - 2u];
                    let pr2 = src[idx + 2u];
                    let pu2 = src[idx - 2u * width];
                    let pd2 = src[idx + 2u * width];
                    if (!(ca_px_ok(p) && ca_px_ok(pl) && ca_px_ok(pr)
                        && ca_px_ok(pu) && ca_px_ok(pd)
                        && ca_px_ok(pl2) && ca_px_ok(pr2)
                        && ca_px_ok(pu2) && ca_px_ok(pd2))) {
                        continue;
                    }
                    let gx = 0.5 * (pr.y - pl.y);
                    let gy = 0.5 * (pd.y - pu.y);
                    let g_rad = dx * gx + dy * gy;
                    let g_mag = sqrt(gx * gx + gy * gy);
                    if (g_mag <= 0.04 || abs(g_rad) <= 0.5 * g_mag * sqrt(r2)) {
                        continue;
                    }
                    let g_lap = p.y - 0.25 * (pl2.y + pr2.y + pu2.y + pd2.y);

                    let rx = 0.5 * (pr.x - pl.x);
                    let ry = 0.5 * (pd.x - pu.x);
                    let jr = 0.5 * (g_rad + dx * rx + dy * ry);
                    if (abs(jr) > 1.0e-3) {
                        let dr = g_lap - (p.x - 0.25 * (pl2.x + pr2.x + pu2.x + pd2.x));
                        if (abs(dr) <= 0.02 * abs(jr) + 0.05) {
                            let wt = 1.0 / (1.0 + (dr * 10.0) * (dr * 10.0));
                            let jn = jr * inv_scale;
                            let yn = wt * jn * dr - c_nr;
                            let tn = num_r + yn;
                            c_nr = (tn - num_r) - yn;
                            num_r = tn;
                            let yd = wt * jn * jn - c_dr;
                            let td = den_r + yd;
                            c_dr = (td - den_r) - yd;
                            den_r = td;
                            cnt_r = cnt_r + 1.0;
                        }
                    }

                    let bx = 0.5 * (pr.z - pl.z);
                    let by = 0.5 * (pd.z - pu.z);
                    let jb = 0.5 * (g_rad + dx * bx + dy * by);
                    if (abs(jb) > 1.0e-3) {
                        let db = g_lap - (p.z - 0.25 * (pl2.z + pr2.z + pu2.z + pd2.z));
                        if (abs(db) <= 0.02 * abs(jb) + 0.05) {
                            let wt = 1.0 / (1.0 + (db * 10.0) * (db * 10.0));
                            let jn = jb * inv_scale;
                            let yn = wt * jn * db - c_nb;
                            let tn = num_b + yn;
                            c_nb = (tn - num_b) - yn;
                            num_b = tn;
                            let yd = wt * jn * jn - c_db;
                            let td = den_b + yd;
                            c_db = (td - den_b) - yd;
                            den_b = td;
                            cnt_b = cnt_b + 1.0;
                        }
                    }
                }
            }
        }

        shared_ca[tid] = vec4<f32>(num_r, den_r, cnt_r, 0.0);
        shared_ca[256u + tid] = vec4<f32>(num_b, den_b, cnt_b, 0.0);
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                shared_ca[tid] = shared_ca[tid] + shared_ca[tid + stride];
                shared_ca[256u + tid] = shared_ca[256u + tid] + shared_ca[256u + tid + stride];
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            let sr = shared_ca[0u];
            let sb = shared_ca[256u];
            let den_min = 1.0e-3 * inv_scale * inv_scale;
            var auto_r = 0.0;
            if (sr.z >= 16.0 && sr.y > den_min) {
                let s = (sr.x / sr.y) * inv_scale;
                if (is_finite_f32(s)) {
                    auto_r = clamp(s, -MAX_AUTO_CA, MAX_AUTO_CA);
                }
            }
            var auto_b = 0.0;
            if (sb.z >= 16.0 && sb.y > den_min) {
                let s = (sb.x / sb.y) * inv_scale;
                if (is_finite_f32(s)) {
                    auto_b = clamp(s, -MAX_AUTO_CA, MAX_AUTO_CA);
                }
            }
            dst[0u] = vec4<f32>(auto_r, auto_b, 0.0, 0.0);
            dst[1u] = vec4<f32>(sr.x, sr.y, sr.z, inv_scale);
            dst[2u] = vec4<f32>(sb.x, sb.y, sb.z, 0.0);
        }
        return;
    }

    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= width || y >= height) {
        return;
    }
    let idx = y * width + x;
    let raw = src[idx];

    if (mode == 1u) {
        var ca_r = params.coeffs.z;
        var ca_b = params.coeffs.w;
        if ((params.dims.w & 1u) != 0u) {
            let ac = ca_buf[0u];
            ca_r = ca_r + sanitize_finite(ac.x);
            ca_b = ca_b + sanitize_finite(ac.y);
        }
        if (abs(ca_r) <= 1.0e-7 && abs(ca_b) <= 1.0e-7) {
            dst[idx] = raw;
            return;
        }
        let cx = 0.5 * f32(params.global_geom.x);
        let cy = 0.5 * f32(params.global_geom.y);
        let dx = (f32(x + params.global_geom.z) + 0.5) - cx;
        let dy = (f32(y + params.global_geom.w) + 0.5) - cy;
        let r = sample_ch_offset(width, height, 0u, x, y, dx * ca_r, dy * ca_r);
        let g = sanitize_finite(raw.y);
        let b = sample_ch_offset(width, height, 2u, x, y, dx * ca_b, dy * ca_b);
        dst[idx] = vec4<f32>(r, g, b, raw.w);
        return;
    }

    // mode == 2: edge-gated 5x5 purple/green chromatic defringing.
    let strength = params.coeffs.x;
    if (strength <= 0.0) {
        dst[idx] = raw;
        return;
    }
    let r = sanitize_nonneg(raw.x);
    let g = sanitize_nonneg(raw.y);
    let b = sanitize_nonneg(raw.z);
    var out_px = raw;
    if (!is_finite_f32(raw.x) || !is_finite_f32(raw.y) || !is_finite_f32(raw.z)) {
        out_px = vec4<f32>(r, g, b, raw.w);
    }
    let score = fringe_score(r, g, b);
    if (score <= 1.0e-5) {
        dst[idx] = out_px;
        return;
    }
    let yc = rec709_luma(r, g, b);
    let y0 = select(0u, y - 2u, y >= 2u);
    let y1 = min(y + 3u, height);
    let x0 = select(0u, x - 2u, x >= 2u);
    let x1 = min(x + 3u, width);
    var y_min = yc;
    var y_max = yc;
    var cr_acc = 0.0;
    var cb_acc = 0.0;
    var sc_acc = 0.0;
    var wsum = 0.0;
    for (var ny = y0; ny < y1; ny = ny + 1u) {
        let row = ny * width;
        for (var nx = x0; nx < x1; nx = nx + 1u) {
            if (nx == x && ny == y) {
                continue;
            }
            let np = src[row + nx];
            let nr = sanitize_nonneg(np.x);
            let ng = sanitize_nonneg(np.y);
            let nb = sanitize_nonneg(np.z);
            let yn = rec709_luma(nr, ng, nb);
            y_min = min(y_min, yn);
            y_max = max(y_max, yn);
            let ns = fringe_score(nr, ng, nb);
            let wt = 1.0 / (0.02 + ns);
            cr_acc = cr_acc + (nr - yn) * wt;
            cb_acc = cb_acc + (nb - yn) * wt;
            sc_acc = sc_acc + ns * wt;
            wsum = wsum + wt;
        }
    }
    if (wsum <= 1.0e-6) {
        dst[idx] = out_px;
        return;
    }
    let e0 = params.coeffs.y;
    let e1 = min(3.0 * e0 + 0.02, 1.0);
    let contrast = (y_max - y_min) / (y_max + 0.25);
    let edge_gate = smoothstep_f(e0, e1, contrast);
    if (edge_gate <= 0.0) {
        dst[idx] = out_px;
        return;
    }
    let ref_score = sc_acc / wsum;
    let excess = clamp((score - ref_score) / (score + 1.0e-4), 0.0, 1.0);
    let alpha = clamp(strength * edge_gate * excess, 0.0, 1.0);
    if (alpha <= 1.0e-5) {
        dst[idx] = out_px;
        return;
    }
    let cr = (r - yc) + (cr_acc / wsum - (r - yc)) * alpha;
    let cb = (b - yc) + (cb_acc / wsum - (b - yc)) * alpha;
    let nr = max(yc + cr, 0.0);
    let nb = max(yc + cb, 0.0);
    let ng = max((yc - 0.2126 * nr - 0.0722 * nb) / 0.7152, 0.0);
    if (is_finite_f32(nr) && is_finite_f32(ng) && is_finite_f32(nb)) {
        dst[idx] = vec4<f32>(nr, ng, nb, raw.w);
    } else {
        dst[idx] = vec4<f32>(r, g, b, raw.w);
    }
}
"#;

/// Two-pass 6×6 X-Trans directional demosaicing (`BayerF32 -> RgbaF32`),
/// matching `libimg_raw::DemosaicAlgorithm::XTransDirectional`.
///
/// - `pass == 0`: 4-direction gradient-weighted green interpolation with `±2`/`±5`
///   IDW fallback written to `dst[i].y`.
/// - `pass == 1`: bounded color-ratio (`rcd_chroma_est`) R/B interpolation using
///   `aux[i].y` green over `±2`/`±5` neighborhoods, preserving native CFA samples.
pub const XTRANS_DIRECTIONAL_WGSL: &str = r#"
struct XTransPassParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    wb_gains: vec4<f32>,
    xtrans_bits: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: XTransPassParams;
@group(0) @binding(1) var<storage, read> src_cfa: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux: array<vec4<f32>>;

const MAX_SAMPLE: f32 = 1.0e12;
const XTRANS_EPS_SQ: f32 = 1.0e-8;
const XTRANS_CHROMA_EPS_SQ: f32 = 1.0e-6;
const RCD_EPS: f32 = 1.0e-5;
const SQRT2: f32 = 1.41421356237;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_sample(x: f32) -> f32 {
    if (!is_finite_f32(x)) {
        return 0.0;
    }
    return clamp(x, 0.0, MAX_SAMPLE);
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

fn load_wb(x: u32, y: u32, width: u32, ch: u32) -> f32 {
    let raw = src_cfa[y * width + x];
    if (!is_finite_f32(raw)) {
        return 0.0;
    }
    var gain = params.wb_gains.y;
    if (ch == 0u) {
        gain = params.wb_gains.x;
    } else if (ch == 2u) {
        gain = params.wb_gains.z;
    }
    let scaled = raw * gain;
    if (!is_finite_f32(scaled)) {
        return select(0.0, MAX_SAMPLE, raw > 0.0 && gain > 0.0);
    }
    return clamp(scaled, 0.0, MAX_SAMPLE);
}

fn find_along(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    dx: i32,
    dy: i32,
    ch: u32,
    max_step: i32,
    xb: vec4<u32>,
) -> vec2<f32> {
    for (var step = 1; step <= max_step; step = step + 1) {
        let nx = i32(x) + dx * step;
        let ny = i32(y) + dy * step;
        if (nx < 0 || ny < 0 || u32(nx) >= width || u32(ny) >= height) {
            break;
        }
        let ux = u32(nx);
        let uy = u32(ny);
        if (xtrans_ch(ux, uy, xb) == ch) {
            return vec2<f32>(f32(step), load_wb(ux, uy, width, ch));
        }
    }
    return vec2<f32>(0.0, 0.0);
}

fn idw_green(x: u32, y: u32, width: u32, height: u32, fallback: f32, xb: vec4<u32>) -> f32 {
    let radii = array<i32, 2>(2, 5);
    for (var ri = 0u; ri < 2u; ri = ri + 1u) {
        let r = radii[ri];
        var has_base = false;
        var base = 0.0;
        var diff_sum = 0.0;
        var w_sum = 0.0;
        for (var dy = -r; dy <= r; dy = dy + 1) {
            let ny = i32(y) + dy;
            if (ny < 0 || u32(ny) >= height) {
                continue;
            }
            for (var dx = -r; dx <= r; dx = dx + 1) {
                let d2 = dx * dx + dy * dy;
                if (d2 == 0) {
                    continue;
                }
                let nx = i32(x) + dx;
                if (nx < 0 || u32(nx) >= width) {
                    continue;
                }
                let ux = u32(nx);
                let uy = u32(ny);
                if (xtrans_ch(ux, uy, xb) != 1u) {
                    continue;
                }
                let v = load_wb(ux, uy, width, 1u);
                let wt = 1.0 / f32(d2);
                if (!has_base) {
                    base = v;
                    has_base = true;
                }
                diff_sum = diff_sum + wt * (v - base);
                w_sum = w_sum + wt;
            }
        }
        if (has_base && w_sum > 0.0 && is_finite_f32(w_sum)) {
            return sanitize_sample(base + diff_sum / w_sum);
        }
    }
    return fallback;
}

fn rcd_chroma_est(c_n: f32, g_n: f32, g_c: f32) -> f32 {
    if (g_c == g_n) {
        return c_n;
    }
    let ratio = c_n * (g_c + RCD_EPS) / (g_n + RCD_EPS);
    let cap = min(c_n + 2.0 * max(g_c - g_n, 0.0), MAX_SAMPLE);
    if (is_finite_f32(ratio)) {
        return clamp(ratio, 0.0, cap);
    }
    return cap;
}

fn chroma_pixel(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    ch: u32,
    g_c: f32,
    xb: vec4<u32>,
) -> f32 {
    let radii = array<i32, 2>(2, 5);
    for (var ri = 0u; ri < 2u; ri = ri + 1u) {
        let r = radii[ri];
        var has_base = false;
        var base = 0.0;
        var diff_sum = 0.0;
        var w_sum = 0.0;
        for (var dy = -r; dy <= r; dy = dy + 1) {
            let ny = i32(y) + dy;
            if (ny < 0 || u32(ny) >= height) {
                continue;
            }
            for (var dx = -r; dx <= r; dx = dx + 1) {
                let nx = i32(x) + dx;
                if (nx < 0 || u32(nx) >= width) {
                    continue;
                }
                let ux = u32(nx);
                let uy = u32(ny);
                if (xtrans_ch(ux, uy, xb) != ch) {
                    continue;
                }
                let d2 = f32(dx * dx + dy * dy);
                let c_n = load_wb(ux, uy, width, ch);
                let g_n = sanitize_sample(aux[uy * width + ux].y);
                let g_diff = abs(g_c - g_n);
                let est = rcd_chroma_est(c_n, g_n, g_c);
                let wt = 1.0 / (d2 * (g_diff * g_diff + XTRANS_CHROMA_EPS_SQ));
                if (!is_finite_f32(est) || !is_finite_f32(wt) || wt <= 0.0) {
                    continue;
                }
                if (!has_base) {
                    base = est;
                    has_base = true;
                }
                diff_sum = diff_sum + wt * (est - base);
                w_sum = w_sum + wt;
            }
        }
        if (has_base) {
            if (w_sum <= 0.0 || !is_finite_f32(w_sum) || !is_finite_f32(diff_sum)) {
                return sanitize_sample(base);
            }
            return sanitize_sample(base + diff_sum / w_sum);
        }
    }
    return g_c;
}

@compute @workgroup_size(16, 16, 1)
fn xtrans_directional(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.dims.x;
    let height = params.dims.y;
    let pass_id = params.dims.z;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= width || y >= height) {
        return;
    }
    let xb = params.xtrans_bits;
    let idx = y * width + x;
    let native = xtrans_ch(x, y, xb);
    let c = load_wb(x, y, width, native);

    if (pass_id == 0u) {
        if (native == 1u) {
            dst[idx] = vec4<f32>(0.0, c, 0.0, 0.0);
            return;
        }
        let dxs = array<i32, 4>(1, 0, 1, 1);
        let dys = array<i32, 4>(0, 1, 1, -1);
        let lens = array<f32, 4>(1.0, 1.0, SQRT2, SQRT2);
        var has_base = false;
        var base = 0.0;
        var diff_sum = 0.0;
        var w_sum = 0.0;
        for (var d = 0u; d < 4u; d = d + 1u) {
            let dx = dxs[d];
            let dy = dys[d];
            let sl = lens[d];
            let gn = find_along(x, y, width, height, -dx, -dy, 1u, 2, xb);
            let gp = find_along(x, y, width, height, dx, dy, 1u, 2, xb);
            if (gn.x <= 0.0 || gp.x <= 0.0) {
                continue;
            }
            let span = gn.x + gp.x;
            let g_est = gn.y + (gp.y - gn.y) * (gn.x / span);
            var grad = abs(gp.y - gn.y) / (span * sl);
            let cn = find_along(x, y, width, height, -dx, -dy, native, 3, xb);
            if (cn.x > 0.0) {
                grad = grad + 0.5 * abs(c - cn.y) / (cn.x * sl);
            }
            let cp = find_along(x, y, width, height, dx, dy, native, 3, xb);
            if (cp.x > 0.0) {
                grad = grad + 0.5 * abs(c - cp.y) / (cp.x * sl);
            }
            let dist_penalty = 0.5 * span * sl;
            let wt = 1.0 / (dist_penalty * (grad * grad + XTRANS_EPS_SQ));
            if (!is_finite_f32(g_est) || !is_finite_f32(wt) || wt <= 0.0) {
                continue;
            }
            if (!has_base) {
                base = g_est;
                has_base = true;
            }
            diff_sum = diff_sum + wt * (g_est - base);
            w_sum = w_sum + wt;
        }
        var g_out = c;
        if (has_base) {
            if (w_sum <= 0.0 || !is_finite_f32(w_sum) || !is_finite_f32(diff_sum)) {
                g_out = sanitize_sample(base);
            } else {
                g_out = sanitize_sample(base + diff_sum / w_sum);
            }
        } else {
            g_out = idw_green(x, y, width, height, c, xb);
        }
        dst[idx] = vec4<f32>(0.0, g_out, 0.0, 0.0);
        return;
    }

    let g_c = sanitize_sample(aux[idx].y);
    var r = c;
    if (native != 0u) {
        r = chroma_pixel(x, y, width, height, 0u, g_c, xb);
    }
    var b = c;
    if (native != 2u) {
        b = chroma_pixel(x, y, width, height, 2u, g_c, xb);
    }
    let g = select(g_c, c, native == 1u);
    dst[idx] = vec4<f32>(r, g, b, 1.0);
}
"#;

/// Multi-pass 3-stage Markesteijn-style (AHD) 6×6 X-Trans demosaicing
/// (`BayerF32 -> RgbaF32`), matching `libimg_raw::DemosaicAlgorithm::XTransMarkesteijn`
/// with exact 15-pixel cumulative halo (`3 -> 4 -> 7 -> 9 -> 10 -> 13 -> 14 -> 15`).
///
/// Sub-passes (`params.dims.z`):
/// - `0` / `1`: Pass 1a 4-direction candidate green `g_dir` / gradient energy `e_dir`.
/// - `2`: Pass 1b 3×3 neighborhood-smoothed green vote (`aux0=g_dir, aux1=e_dir`).
/// - `3` / `7`: Pass 1c / 2c edge-aware R/B chroma interpolation (`aux0.y=pg`).
/// - `4`: Pass 2a chroma-guided 4-direction candidate green (`aux0=rgb`).
/// - `5`: Pass 2a perceptual homogeneity energy (`aux0=rgb, aux1=g_dir`).
/// - `6`: Pass 2b 3×3 AHD green vote (`aux0=g_dir, aux1=e_dir`, fallback `dst[i].y`).
/// - `8`: Pass 3a color-difference green polish -> `(dr, db, g_new, 0)` (`aux0=rgb`).
/// - `9`: Pass 3b 3×3 median false-color suppression -> `(r, g, b, 1)` (`aux0=diff, aux1=rgb`).
pub const XTRANS_MARKESTEIJN_WGSL: &str = r#"
struct XTransPassParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    wb_gains: vec4<f32>,
    xtrans_bits: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: XTransPassParams;
@group(0) @binding(1) var<storage, read> src_cfa: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux0: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> aux1: array<vec4<f32>>;

const MAX_SAMPLE: f32 = 1.0e12;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_sample(x: f32) -> f32 {
    if (!is_finite_f32(x)) {
        return 0.0;
    }
    return clamp(x, 0.0, MAX_SAMPLE);
}

fn safe_disc(a: f32, b: f32) -> f32 {
    let s = a + b;
    if (s > 1.0e-12 && is_finite_f32(s)) {
        return clamp(a / s, 0.0, 1.0);
    }
    return 0.5;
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

fn load_wb(x: u32, y: u32, width: u32, ch: u32) -> f32 {
    let raw = src_cfa[y * width + x];
    if (!is_finite_f32(raw)) {
        return 0.0;
    }
    var gain = params.wb_gains.y;
    if (ch == 0u) {
        gain = params.wb_gains.x;
    } else if (ch == 2u) {
        gain = params.wb_gains.z;
    }
    let scaled = raw * gain;
    if (!is_finite_f32(scaled)) {
        return select(0.0, MAX_SAMPLE, raw > 0.0 && gain > 0.0);
    }
    return clamp(scaled, 0.0, MAX_SAMPLE);
}

fn find_k3(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    dx: i32,
    dy: i32,
    want_ch: u32,
    xb: vec4<u32>,
) -> vec2<f32> {
    for (var k = 1; k <= 3; k = k + 1) {
        let nx = i32(x) + dx * k;
        let ny = i32(y) + dy * k;
        if (nx < 0 || ny < 0 || u32(nx) >= width || u32(ny) >= height) {
            break;
        }
        let ux = u32(nx);
        let uy = u32(ny);
        if (xtrans_ch(ux, uy, xb) == want_ch) {
            return vec2<f32>(f32(k), load_wb(ux, uy, width, want_ch));
        }
    }
    return vec2<f32>(0.0, 0.0);
}

fn mk_p1a(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    ci: u32,
    c: f32,
    xb: vec4<u32>,
    want_energy: bool,
) -> vec4<f32> {
    let dxs = array<i32, 4>(1, 0, 1, 1);
    let dys = array<i32, 4>(0, 1, 1, -1);
    var gs = vec4<f32>(c, c, c, c);
    var es = vec4<f32>(-1.0, -1.0, -1.0, -1.0);
    if (ci == 1u) {
        if (!want_energy) {
            return gs;
        }
        for (var d = 0u; d < 4u; d = d + 1u) {
            let gm = find_k3(x, y, width, height, -dxs[d], -dys[d], 1u, xb);
            let gp = find_k3(x, y, width, height, dxs[d], dys[d], 1u, xb);
            if (gm.x > 0.0 && gp.x > 0.0) {
                es[d] = abs(c - gm.y) / gm.x + abs(c - gp.y) / gp.x;
            }
        }
        return es;
    }
    for (var d = 0u; d < 4u; d = d + 1u) {
        let dx = dxs[d];
        let dy = dys[d];
        let gm = find_k3(x, y, width, height, -dx, -dy, 1u, xb);
        let gp = find_k3(x, y, width, height, dx, dy, 1u, xb);
        if (gm.x > 0.0 && gp.x > 0.0) {
            let span = gm.x + gp.x;
            var est = (gm.y * gp.x + gp.y * gm.x) / span;
            var grad = abs(gp.y - gm.y) / (0.5 * span);
            let cm = find_k3(x, y, width, height, -dx, -dy, ci, xb);
            let cp = find_k3(x, y, width, height, dx, dy, ci, xb);
            if (cm.x > 0.0 && cp.x > 0.0) {
                let cs = cm.x + cp.x;
                let c_lin = (cm.y * cp.x + cp.y * cm.x) / cs;
                let lap = c - c_lin;
                let scale = min(span / cs, 1.0) * 0.5;
                est = est + scale * lap;
                grad = grad + 0.5 * abs(lap) + 0.25 * abs(cp.y - cm.y);
            }
            gs[d] = clamp(est, 0.0, MAX_SAMPLE);
            es[d] = grad * (0.75 + 0.125 * span);
        } else if (gm.x > 0.0) {
            gs[d] = gm.y;
            es[d] = 10.0 * gm.x;
        } else if (gp.x > 0.0) {
            gs[d] = gp.y;
            es[d] = 10.0 * gp.x;
        }
    }
    if (want_energy) {
        return es;
    }
    return gs;
}

fn mk_vote(x: u32, y: u32, width: u32, height: u32, fallback: f32) -> f32 {
    let idx = y * width + x;
    let g = aux0[idx];
    let e0 = aux1[idx];
    var e_avg = vec4<f32>(-1.0, -1.0, -1.0, -1.0);
    var e_min = 1.0e30;
    var any_valid = false;
    for (var d = 0u; d < 4u; d = d + 1u) {
        let ec = e0[d];
        if (ec < 0.0 || !is_finite_f32(ec)) {
            continue;
        }
        var esum = 2.0 * ec;
        var ecnt = 2.0;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let ny = i32(y) + dy;
            if (ny < 0 || u32(ny) >= height) {
                continue;
            }
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                let nx = i32(x) + dx;
                if (nx < 0 || u32(nx) >= width) {
                    continue;
                }
                let en = aux1[u32(ny) * width + u32(nx)][d];
                if (en >= 0.0 && is_finite_f32(en)) {
                    esum = esum + en;
                    ecnt = ecnt + 1.0;
                }
            }
        }
        let ev = esum / ecnt;
        e_avg[d] = ev;
        e_min = min(e_min, ev);
        any_valid = true;
    }
    if (!any_valid) {
        return fallback;
    }
    var acc = 0.0;
    var wsum = 0.0;
    let use_scaled = e_min > 1.0e4;
    for (var d = 0u; d < 4u; d = d + 1u) {
        let ev = e_avg[d];
        if (ev < 0.0) {
            continue;
        }
        var wt = 0.0;
        if (use_scaled) {
            let r = min(ev / e_min, 1.0e8);
            let r2 = r * r;
            wt = 1.0 / (r2 * r2);
        } else if (ev <= 1.0e8) {
            let e2 = ev * ev;
            wt = 1.0 / (1.0e-8 + e2 * (e2 + 1.0e-4));
        }
        if (wt > 0.0 && is_finite_f32(wt)) {
            acc = acc + g[d] * wt;
            wsum = wsum + wt;
        }
    }
    if (wsum > 1.0e-30 && is_finite_f32(acc) && is_finite_f32(wsum)) {
        return sanitize_sample(acc / wsum);
    }
    return fallback;
}

fn mk_chroma(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    want_ch: u32,
    gc: f32,
    xb: vec4<u32>,
) -> f32 {
    var acc = 0.0;
    var wsum = 0.0;
    for (var dy = -3; dy <= 3; dy = dy + 1) {
        let ny = i32(y) + dy;
        if (ny < 0 || u32(ny) >= height) {
            continue;
        }
        for (var dx = -3; dx <= 3; dx = dx + 1) {
            let d2 = dx * dx + dy * dy;
            if (d2 == 0 || d2 > 10) {
                continue;
            }
            let nx = i32(x) + dx;
            if (nx < 0 || u32(nx) >= width) {
                continue;
            }
            let ux = u32(nx);
            let uy = u32(ny);
            if (xtrans_ch(ux, uy, xb) != want_ch) {
                continue;
            }
            let gn = aux0[uy * width + ux].y;
            let cn = load_wb(ux, uy, width, want_ch);
            let dg = abs(gc - gn);
            let wt = 1.0 / (f32(d2) * (1.0e-4 + dg * (dg + 0.02)));
            acc = acc + (gn - cn) * wt;
            wsum = wsum + wt;
        }
    }
    if (wsum > 1.0e-30 && is_finite_f32(acc) && is_finite_f32(wsum)) {
        return sanitize_sample(gc - acc / wsum);
    }
    return gc;
}

fn mk_perceptual(rgb: vec4<f32>) -> vec4<f32> {
    let r = max(rgb.x, 0.0);
    let g = max(rgb.y, 0.0);
    let b = max(rgb.z, 0.0);
    let sg = sqrt(g);
    let l = sqrt(0.2126 * r + 0.7152 * g + 0.0722 * b);
    return vec4<f32>(l, sg, sqrt(r) - sg, sqrt(b) - sg);
}

fn sort3(a: f32, b: f32, c: f32) -> vec3<f32> {
    let x0 = min(a, b);
    let y0 = max(a, b);
    let y1 = min(y0, c);
    let z1 = max(y0, c);
    return vec3<f32>(min(x0, y1), max(x0, y1), z1);
}

fn median3(a: f32, b: f32, c: f32) -> f32 {
    return max(min(max(a, b), c), min(a, b));
}

fn median9_cols(c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>) -> f32 {
    return median3(max(max(c0.x, c1.x), c2.x), median3(c0.y, c1.y, c2.y), min(min(c0.z, c1.z), c2.z));
}

fn median_small(buf_in: array<f32, 9>, n: u32) -> f32 {
    var buf = buf_in;
    for (var i = 1u; i < n; i = i + 1u) {
        let key = buf[i];
        var j = i;
        while (j > 0u && buf[j - 1u] > key) {
            buf[j] = buf[j - 1u];
            j = j - 1u;
        }
        buf[j] = key;
    }
    if ((n & 1u) == 1u) {
        return buf[n / 2u];
    }
    return 0.5 * (buf[n / 2u - 1u] + buf[n / 2u]);
}

@compute @workgroup_size(16, 16, 1)
fn xtrans_markesteijn(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.dims.x;
    let height = params.dims.y;
    let pass_id = params.dims.z;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= width || y >= height) {
        return;
    }
    let xb = params.xtrans_bits;
    let idx = y * width + x;
    let ci = xtrans_ch(x, y, xb);
    let c = load_wb(x, y, width, ci);

    if (pass_id == 0u || pass_id == 1u) {
        dst[idx] = mk_p1a(x, y, width, height, ci, c, xb, pass_id == 1u);
        return;
    }

    if (pass_id == 2u || pass_id == 6u) {
        if (ci == 1u) {
            dst[idx] = vec4<f32>(0.0, c, 0.0, 0.0);
            return;
        }
        let fb = select(c, sanitize_sample(dst[idx].y), pass_id == 6u);
        dst[idx] = vec4<f32>(0.0, mk_vote(x, y, width, height, fb), 0.0, 0.0);
        return;
    }

    if (pass_id == 3u || pass_id == 7u) {
        let gc = sanitize_sample(aux0[idx].y);
        var r = c;
        if (ci != 0u) {
            r = mk_chroma(x, y, width, height, 0u, gc, xb);
        }
        var b = c;
        if (ci != 2u) {
            b = mk_chroma(x, y, width, height, 2u, gc, xb);
        }
        dst[idx] = vec4<f32>(r, gc, b, 1.0);
        return;
    }

    if (pass_id == 4u) {
        let pg0 = aux0[idx].y;
        var gs = vec4<f32>(pg0, pg0, pg0, pg0);
        if (ci == 1u) {
            dst[idx] = vec4<f32>(c, c, c, c);
            return;
        }
        let dxs = array<i32, 4>(1, 0, 1, 1);
        let dys = array<i32, 4>(0, 1, 1, -1);
        for (var d = 0u; d < 4u; d = d + 1u) {
            let dx = dxs[d];
            let dy = dys[d];
            let nmx = i32(x) - dx;
            let nmy = i32(y) - dy;
            let npx = i32(x) + dx;
            let npy = i32(y) + dy;
            if (nmx < 0 || nmy < 0 || npx < 0 || npy < 0
                || u32(nmx) >= width || u32(nmy) >= height
                || u32(npx) >= width || u32(npy) >= height) {
                continue;
            }
            let pm = aux0[u32(nmy) * width + u32(nmx)];
            let pp = aux0[u32(npy) * width + u32(npx)];
            let gm = pm.y;
            let gp = pp.y;
            let cm = select(pm.z, pm.x, ci == 0u);
            let cp = select(pp.z, pp.x, ci == 0u);
            let dm = gm - cm;
            let dp = gp - cp;
            var gm_w = 1.0e-4 + abs(c - cm);
            let nm2x = i32(x) - 2 * dx;
            let nm2y = i32(y) - 2 * dy;
            if (nm2x >= 0 && nm2y >= 0 && u32(nm2x) < width && u32(nm2y) < height) {
                gm_w = gm_w + abs(gm - aux0[u32(nm2y) * width + u32(nm2x)].y);
            }
            var gp_w = 1.0e-4 + abs(c - cp);
            let np2x = i32(x) + 2 * dx;
            let np2y = i32(y) + 2 * dy;
            if (np2x >= 0 && np2y >= 0 && u32(np2x) < width && u32(np2y) < height) {
                gp_w = gp_w + abs(gp - aux0[u32(np2y) * width + u32(np2x)].y);
            }
            let t = safe_disc(gm_w, gp_w);
            gs[d] = clamp(c + dm + (dp - dm) * t, 0.0, MAX_SAMPLE);
        }
        dst[idx] = gs;
        return;
    }

    if (pass_id == 5u) {
        let dxs = array<i32, 4>(1, 0, 1, 1);
        let dys = array<i32, 4>(0, 1, 1, -1);
        var es = vec4<f32>(-1.0, -1.0, -1.0, -1.0);
        if (ci == 1u) {
            let p0 = mk_perceptual(aux0[idx]);
            for (var d = 0u; d < 4u; d = d + 1u) {
                let nmx = i32(x) - dxs[d];
                let nmy = i32(y) - dys[d];
                let npx = i32(x) + dxs[d];
                let npy = i32(y) + dys[d];
                if (nmx < 0 || nmy < 0 || npx < 0 || npy < 0
                    || u32(nmx) >= width || u32(nmy) >= height
                    || u32(npx) >= width || u32(npy) >= height) {
                    continue;
                }
                let pm = mk_perceptual(aux0[u32(nmy) * width + u32(nmx)]);
                let pp = mk_perceptual(aux0[u32(npy) * width + u32(npx)]);
                let dl = abs(p0.x - pm.x) + abs(p0.x - pp.x);
                let dc = abs(p0.z - pm.z) + abs(p0.z - pp.z) + abs(p0.w - pm.w) + abs(p0.w - pp.w);
                es[d] = dl + 1.5 * dc;
            }
            dst[idx] = es;
            return;
        }
        let sc_val = sqrt(c);
        let gs = aux1[idx];
        for (var d = 0u; d < 4u; d = d + 1u) {
            let nmx = i32(x) - dxs[d];
            let nmy = i32(y) - dys[d];
            let npx = i32(x) + dxs[d];
            let npy = i32(y) + dys[d];
            if (nmx < 0 || nmy < 0 || npx < 0 || npy < 0
                || u32(nmx) >= width || u32(nmy) >= height
                || u32(npx) >= width || u32(npy) >= height) {
                continue;
            }
            let rm = aux0[u32(nmy) * width + u32(nmx)];
            let rp = aux0[u32(npy) * width + u32(npx)];
            let sgm = sqrt(max(rm.y, 0.0));
            let sgp = sqrt(max(rp.y, 0.0));
            let acm = sqrt(max(select(rm.z, rm.x, ci == 0u), 0.0)) - sgm;
            let acp = sqrt(max(select(rp.z, rp.x, ci == 0u), 0.0)) - sgp;
            let sg = sqrt(max(gs[d], 0.0));
            let cc = sc_val - sg;
            let dl = abs(sg - sgm) + abs(sg - sgp);
            let dc = abs(cc - acm) + abs(cc - acp);
            es[d] = dl + 2.0 * dc;
        }
        dst[idx] = es;
        return;
    }

    if (pass_id == 8u) {
        let rgb = aux0[idx];
        var g_new = rgb.y;
        if (ci != 1u) {
            let g0 = rgb.y;
            let c0 = select(rgb.z, rgb.x, ci == 0u);
            var acc = 0.0;
            var wsum = 0.0;
            for (var dy = -1; dy <= 1; dy = dy + 1) {
                let ny = i32(y) + dy;
                if (ny < 0 || u32(ny) >= height) {
                    continue;
                }
                for (var dx = -1; dx <= 1; dx = dx + 1) {
                    if (dx == 0 && dy == 0) {
                        continue;
                    }
                    let nx = i32(x) + dx;
                    if (nx < 0 || u32(nx) >= width) {
                        continue;
                    }
                    let ux = u32(nx);
                    let uy = u32(ny);
                    if (xtrans_ch(ux, uy, xb) != 1u) {
                        continue;
                    }
                    let rn = aux0[uy * width + ux];
                    let gn = rn.y;
                    let cn = select(rn.z, rn.x, ci == 0u);
                    let dg = g0 - gn;
                    let dc = c0 - cn;
                    let wt = 1.0 / (1.0e-4 + dg * dg + dc * dc);
                    acc = acc + (gn - cn) * wt;
                    wsum = wsum + wt;
                }
            }
            if (wsum > 1.0e-30 && is_finite_f32(acc) && is_finite_f32(wsum)) {
                let g_ref = clamp(c + acc / wsum, 0.0, MAX_SAMPLE);
                g_new = 0.5 * (g0 + g_ref);
            }
        }
        dst[idx] = vec4<f32>(rgb.x - g_new, rgb.z - g_new, g_new, 0.0);
        return;
    }

    // Pass 9 (3b): 3x3 median false-color suppression preserving native CFA sample.
    var mr = 0.0;
    var mb = 0.0;
    if (x > 0u && y > 0u && x + 1u < width && y + 1u < height) {
        let u = idx - width;
        let dn = idx + width;
        let rc0 = sort3(aux0[u - 1u].x, aux0[idx - 1u].x, aux0[dn - 1u].x);
        let rc1 = sort3(aux0[u].x, aux0[idx].x, aux0[dn].x);
        let rc2 = sort3(aux0[u + 1u].x, aux0[idx + 1u].x, aux0[dn + 1u].x);
        let bc0 = sort3(aux0[u - 1u].y, aux0[idx - 1u].y, aux0[dn - 1u].y);
        let bc1 = sort3(aux0[u].y, aux0[idx].y, aux0[dn].y);
        let bc2 = sort3(aux0[u + 1u].y, aux0[idx + 1u].y, aux0[dn + 1u].y);
        mr = median9_cols(rc0, rc1, rc2);
        mb = median9_cols(bc0, bc1, bc2);
    } else {
        var rbuf: array<f32, 9>;
        var bbuf: array<f32, 9>;
        var n = 0u;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let ny = i32(y) + dy;
            if (ny < 0 || u32(ny) >= height) {
                continue;
            }
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let nx = i32(x) + dx;
                if (nx < 0 || u32(nx) >= width) {
                    continue;
                }
                let dv = aux0[u32(ny) * width + u32(nx)];
                rbuf[n] = dv.x;
                bbuf[n] = dv.y;
                n = n + 1u;
            }
        }
        mr = median_small(rbuf, n);
        mb = median_small(bbuf, n);
    }
    let g0 = aux0[idx].z;
    let rgb0 = aux1[idx];
    if (ci == 0u) {
        let g_m = clamp(rgb0.x - mr, 0.0, MAX_SAMPLE);
        let g_out = 0.5 * (g0 + g_m);
        let b_out = clamp(g_out + mb, 0.0, MAX_SAMPLE);
        dst[idx] = vec4<f32>(c, g_out, b_out, 1.0);
    } else if (ci == 2u) {
        let g_m = clamp(rgb0.z - mb, 0.0, MAX_SAMPLE);
        let g_out = 0.5 * (g0 + g_m);
        let r_out = clamp(g_out + mr, 0.0, MAX_SAMPLE);
        dst[idx] = vec4<f32>(r_out, g_out, c, 1.0);
    } else {
        dst[idx] = vec4<f32>(
            clamp(c + mr, 0.0, MAX_SAMPLE),
            c,
            clamp(c + mb, 0.0, MAX_SAMPLE),
            1.0,
        );
    }
}
"#;

/// Pointwise resolved Adobe DNG Camera Profile (`DCP`) color transform
/// (`RgbaF32 -> RgbaF32`), matching `libimg_raw::ResolvedDcpTransform::apply_pixel`.
///
/// Supports dual-illuminant resolved matrices (`ColorMatrix1/2`,
/// `CameraCalibration1/2`, `ForwardMatrix1/2`), `HueSatMap1/2` (2.5D/3D,
/// `Linear` or `Srgb` value encoding), `BaselineExposure`, `LookTable`, and
/// hue-preserving min/mid/max `ProfileToneCurve` 1D LUT in linear ProPhoto RGB.
pub const DCP_TRANSFORM_WGSL: &str = r#"
struct DcpParams {
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    scalars: vec4<f32>,
    m_in_0: vec4<f32>,
    m_in_1: vec4<f32>,
    m_in_2: vec4<f32>,
    m_out_0: vec4<f32>,
    m_out_1: vec4<f32>,
    m_out_2: vec4<f32>,
    hsm1: vec4<u32>,
    hsm2: vec4<u32>,
    look: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: DcpParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> lut_data: array<f32>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_f32(x: f32) -> f32 {
    return select(0.0, x, is_finite_f32(x));
}

fn sanitize_nonneg(x: f32) -> f32 {
    if (!is_finite_f32(x)) {
        return 0.0;
    }
    return max(x, 0.0);
}

fn clamp01_nan_zero(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return 0.0;
    }
    if (b == 0x7f800000u) {
        return 1.0;
    }
    if (b == 0xff800000u) {
        return 0.0;
    }
    return clamp(x, 0.0, 1.0);
}

fn rem_euclid_f32(x: f32, m: f32) -> f32 {
    if (!is_finite_f32(x)) {
        return 0.0;
    }
    let r = x - floor(x / m) * m;
    if (!is_finite_f32(r) || r < 0.0 || r >= m) {
        return 0.0;
    }
    return r;
}

fn linear_to_srgb_ch(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    let t = sqrt(sqrt(min(x, 1.0)));
    var acc = -7.621052e-2;
    acc = acc * t + 3.9471424e-1;
    acc = acc * t + -8.984146e-1;
    acc = acc * t + 1.2091517;
    acc = acc * t + -1.1558964;
    acc = acc * t + 1.4615259;
    acc = acc * t + 1.2357587e-1;
    acc = acc * t + -5.844659e-2;
    return min(acc, 1.0);
}

fn srgb_to_linear_ch(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    if (x <= 0.04045) {
        return x * (1.0 / 12.92);
    }
    let u = min(x, 1.0) + 0.055;
    let t = sqrt(u);
    var acc = 1.0417077e-1;
    acc = acc * t + -5.691079e-1;
    acc = acc * t + 1.3536645;
    acc = acc * t + -1.8528073;
    acc = acc * t + 1.6457111;
    acc = acc * t + -1.0777982;
    acc = acc * t + 1.2503568;
    acc = acc * t + 2.5225453e-2;
    return min(u * u * acc, 1.0);
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> vec3<f32> {
    let max_c = max(max(r, g), b);
    let min_c = min(min(r, g), b);
    let d = max_c - min_c;
    if (max_c <= 0.0 || d <= 0.0) {
        return vec3<f32>(0.0, 0.0, max_c);
    }
    let s = d / max_c;
    var h_seg = 0.0;
    if (max_c == r) {
        h_seg = rem_euclid_f32((g - b) / d, 6.0);
    } else if (max_c == g) {
        h_seg = (b - r) / d + 2.0;
    } else {
        h_seg = (r - g) / d + 4.0;
    }
    return vec3<f32>(h_seg * 60.0, s, max_c);
}

fn hsv_to_rgb(h_deg: f32, s: f32, v: f32) -> vec3<f32> {
    if (s <= 0.0) {
        return vec3<f32>(v, v, v);
    }
    let h = rem_euclid_f32(h_deg, 360.0) / 60.0;
    let hf = floor(h);
    let sector = u32(hf) % 6u;
    let f = h - hf;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    if (sector == 0u) { return vec3<f32>(v, t, p); }
    if (sector == 1u) { return vec3<f32>(q, v, p); }
    if (sector == 2u) { return vec3<f32>(p, v, t); }
    if (sector == 3u) { return vec3<f32>(p, q, v); }
    if (sector == 4u) { return vec3<f32>(t, p, v); }
    return vec3<f32>(v, p, q);
}

fn load_lut3(base_off: u32, entry: u32) -> vec3<f32> {
    let o = base_off + entry * 3u;
    return vec3<f32>(lut_data[o], lut_data[o + 1u], lut_data[o + 2u]);
}

fn sample_hsv_slice(
    desc: vec4<u32>,
    vi: u32,
    h0: u32,
    h1: u32,
    s0: u32,
    s1: u32,
    th: f32,
    ts: f32,
) -> vec3<f32> {
    let hd = desc.x;
    let sd = desc.y;
    let off = desc.w;
    let vb = vi * hd * sd;
    let e00 = load_lut3(off, vb + h0 * sd + s0);
    let e01 = load_lut3(off, vb + h0 * sd + s1);
    let e10 = load_lut3(off, vb + h1 * sd + s0);
    let e11 = load_lut3(off, vb + h1 * sd + s1);
    let a = e00 + (e01 - e00) * ts;
    let b = e10 + (e11 - e10) * ts;
    return a + (b - a) * th;
}

fn sample_hsv_lut(desc: vec4<u32>, h_deg: f32, s: f32, v_enc: f32) -> vec3<f32> {
    let hd = desc.x;
    let sd = desc.y;
    let vd = desc.z;
    if (hd == 0u || sd < 2u || vd == 0u) {
        return vec3<f32>(0.0, 1.0, 1.0);
    }
    let hf = (rem_euclid_f32(h_deg, 360.0) / 360.0) * f32(hd);
    let hfl = floor(hf);
    let h0 = u32(hfl) % hd;
    let h1 = (h0 + 1u) % hd;
    let th = hf - hfl;

    let sf = clamp(s, 0.0, 1.0) * f32(sd - 1u);
    let s0 = min(u32(floor(sf)), sd - 1u);
    let s1 = min(s0 + 1u, sd - 1u);
    let ts = sf - f32(s0);

    if (vd == 1u) {
        return sample_hsv_slice(desc, 0u, h0, h1, s0, s1, th, ts);
    }
    let vf = clamp(v_enc, 0.0, 1.0) * f32(vd - 1u);
    let v0 = min(u32(floor(vf)), vd - 1u);
    let v1 = min(v0 + 1u, vd - 1u);
    let tv = vf - f32(v0);
    let a = sample_hsv_slice(desc, v0, h0, h1, s0, s1, th, ts);
    let b = sample_hsv_slice(desc, v1, h0, h1, s0, s1, th, ts);
    return a + (b - a) * tv;
}

fn finish_hsv(hsv: vec3<f32>, v_enc: f32, delta: vec3<f32>, is_srgb: bool) -> vec3<f32> {
    let h_out = rem_euclid_f32(hsv.x + delta.x, 360.0);
    let s_out = clamp(hsv.y * delta.y, 0.0, 1.0);
    var v_out = 0.0;
    if (is_srgb) {
        let scaled = srgb_to_linear_ch(clamp01_nan_zero(v_enc * delta.z));
        v_out = select(hsv.z * scaled, scaled, hsv.z <= 1.0);
    } else {
        v_out = max(hsv.z * delta.z, 0.0);
    }
    return hsv_to_rgb(h_out, s_out, sanitize_nonneg(v_out));
}

fn apply_hsv_single(rgb: vec3<f32>, desc: vec4<u32>, is_srgb: bool) -> vec3<f32> {
    let hsv = rgb_to_hsv(sanitize_nonneg(rgb.x), sanitize_nonneg(rgb.y), sanitize_nonneg(rgb.z));
    if (hsv.z <= 0.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let v_enc = select(hsv.z, linear_to_srgb_ch(clamp(hsv.z, 0.0, 1.0)), is_srgb);
    let delta = sample_hsv_lut(desc, hsv.x, hsv.y, v_enc);
    return finish_hsv(hsv, v_enc, delta, is_srgb);
}

fn sample_tc(off: u32, len: u32, x: f32) -> f32 {
    let steps = len - 1u;
    let pos = clamp01_nan_zero(x) * f32(steps);
    let idx = min(u32(pos), steps - 1u);
    let frac = pos - f32(idx);
    let a = lut_data[off + idx];
    let b = lut_data[off + idx + 1u];
    return a + frac * (b - a);
}

fn apply_tc_rgb(rgb: vec3<f32>, off: u32, len: u32) -> vec3<f32> {
    let c = array<f32, 3>(
        clamp01_nan_zero(rgb.x),
        clamp01_nan_zero(rgb.y),
        clamp01_nan_zero(rgb.z),
    );
    var i0 = 0u;
    var i1 = 1u;
    var i2 = 2u;
    if (c[i0] > c[i1]) { let t = i0; i0 = i1; i1 = t; }
    if (c[i1] > c[i2]) { let t = i1; i1 = i2; i2 = t; }
    if (c[i0] > c[i1]) { let t = i0; i0 = i1; i1 = t; }
    let lo = c[i0];
    let mid = c[i1];
    let hi = c[i2];
    let lo_out = sample_tc(off, len, lo);
    if (hi <= lo) {
        return vec3<f32>(lo_out, lo_out, lo_out);
    }
    let hi_out = sample_tc(off, len, hi);
    let mid_out = lo_out + (hi_out - lo_out) * ((mid - lo) / (hi - lo));
    var out_c = array<f32, 3>(0.0, 0.0, 0.0);
    out_c[i0] = lo_out;
    out_c[i1] = mid_out;
    out_c[i2] = hi_out;
    return vec3<f32>(out_c[0], out_c[1], out_c[2]);
}

@compute @workgroup_size(16, 16, 1)
fn dcp_transform(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.dims.x;
    let height = params.dims.y;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= width || y >= height) {
        return;
    }
    let idx = y * width + x;
    let flags = params.dims.z;
    let has_luts = (flags & 1u) != 0u;
    let do_clamp = (flags & 2u) != 0u;
    let hsm1_srgb = (flags & 4u) != 0u;
    let hsm2_srgb = (flags & 8u) != 0u;
    let look_srgb = (flags & 16u) != 0u;
    let exp_gain = params.scalars.x;
    let w2 = params.scalars.y;

    let raw = src_rgba[idx];
    let cam = vec3<f32>(sanitize_f32(raw.x), sanitize_f32(raw.y), sanitize_f32(raw.z));
    var pp = vec3<f32>(
        dot(params.m_in_0.xyz, cam),
        dot(params.m_in_1.xyz, cam),
        dot(params.m_in_2.xyz, cam),
    );

    var srgb = pp;
    if (!has_luts) {
        srgb = pp * exp_gain;
    } else {
        let has1 = params.hsm1.x > 0u;
        let has2 = params.hsm2.x > 0u;
        if (has1 && has2 && w2 > 0.0 && w2 < 1.0) {
            let hsv = rgb_to_hsv(sanitize_nonneg(pp.x), sanitize_nonneg(pp.y), sanitize_nonneg(pp.z));
            if (hsv.z <= 0.0) {
                pp = vec3<f32>(0.0, 0.0, 0.0);
            } else {
                let v_enc = select(hsv.z, linear_to_srgb_ch(clamp(hsv.z, 0.0, 1.0)), hsm1_srgb);
                let d1 = sample_hsv_lut(params.hsm1, hsv.x, hsv.y, v_enc);
                let d2 = sample_hsv_lut(params.hsm2, hsv.x, hsv.y, v_enc);
                pp = finish_hsv(hsv, v_enc, d1 + (d2 - d1) * w2, hsm1_srgb);
            }
        } else if (has1 && has2) {
            if (w2 <= 0.0) {
                pp = apply_hsv_single(pp, params.hsm1, hsm1_srgb);
            } else {
                pp = apply_hsv_single(pp, params.hsm2, hsm2_srgb);
            }
        } else if (has1) {
            pp = apply_hsv_single(pp, params.hsm1, hsm1_srgb);
        } else if (has2) {
            pp = apply_hsv_single(pp, params.hsm2, hsm2_srgb);
        }

        pp = pp * exp_gain;
        if (params.look.x > 0u) {
            pp = apply_hsv_single(pp, params.look, look_srgb);
        }
        let tc_len = params.dims.w;
        if (tc_len >= 2u) {
            pp = apply_tc_rgb(pp, params.wg_offset.z, tc_len);
        }
        srgb = vec3<f32>(
            dot(params.m_out_0.xyz, pp),
            dot(params.m_out_1.xyz, pp),
            dot(params.m_out_2.xyz, pp),
        );
    }

    var out_rgb = vec3<f32>(sanitize_f32(srgb.x), sanitize_f32(srgb.y), sanitize_f32(srgb.z));
    if (do_clamp) {
        out_rgb = clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    dst_rgba[idx] = vec4<f32>(out_rgb, 1.0);
}
"#;

/// Deterministic fixed-point GPU candidate scorer for integer and quarter-pixel
/// sub-pixel Burst HDR CFA alignment (2×2 Bayer and 6×6 X-Trans), supporting
/// single-tile and 2D-tiled global reductions.
pub const BURST_ALIGN_WGSL: &str = r#"
struct BurstAlignParams {
    full_dims: vec4<u32>,
    ref_rect: vec4<u32>,
    alt_rect: vec4<u32>,
    grid_a: vec4<u32>,
    grid_b: vec4<u32>,
    ref_meta: vec4<f32>,
    alt_meta: vec4<f32>,
    xtrans_bits: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: BurstAlignParams;
@group(0) @binding(1) var<storage, read> ref_buf: array<f32>;
@group(0) @binding(2) var<storage, read> alt_buf: array<f32>;
@group(0) @binding(3) var<storage, read> cands: array<vec2<i32>>;
@group(0) @binding(4) var<storage, read_write> scores: array<vec2<u32>>;

const MAX_SAMPLE: f32 = 1.0e12;
const ALIGN_L1_CAP: f32 = 0.15;
const ALIGN_SCORE_SCALE: f32 = 1000000.0;

var<workgroup> wg_sum: array<u32, 256>; // 1,024 B
var<workgroup> wg_cnt: array<u32, 256>; // 1,024 B (total 2,048 B)

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn mul_cap(a: f32, b: f32) -> f32 {
    let p = a * b;
    if (!is_finite_f32(p)) {
        return select(0.0, MAX_SAMPLE, a > 0.0 && b > 0.0);
    }
    return clamp(p, 0.0, MAX_SAMPLE);
}

fn rem_euclid_i32(a: i32, m: i32) -> i32 {
    let r = a % m;
    return select(r, r + m, r < 0);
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

// Returns vec3(y_norm, e_scene, valid_flag).
fn decode_sample(raw: f32, clip_level: f32, inv_clip: f32, inv_gain: f32) -> vec3<f32> {
    let b = bitcast<u32>(raw);
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    var lin = 0.0;
    if (b == 0x7f800000u) {
        lin = clip_level;
    } else if (b != 0xff800000u && raw > 0.0) {
        lin = min(raw, MAX_SAMPLE);
    }
    return vec3<f32>(mul_cap(lin, inv_clip), mul_cap(lin, inv_gain), 1.0);
}

fn read_alt(gx: i32, gy: i32) -> vec3<f32> {
    let fw = params.full_dims.x;
    let fh = params.full_dims.y;
    if (gx < 0 || gy < 0 || u32(gx) >= fw || u32(gy) >= fh) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let ux = u32(gx);
    let uy = u32(gy);
    let ar = params.alt_rect;
    if (ux < ar.x || uy < ar.y || ux >= ar.x + ar.z || uy >= ar.y + ar.w) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let raw = alt_buf[(uy - ar.y) * ar.z + (ux - ar.x)];
    return decode_sample(raw, params.alt_meta.x, params.alt_meta.y, params.alt_meta.z);
}

fn read_alt_q(gx: u32, gy: u32, qx: i32, qy: i32) -> vec3<f32> {
    if (params.full_dims.z == 0u) {
        let rx = rem_euclid_i32(qx, 8);
        let ry = rem_euclid_i32(qy, 8);
        let x0 = i32(gx) + (qx - rx) / 4;
        let y0 = i32(gy) + (qy - ry) / 4;
        let s00 = read_alt(x0, y0);
        if (s00.z == 0.0) { return vec3<f32>(0.0); }
        if (rx == 0 && ry == 0) { return s00; }
        let fx = f32(rx) * 0.125;
        let fy = f32(ry) * 0.125;
        if (ry == 0) {
            let s10 = read_alt(x0 + 2, y0);
            if (s10.z == 0.0) { return vec3<f32>(0.0); }
            return vec3<f32>(max(s00.x, s10.x), clamp(s00.y + (s10.y - s00.y) * fx, 0.0, MAX_SAMPLE), 1.0);
        }
        if (rx == 0) {
            let s01 = read_alt(x0, y0 + 2);
            if (s01.z == 0.0) { return vec3<f32>(0.0); }
            return vec3<f32>(max(s00.x, s01.x), clamp(s00.y + (s01.y - s00.y) * fy, 0.0, MAX_SAMPLE), 1.0);
        }
        let s10 = read_alt(x0 + 2, y0);
        let s01 = read_alt(x0, y0 + 2);
        let s11 = read_alt(x0 + 2, y0 + 2);
        if (s10.z == 0.0 || s01.z == 0.0 || s11.z == 0.0) { return vec3<f32>(0.0); }
        let top = s00.y + (s10.y - s00.y) * fx;
        let bot = s01.y + (s11.y - s01.y) * fx;
        let ym = max(max(s00.x, s10.x), max(s01.x, s11.x));
        return vec3<f32>(ym, clamp(top + (bot - top) * fy, 0.0, MAX_SAMPLE), 1.0);
    }

    if (rem_euclid_i32(qx, 24) == 0 && rem_euclid_i32(qy, 24) == 0) {
        return read_alt(i32(gx) + qx / 4, i32(gy) + qy / 4);
    }
    let rx = rem_euclid_i32(qx, 4);
    let ry = rem_euclid_i32(qy, 4);
    let bx = i32(gx) + (qx - rx) / 4;
    let by = i32(gy) + (qy - ry) / 4;
    let wi = i32(params.full_dims.x);
    let hi = i32(params.full_dims.y);
    if (bx < 0 || by < 0 || bx + select(0, 1, rx != 0) >= wi || by + select(0, 1, ry != 0) >= hi) {
        return vec3<f32>(0.0);
    }
    let xb = params.xtrans_bits;
    let target_ch = xtrans_ch(gx, gy, xb);
    if (rx == 0 && ry == 0 && xtrans_ch(u32(bx), u32(by), xb) == target_ch) {
        return read_alt(bx, by);
    }
    let fx = f32(rx) * 0.25;
    let fy = f32(ry) * 0.25;
    var s0 = 0.0; var sx = 0.0; var sy = 0.0;
    var sxx = 0.0; var sxy = 0.0; var syy = 0.0;
    var se = 0.0; var sxe = 0.0; var sye = 0.0;
    var e_base = 0.0; var e_min = 0.0; var e_max = 0.0; var y_max = 0.0;
    var cnt = 0u;
    for (var oy = -2; oy <= 3; oy = oy + 1) {
        let ny = by + oy;
        if (ny < 0 || ny >= hi) { continue; }
        let uy = f32(oy) - fy;
        for (var ox = -2; ox <= 3; ox = ox + 1) {
            let ux = f32(ox) - fx;
            let d2 = ux * ux + uy * uy;
            if (d2 > 6.25) { continue; }
            let nx = bx + ox;
            if (nx < 0 || nx >= wi) { continue; }
            if (xtrans_ch(u32(nx), u32(ny), xb) != target_ch) { continue; }
            let s = read_alt(nx, ny);
            if (s.z == 0.0) { continue; }
            if (cnt == 0u) {
                e_base = s.y; e_min = s.y; e_max = s.y; y_max = s.x;
            } else {
                e_min = min(e_min, s.y);
                e_max = max(e_max, s.y);
                y_max = max(y_max, s.x);
            }
            let wt = 1.0 / (0.25 + d2 * d2);
            let de = s.y - e_base;
            s0 = s0 + wt;
            sx = sx + wt * ux;
            sy = sy + wt * uy;
            sxx = sxx + wt * ux * ux;
            sxy = sxy + wt * ux * uy;
            syy = syy + wt * uy * uy;
            se = se + wt * de;
            sxe = sxe + wt * ux * de;
            sye = sye + wt * uy * de;
            cnt = cnt + 1u;
        }
    }
    if (cnt == 0u || s0 <= 0.0) { return vec3<f32>(0.0); }
    let c00 = sxx * syy - sxy * sxy;
    let c01 = sy * sxy - sx * syy;
    let c02 = sx * sxy - sy * sxx;
    let det = s0 * c00 + sx * c01 + sy * c02;
    let tr = sxx + syy;
    var delta = se / s0;
    if (cnt >= 3u && det > 1.0e-4 * s0 * tr * tr) {
        delta = (c00 * se + c01 * sxe + c02 * sye) / det;
    }
    let est = select(e_base, clamp(e_base + delta, e_min, e_max), is_finite_f32(delta));
    return vec3<f32>(y_max, clamp(est, 0.0, MAX_SAMPLE), 1.0);
}

@compute @workgroup_size(256, 1, 1)
fn burst_align(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let cand_idx = wg_id.x;
    let n_cands = params.full_dims.w;
    var lsum = 0u;
    var lcnt = 0u;
    if (cand_idx < n_cands) {
        let q = cands[cand_idx];
        let nx = params.grid_b.x;
        let ny = params.grid_b.y;
        let total = nx * ny;
        let rr = params.ref_rect;
        let ref_clip = params.ref_meta.x;
        let inv_ref_clip = params.ref_meta.y;
        let t_hi = params.ref_meta.z;
        var k = lid;
        while (k < total) {
            let kx = k % nx;
            let ky = k / nx;
            let gx = params.grid_a.x + kx * params.grid_a.z;
            let gy = params.grid_a.y + ky * params.grid_a.w;
            let rraw = ref_buf[(gy - rr.y) * rr.z + (gx - rr.x)];
            let rs = decode_sample(rraw, ref_clip, inv_ref_clip, 1.0);
            if (rs.z > 0.0 && rs.x < t_hi) {
                let als = read_alt_q(gx, gy, q.x, q.y);
                if (als.z > 0.0 && als.x < t_hi) {
                    let d = min(mul_cap(abs(als.y - rs.y), inv_ref_clip), ALIGN_L1_CAP);
                    lsum = lsum + u32(floor(d * ALIGN_SCORE_SCALE + 0.5));
                    lcnt = lcnt + 1u;
                }
            }
            k = k + 256u;
        }
    }
    wg_sum[lid] = lsum;
    wg_cnt[lid] = lcnt;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (lid < stride) {
            wg_sum[lid] = wg_sum[lid] + wg_sum[lid + stride];
            wg_cnt[lid] = wg_cnt[lid] + wg_cnt[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid == 0u && cand_idx < n_cands) {
        scores[cand_idx] = vec2<u32>(wg_sum[0], wg_cnt[0]);
    }
}
"#;

/// Streaming, 2D-tileable GPU Burst HDR & denoise RAW mosaic merge shader
/// matching `libimg_raw::merge_raw_burst_f32` (with optional quarter-pixel
/// sub-pixel CFA resampling and `O(tile_px)` VRAM independent of frame count).
///
/// Modes (`params.full_dims.z`):
/// - `0`: initialize per-pixel `(mean_e, wsum, hl_conf, max_clip_e)` from reference.
/// - `1`: compute per-block `[r_blk, r_blk_hl]` ghost-consistency scores for one alt frame.
/// - `2`: accumulate one shifted alternate frame into `acc_buf`.
/// - `3`: finalize merged linear `f32` CFA tile into `out_buf` and update `stats`.
pub const BURST_MERGE_WGSL: &str = r#"
struct BurstMergeParams {
    full_dims: vec4<u32>,
    inner_rect: vec4<u32>,
    ref_rect: vec4<u32>,
    alt_rect: vec4<u32>,
    blk_grid: vec4<u32>,
    blk_tile: vec4<u32>,
    wg_offset: vec4<u32>,
    shift_q: vec4<i32>,
    ref_meta: vec4<f32>,
    alt_meta: vec4<f32>,
    alt_meta2: vec4<f32>,
    thresh: vec4<f32>,
    edges_a: vec4<f32>,
    edges_b: vec4<f32>,
    xtrans_bits: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: BurstMergeParams;
@group(0) @binding(1) var<storage, read> ref_buf: array<f32>;
@group(0) @binding(2) var<storage, read> alt_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> blk_buf: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> acc_buf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>>;

const MAX_SAMPLE: f32 = 1.0e12;
const GHOST_THRESH: f32 = 0.1;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn mul_cap(a: f32, b: f32) -> f32 {
    let p = a * b;
    if (!is_finite_f32(p)) {
        return select(0.0, MAX_SAMPLE, a > 0.0 && b > 0.0);
    }
    return clamp(p, 0.0, MAX_SAMPLE);
}

fn rem_euclid_i32(a: i32, m: i32) -> i32 {
    let r = a % m;
    return select(r, r + m, r < 0);
}

fn smoothstep_safe(e0: f32, e1: f32, x: f32) -> f32 {
    if (e1 <= e0) {
        return select(0.0, 1.0, x >= e1);
    }
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn sat_weight(y_norm: f32) -> f32 {
    let t_lo = params.thresh.x;
    let t_hi = params.thresh.y;
    if (y_norm <= t_lo) { return 1.0; }
    if (y_norm >= t_hi) { return 0.0; }
    return 1.0 - smoothstep_safe(t_lo, t_hi, y_norm);
}

fn scene_var(y_norm_est: f32, quant_var: f32, sigma_scale: f32) -> f32 {
    let y = clamp(y_norm_est, 0.0, 1.0);
    let var_norm = max(params.thresh.w + params.edges_a.x * y + quant_var, 1.0e-10);
    let sc = clamp(sqrt(var_norm) * sigma_scale, 1.0e-12, 1.0e15);
    return sc * sc;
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

fn decode_sample(raw: f32, clip_level: f32, inv_clip: f32, inv_gain: f32) -> vec3<f32> {
    let b = bitcast<u32>(raw);
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    var lin = 0.0;
    if (b == 0x7f800000u) {
        lin = clip_level;
    } else if (b != 0xff800000u && raw > 0.0) {
        lin = min(raw, MAX_SAMPLE);
    }
    return vec3<f32>(mul_cap(lin, inv_clip), mul_cap(lin, inv_gain), 1.0);
}

fn read_ref(gx: u32, gy: u32) -> vec3<f32> {
    let rr = params.ref_rect;
    let raw = ref_buf[(gy - rr.y) * rr.z + (gx - rr.x)];
    return decode_sample(raw, params.ref_meta.x, params.ref_meta.y, 1.0);
}

fn read_alt(gx: i32, gy: i32) -> vec3<f32> {
    let fw = params.full_dims.x;
    let fh = params.full_dims.y;
    if (gx < 0 || gy < 0 || u32(gx) >= fw || u32(gy) >= fh) {
        return vec3<f32>(0.0);
    }
    let ux = u32(gx);
    let uy = u32(gy);
    let ar = params.alt_rect;
    if (ux < ar.x || uy < ar.y || ux >= ar.x + ar.z || uy >= ar.y + ar.w) {
        return vec3<f32>(0.0);
    }
    let raw = alt_buf[(uy - ar.y) * ar.z + (ux - ar.x)];
    return decode_sample(raw, params.alt_meta.x, params.alt_meta.y, params.alt_meta.w);
}

fn read_alt_shifted(gx: u32, gy: u32) -> vec3<f32> {
    let flags = params.full_dims.w;
    if ((flags & 4u) == 0u) {
        return read_alt(i32(gx) + params.shift_q.z, i32(gy) + params.shift_q.w);
    }
    let qx = params.shift_q.x;
    let qy = params.shift_q.y;
    if ((flags & 1u) == 0u) {
        let rx = rem_euclid_i32(qx, 8);
        let ry = rem_euclid_i32(qy, 8);
        let x0 = i32(gx) + (qx - rx) / 4;
        let y0 = i32(gy) + (qy - ry) / 4;
        let s00 = read_alt(x0, y0);
        if (s00.z == 0.0) { return vec3<f32>(0.0); }
        if (rx == 0 && ry == 0) { return s00; }
        let fx = f32(rx) * 0.125;
        let fy = f32(ry) * 0.125;
        if (ry == 0) {
            let s10 = read_alt(x0 + 2, y0);
            if (s10.z == 0.0) { return vec3<f32>(0.0); }
            return vec3<f32>(max(s00.x, s10.x), clamp(s00.y + (s10.y - s00.y) * fx, 0.0, MAX_SAMPLE), 1.0);
        }
        if (rx == 0) {
            let s01 = read_alt(x0, y0 + 2);
            if (s01.z == 0.0) { return vec3<f32>(0.0); }
            return vec3<f32>(max(s00.x, s01.x), clamp(s00.y + (s01.y - s00.y) * fy, 0.0, MAX_SAMPLE), 1.0);
        }
        let s10 = read_alt(x0 + 2, y0);
        let s01 = read_alt(x0, y0 + 2);
        let s11 = read_alt(x0 + 2, y0 + 2);
        if (s10.z == 0.0 || s01.z == 0.0 || s11.z == 0.0) { return vec3<f32>(0.0); }
        let top = s00.y + (s10.y - s00.y) * fx;
        let bot = s01.y + (s11.y - s01.y) * fx;
        let ym = max(max(s00.x, s10.x), max(s01.x, s11.x));
        return vec3<f32>(ym, clamp(top + (bot - top) * fy, 0.0, MAX_SAMPLE), 1.0);
    }

    if (rem_euclid_i32(qx, 24) == 0 && rem_euclid_i32(qy, 24) == 0) {
        return read_alt(i32(gx) + qx / 4, i32(gy) + qy / 4);
    }
    let rx = rem_euclid_i32(qx, 4);
    let ry = rem_euclid_i32(qy, 4);
    let bx = i32(gx) + (qx - rx) / 4;
    let by = i32(gy) + (qy - ry) / 4;
    let wi = i32(params.full_dims.x);
    let hi = i32(params.full_dims.y);
    if (bx < 0 || by < 0 || bx + select(0, 1, rx != 0) >= wi || by + select(0, 1, ry != 0) >= hi) {
        return vec3<f32>(0.0);
    }
    let xb = params.xtrans_bits;
    let target_ch = xtrans_ch(gx, gy, xb);
    if (rx == 0 && ry == 0 && xtrans_ch(u32(bx), u32(by), xb) == target_ch) {
        return read_alt(bx, by);
    }
    let fx = f32(rx) * 0.25;
    let fy = f32(ry) * 0.25;
    var s0 = 0.0; var sx = 0.0; var sy = 0.0;
    var sxx = 0.0; var sxy = 0.0; var syy = 0.0;
    var se = 0.0; var sxe = 0.0; var sye = 0.0;
    var e_base = 0.0; var e_min = 0.0; var e_max = 0.0; var y_max = 0.0;
    var cnt = 0u;
    for (var oy = -2; oy <= 3; oy = oy + 1) {
        let ny = by + oy;
        if (ny < 0 || ny >= hi) { continue; }
        let uy = f32(oy) - fy;
        for (var ox = -2; ox <= 3; ox = ox + 1) {
            let ux = f32(ox) - fx;
            let d2 = ux * ux + uy * uy;
            if (d2 > 6.25) { continue; }
            let nx = bx + ox;
            if (nx < 0 || nx >= wi) { continue; }
            if (xtrans_ch(u32(nx), u32(ny), xb) != target_ch) { continue; }
            let s = read_alt(nx, ny);
            if (s.z == 0.0) { continue; }
            if (cnt == 0u) {
                e_base = s.y; e_min = s.y; e_max = s.y; y_max = s.x;
            } else {
                e_min = min(e_min, s.y);
                e_max = max(e_max, s.y);
                y_max = max(y_max, s.x);
            }
            let wt = 1.0 / (0.25 + d2 * d2);
            let de = s.y - e_base;
            s0 = s0 + wt;
            sx = sx + wt * ux;
            sy = sy + wt * uy;
            sxx = sxx + wt * ux * ux;
            sxy = sxy + wt * ux * uy;
            syy = syy + wt * uy * uy;
            se = se + wt * de;
            sxe = sxe + wt * ux * de;
            sye = sye + wt * uy * de;
            cnt = cnt + 1u;
        }
    }
    if (cnt == 0u || s0 <= 0.0) { return vec3<f32>(0.0); }
    let c00 = sxx * syy - sxy * sxy;
    let c01 = sy * sxy - sx * syy;
    let c02 = sx * sxy - sy * sxx;
    let det = s0 * c00 + sx * c01 + sy * c02;
    let tr = sxx + syy;
    var delta = se / s0;
    if (cnt >= 3u && det > 1.0e-4 * s0 * tr * tr) {
        delta = (c00 * se + c01 * sxe + c02 * sye) / det;
    }
    let est = select(e_base, clamp(e_base + delta, e_min, e_max), is_finite_f32(delta));
    return vec3<f32>(y_max, clamp(est, 0.0, MAX_SAMPLE), 1.0);
}

fn push_weighted(mean_e: f32, wsum: f32, val: f32, w: f32) -> vec2<f32> {
    if (w <= 0.0 || !is_finite_f32(w) || !is_finite_f32(val)) {
        return vec2<f32>(mean_e, wsum);
    }
    if (wsum <= 0.0) {
        return vec2<f32>(val, w);
    }
    let wn = wsum + w;
    let t = clamp(w / wn, 0.0, 1.0);
    return vec2<f32>(mean_e + (val - mean_e) * t, wn);
}

@compute @workgroup_size(16, 16, 1)
fn burst_merge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let mode = params.full_dims.z;
    let flags = params.full_dims.w;
    let lx = gid.x + params.wg_offset.x;
    let ly = gid.y + params.wg_offset.y;
    let t_hi = params.thresh.y;
    let ref_qvar = params.ref_meta.z;
    let ref_sig = params.alt_meta2.w;
    let alt_sig = params.alt_meta2.x;
    let alt_qvar = params.alt_meta2.y;
    let alt_gain_over_clip = params.alt_meta2.z;

    if (mode == 1u) {
        let btw = params.blk_tile.y;
        let bth = params.blk_tile.z;
        if (lx >= btw || ly >= bth) { return; }
        let bs = params.blk_grid.x;
        let bx = params.blk_grid.w + lx;
        let by = params.blk_tile.x + ly;
        let x0 = bx * bs;
        let y0 = by * bs;
        let x1 = min(x0 + bs, params.full_dims.x);
        let y1 = min(y0 + bs, params.full_dims.y);
        var z_sum = 0.0;
        var cnt = 0u;
        for (var gy = y0; gy < y1; gy = gy + 1u) {
            for (var gx = x0; gx < x1; gx = gx + 1u) {
                let rs = read_ref(gx, gy);
                if (rs.z == 0.0 || rs.x >= t_hi) { continue; }
                let als = read_alt_shifted(gx, gy);
                if (als.z == 0.0 || als.x >= t_hi) { continue; }
                let vr = scene_var(rs.x, ref_qvar, ref_sig);
                let y_exp = mul_cap(rs.y, alt_gain_over_clip);
                let va = scene_var(y_exp, alt_qvar, alt_sig);
                let rel = 0.002 * rs.y;
                let sigma = max(sqrt(vr + va + rel * rel), 1.0e-12);
                let z = min(abs(als.y - rs.y) / sigma, 1.0e30);
                z_sum = z_sum + select(1.0e30, z, is_finite_f32(z));
                cnt = cnt + 1u;
            }
        }
        let bidx = ly * btw + lx;
        if (cnt == 0u) {
            blk_buf[bidx] = vec2<f32>(1.0, 1.0);
            return;
        }
        let zm = z_sum / f32(cnt);
        let z_mean = select(1.0e30, zm, is_finite_f32(zm));
        let r_blk = 1.0 - smoothstep_safe(params.edges_a.y, params.edges_a.z, z_mean);
        let r_hl = select(1.0, r_blk, cnt >= 4u);
        blk_buf[bidx] = vec2<f32>(r_blk, r_hl);
        return;
    }

    let ir = params.inner_rect;
    if (lx >= ir.z || ly >= ir.w) { return; }
    let gx = ir.x + lx;
    let gy = ir.y + ly;
    let idx = ly * ir.z + lx;
    let rs = read_ref(gx, gy);
    let ref_clipped = rs.z > 0.0 && rs.x >= t_hi;

    if (mode == 0u) {
        if ((flags & 8u) != 0u) {
            let vf = select(0.0, rs.y, rs.z > 0.0 && rs.y > 0.0);
            out_buf[idx] = vf;
            if (ref_clipped) {
                atomicAdd(&stats[0], 1u);
            }
            atomicMax(&stats[3], bitcast<u32>(vf));
            return;
        }
        let max_clip_e = select(0.0, rs.y, rs.z > 0.0);
        if (rs.z > 0.0 && !ref_clipped) {
            let vr = scene_var(rs.x, ref_qvar, ref_sig);
            let w = sat_weight(rs.x) / vr;
            acc_buf[idx] = vec4<f32>(select(0.0, rs.y, w > 0.0), w, 0.0, max_clip_e);
        } else {
            acc_buf[idx] = vec4<f32>(0.0, 0.0, 0.0, max_clip_e);
            if (ref_clipped) {
                atomicAdd(&stats[0], 1u);
            }
        }
        return;
    }

    if (mode == 2u) {
        let als = read_alt_shifted(gx, gy);
        if (als.z == 0.0) { return; }
        var r_blk = 1.0;
        var r_blk_hl = 1.0;
        if ((flags & 2u) != 0u) {
            let inv_bs = 1.0 / f32(params.blk_grid.x);
            let fbw = params.blk_grid.y;
            let fbh = params.blk_grid.z;
            let fx = clamp((f32(gx) + 0.5) * inv_bs - 0.5, 0.0, f32(fbw - 1u));
            let fy = clamp((f32(gy) + 0.5) * inv_bs - 0.5, 0.0, f32(fbh - 1u));
            let bx0 = u32(floor(fx));
            let bx1 = min(bx0 + 1u, fbw - 1u);
            let by0 = u32(floor(fy));
            let by1 = min(by0 + 1u, fbh - 1u);
            let tx = fx - f32(bx0);
            let ty = fy - f32(by0);
            let blx = params.blk_grid.w;
            let bly = params.blk_tile.x;
            let btw = params.blk_tile.y;
            let p00 = blk_buf[(by0 - bly) * btw + (bx0 - blx)];
            let p10 = blk_buf[(by0 - bly) * btw + (bx1 - blx)];
            let p01 = blk_buf[(by1 - bly) * btw + (bx0 - blx)];
            let p11 = blk_buf[(by1 - bly) * btw + (bx1 - blx)];
            let t = p00 + (p10 - p00) * tx;
            let b = p01 + (p11 - p01) * tx;
            let rb = t + (b - t) * ty;
            r_blk = rb.x;
            r_blk_hl = rb.y;
        }
        var st = acc_buf[idx];
        let sw = sat_weight(als.x);
        if (sw <= 0.0) {
            let raise_clip = (rs.z == 0.0) || (ref_clipped && params.alt_meta.z < 1.0 && r_blk_hl > 0.5);
            if (raise_clip && als.y > st.w) {
                st.w = als.y;
                acc_buf[idx] = st;
            }
            return;
        }
        let ghost = params.thresh.z;
        if (rs.z == 0.0) {
            let va = scene_var(als.x, alt_qvar, alt_sig);
            let mw = push_weighted(st.x, st.y, als.y, sw / va);
            st.x = mw.x;
            st.y = mw.y;
        } else if (ref_clipped) {
            let va = scene_var(als.x, alt_qvar, alt_sig);
            var robust = 1.0;
            if (ghost > 0.0) {
                let e_clip_ref = params.ref_meta.w;
                let rel = 0.002 * e_clip_ref;
                let sigma = max(sqrt(va + rel * rel), 1.0e-12);
                let z_under = max(e_clip_ref - als.y, 0.0) / sigma;
                let r_under = 1.0 - smoothstep_safe(params.edges_b.y, params.edges_b.z, z_under);
                robust = r_under * r_blk_hl;
                if (robust < GHOST_THRESH) {
                    atomicAdd(&stats[2], 1u);
                }
            }
            let w = (sw * robust) / va;
            if (w > 0.0) {
                let mw = push_weighted(st.x, st.y, als.y, w);
                st.x = mw.x;
                st.y = mw.y;
                st.z = max(st.z, robust);
            }
        } else {
            let vr = scene_var(rs.x, ref_qvar, ref_sig);
            let y_exp = mul_cap(rs.y, alt_gain_over_clip);
            let va = scene_var(y_exp, alt_qvar, alt_sig);
            var robust = 1.0;
            if (ghost > 0.0) {
                let rel = 0.002 * rs.y;
                let sigma = max(sqrt(vr + va + rel * rel), 1.0e-12);
                let z_px = abs(als.y - rs.y) / sigma;
                let r_px = 1.0 - smoothstep_safe(params.edges_a.w, params.edges_b.x, z_px);
                robust = r_px * r_blk;
                if (robust < GHOST_THRESH) {
                    atomicAdd(&stats[2], 1u);
                }
            }
            let w = (sw * robust) / va;
            if (w > 0.0) {
                let mw = push_weighted(st.x, st.y, als.y, w);
                st.x = mw.x;
                st.y = mw.y;
            }
        }
        acc_buf[idx] = st;
        return;
    }

    // Mode 3: finalize.
    let st = acc_buf[idx];
    var merged = clamp(st.w, 0.0, MAX_SAMPLE);
    if (st.y > 0.0 && is_finite_f32(st.x) && is_finite_f32(st.y)) {
        let est = clamp(st.x, 0.0, MAX_SAMPLE);
        if (ref_clipped) {
            let c = clamp(st.z, 0.0, 1.0);
            if (c >= GHOST_THRESH) {
                atomicAdd(&stats[1], 1u);
            }
            let fb = clamp(st.w, 0.0, MAX_SAMPLE);
            merged = clamp(fb + (est - fb) * c, 0.0, MAX_SAMPLE);
        } else {
            merged = est;
        }
    }
    let vf = select(0.0, merged, is_finite_f32(merged) && merged > 0.0);
    out_buf[idx] = vf;
    atomicMax(&stats[3], bitcast<u32>(vf));
}
"#;

macro_rules! cube_lut_core_wgsl {
    () => {
        r#"
fn clamp_finite(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        return x;
    }
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0.0;
    }
    if ((bits & 0x80000000u) == 0u) {
        return bitcast<f32>(0x7f7fffffu);
    }
    return bitcast<f32>(0xff7fffffu);
}

fn lerp_convex(a: f32, b: f32, t: f32) -> f32 {
    return a * (1.0 - t) + b * t;
}

fn lut_linear_to_srgb_ch(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    let v = 1.055 * pow(x, 1.0 / 2.4) - 0.055;
    if (x <= 1.0) {
        return min(v, 1.0);
    }
    return v;
}

fn lut_srgb_to_linear_ch(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    if (x <= 0.04045) {
        return x * (1.0 / 12.92);
    }
    let base = (x + 0.055) / 1.055;
    let v = pow(base, 2.4);
    if (x <= 1.0) {
        return min(v, 1.0);
    }
    return clamp_finite(v);
}

fn normalize_ch(v: f32, lo: f32, hi: f32, unit_domain: bool) -> f32 {
    if (!is_finite_f32(v)) {
        return 0.0;
    }
    if (unit_domain) {
        return clamp(v, 0.0, 1.0);
    }
    if (v <= lo) {
        return 0.0;
    }
    if (v >= hi) {
        return 1.0;
    }
    let span = hi - lo;
    if (is_finite_f32(span) && span > 0.0) {
        return clamp((v - lo) / span, 0.0, 1.0);
    }
    let hspan = hi * 0.5 - lo * 0.5;
    if (is_finite_f32(hspan) && hspan > 0.0) {
        return clamp((v * 0.5 - lo * 0.5) / hspan, 0.0, 1.0);
    }
    return 0.0;
}

fn load_rgb(entry: u32) -> vec3<f32> {
    let b = entry * 3u;
    return vec3<f32>(lut_f32(b), lut_f32(b + 1u), lut_f32(b + 2u));
}

fn eval_lut(rgb: vec3<f32>, n: u32, flags: u32, dmin: vec3<f32>, dmax: vec3<f32>) -> vec3<f32> {
    let unit_domain = (flags & 8u) != 0u;
    let ur = normalize_ch(rgb.x, dmin.x, dmax.x, unit_domain);
    let ug = normalize_ch(rgb.y, dmin.y, dmax.y, unit_domain);
    let ub = normalize_ch(rgb.z, dmin.z, dmax.z, unit_domain);
    let last = n - 1u;
    let last_f = f32(last);

    let sr = ur * last_f;
    var ir = u32(floor(sr));
    var dr = 0.0;
    if (ir >= last) {
        ir = last - 1u;
        dr = 1.0;
    } else {
        dr = clamp(sr - f32(ir), 0.0, 1.0);
    }

    let sg = ug * last_f;
    var ig = u32(floor(sg));
    var dg = 0.0;
    if (ig >= last) {
        ig = last - 1u;
        dg = 1.0;
    } else {
        dg = clamp(sg - f32(ig), 0.0, 1.0);
    }

    let sb = ub * last_f;
    var ib = u32(floor(sb));
    var db = 0.0;
    if (ib >= last) {
        ib = last - 1u;
        db = 1.0;
    } else {
        db = clamp(sb - f32(ib), 0.0, 1.0);
    }

    if ((flags & 1u) == 0u) {
        let r = clamp_finite(lerp_convex(lut_f32(ir * 3u), lut_f32((ir + 1u) * 3u), dr));
        let g = clamp_finite(lerp_convex(lut_f32(ig * 3u + 1u), lut_f32((ig + 1u) * 3u + 1u), dg));
        let b = clamp_finite(lerp_convex(lut_f32(ib * 3u + 2u), lut_f32((ib + 1u) * 3u + 2u), db));
        return vec3<f32>(r, g, b);
    }

    let ox = 1u;
    let oy = n;
    let oz = n * n;
    let base = ir + ig * oy + ib * oz;

    if ((flags & 2u) != 0u) {
        let c000 = load_rgb(base);
        let c100 = load_rgb(base + ox);
        let c010 = load_rgb(base + oy);
        let c110 = load_rgb(base + ox + oy);
        let c001 = load_rgb(base + oz);
        let c101 = load_rgb(base + ox + oz);
        let c011 = load_rgb(base + oy + oz);
        let c111 = load_rgb(base + ox + oy + oz);
        let omr = 1.0 - dr;
        let omg = 1.0 - dg;
        let omb = 1.0 - db;
        let c00 = c000 * omr + c100 * dr;
        let c10 = c010 * omr + c110 * dr;
        let c01 = c001 * omr + c101 * dr;
        let c11 = c011 * omr + c111 * dr;
        let c0 = c00 * omg + c10 * dg;
        let c1 = c01 * omg + c11 * dg;
        let out = c0 * omb + c1 * db;
        return vec3<f32>(clamp_finite(out.x), clamp_finite(out.y), clamp_finite(out.z));
    }

    var i1 = 0u;
    var i2 = 0u;
    var w0 = 0.0;
    var w1 = 0.0;
    var w2 = 0.0;
    var w3 = 0.0;
    if (dr >= dg) {
        if (dg >= db) {
            i1 = ox; i2 = ox + oy;
            w0 = 1.0 - dr; w1 = dr - dg; w2 = dg - db; w3 = db;
        } else if (dr >= db) {
            i1 = ox; i2 = ox + oz;
            w0 = 1.0 - dr; w1 = dr - db; w2 = db - dg; w3 = dg;
        } else {
            i1 = oz; i2 = ox + oz;
            w0 = 1.0 - db; w1 = db - dr; w2 = dr - dg; w3 = dg;
        }
    } else if (dr >= db) {
        i1 = oy; i2 = ox + oy;
        w0 = 1.0 - dg; w1 = dg - dr; w2 = dr - db; w3 = db;
    } else if (dg >= db) {
        i1 = oy; i2 = oy + oz;
        w0 = 1.0 - dg; w1 = dg - db; w2 = db - dr; w3 = dr;
    } else {
        i1 = oz; i2 = oy + oz;
        w0 = 1.0 - db; w1 = db - dg; w2 = dg - dr; w3 = dr;
    }
    let a = load_rgb(base);
    let b = load_rgb(base + i1);
    let c = load_rgb(base + i2);
    let d = load_rgb(base + ox + oy + oz);
    let out = w0 * a + w1 * b + w2 * c + w3 * d;
    return vec3<f32>(clamp_finite(out.x), clamp_finite(out.y), clamp_finite(out.z));
}

fn apply_cube_lut_px(
    px: vec4<f32>,
    n: u32,
    flags: u32,
    domain_min: vec4<f32>,
    domain_max: vec3<f32>,
) -> vec4<f32> {
    let is_srgb = (flags & 4u) != 0u;
    let strength = domain_min.w;

    if (!is_srgb && strength == 1.0) {
        let out = eval_lut(px.xyz, n, flags, domain_min.xyz, domain_max);
        return vec4<f32>(out, px.w);
    }

    let src = vec3<f32>(
        select(0.0, px.x, is_finite_f32(px.x)),
        select(0.0, px.y, is_finite_f32(px.y)),
        select(0.0, px.z, is_finite_f32(px.z)),
    );
    if (strength == 0.0) {
        return vec4<f32>(src, px.w);
    }

    var mapped: vec3<f32>;
    if (is_srgb) {
        let enc = vec3<f32>(
            lut_linear_to_srgb_ch(src.x),
            lut_linear_to_srgb_ch(src.y),
            lut_linear_to_srgb_ch(src.z),
        );
        let raw = eval_lut(enc, n, flags, domain_min.xyz, domain_max);
        mapped = vec3<f32>(
            lut_srgb_to_linear_ch(raw.x),
            lut_srgb_to_linear_ch(raw.y),
            lut_srgb_to_linear_ch(raw.z),
        );
    } else {
        mapped = eval_lut(src, n, flags, domain_min.xyz, domain_max);
    }

    if (strength == 1.0) {
        return vec4<f32>(mapped, px.w);
    }
    return vec4<f32>(
        clamp_finite(lerp_convex(src.x, mapped.x, strength)),
        clamp_finite(lerp_convex(src.y, mapped.y, strength)),
        clamp_finite(lerp_convex(src.z, mapped.z, strength)),
        px.w,
    );
}
"#
    };
}

/// Adobe Cube LUT v1.0 (`.cube`) 1D and 3D compute shader (`RgbaF32 -> RgbaF32`),
/// matching `libimg_ops::CubeLut::apply_rgba_f32_with_options`.
///
/// Supports 1D linear and 3D tetrahedral (6-simplex) / trilinear interpolation
/// (red fastest, green middle, blue slowest), `LinearSrgb` and `Srgb` working
/// encodings, arbitrary finite `[domain_min, domain_max]` (overflow-safe for
/// full-range `f32` spans), convex `strength` blending in `[0, 1]`, and exact
/// alpha preservation.
pub const CUBE_LUT_WGSL: &str = concat!(
    r#"
struct CubeLutParams {
    // x = width, y = height, z = size (N >= 2), w = flags:
    //   bit 0: is_3d, bit 1: is_trilinear, bit 2: is_srgb, bit 3: unit_domain
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    // xyz = domain_min, w = strength in [0, 1]
    domain_min: vec4<f32>,
    // xyz = domain_max, w = unused
    domain_max: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: CubeLutParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> lut_data: array<f32>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn lut_f32(off: u32) -> f32 {
    return lut_data[off];
}
"#,
    cube_lut_core_wgsl!(),
    r#"
@compute @workgroup_size(16, 16, 1)
fn cube_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    let w = params.dims.x;
    let h = params.dims.y;
    if (x >= w || y >= h) {
        return;
    }
    let idx = y * w + x;
    dst_rgba[idx] = apply_cube_lut_px(
        src_rgba[idx],
        params.dims.z,
        params.dims.w,
        params.domain_min,
        params.domain_max.xyz,
    );
}
"#
);

macro_rules! icc_softproof_core_wgsl {
    () => {
        r#"
const STAGE_NONE: u32 = 0xffffffffu;
const D50_X: f32 = 0.9642;
const D50_Y: f32 = 1.0;
const D50_Z: f32 = 0.8249;
const PCS_XYZ_FROM_NORM: f32 = 65535.0 / 32768.0;
const PCS_XYZ_TO_NORM: f32 = 32768.0 / 65535.0;
const LAB_V2_TO_V4: f32 = 65535.0 / 65280.0;
const LAB_V4_TO_V2: f32 = 65280.0 / 65535.0;
const LAB_EPSILON: f32 = 216.0 / 24389.0;
const LAB_KAPPA: f32 = 24389.0 / 27.0;
const LAB_DELTA: f32 = 6.0 / 29.0;
const STEEP_EXACT_CUTOFF: f32 = 1.0 / 256.0;
const MATRIX_GAMUT_EPS: f32 = 1e-4;
const LOG10_E: f32 = 0.4342944819032518;

fn sanitize_nonneg_xyz(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        select(0.0, max(v.x, 0.0), is_finite_f32(v.x)),
        select(0.0, max(v.y, 0.0), is_finite_f32(v.y)),
        select(0.0, max(v.z, 0.0), is_finite_f32(v.z)),
    );
}

fn prog_f32(off: u32) -> f32 {
    return bitcast<f32>(prog_u32(off));
}

fn safe_pow(base: f32, exponent: f32) -> f32 {
    if (!is_finite_f32(base) || !is_finite_f32(exponent)) {
        return 0.0;
    }
    if (exponent == 0.0) {
        return 1.0;
    }
    if (base <= 0.0) {
        return 0.0;
    }
    let v = pow(base, exponent);
    return select(1.0, v, is_finite_f32(v));
}

fn safe_div_unit(num: f32, den: f32) -> f32 {
    if (den == 0.0) {
        if (num > 0.0) {
            return 1.0;
        }
        return 0.0;
    }
    return num / den;
}

fn eval_steep_fallback(fb: u32, off: u32, y_in: f32) -> f32 {
    let y = sanitize_unit(y_in);
    let p0 = prog_f32(off + 4u);
    let a = prog_f32(off + 5u);
    let b = prog_f32(off + 6u);
    let c = prog_f32(off + 7u);
    let d = prog_f32(off + 8u);
    let e = prog_f32(off + 9u);
    let f = prog_f32(off + 10u);
    var x = y;
    if (fb == 1u || fb == 2u) {
        x = safe_pow(y, p0);
    } else if (fb == 3u) {
        if (y <= 0.0) { x = 0.0; } else { x = safe_div_unit(safe_pow(y, p0) - b, a); }
    } else if (fb == 4u) {
        if (y <= c) { x = 0.0; } else { x = safe_div_unit(safe_pow(y - c, p0) - b, a); }
    } else if (fb == 5u) {
        if (d >= 1.0) {
            x = safe_div_unit(y, c);
        } else if (d <= 0.0) {
            if (y <= 0.0) { x = 0.0; } else { x = safe_div_unit(safe_pow(y, p0) - b, a); }
        } else if (y < c * d) {
            x = safe_div_unit(y, c);
        } else {
            x = safe_div_unit(safe_pow(y, p0) - b, a);
        }
    } else if (fb == 6u) {
        if (d >= 1.0) {
            x = safe_div_unit(y - f, c);
        } else if (d <= 0.0) {
            if (y <= e) { x = 0.0; } else { x = safe_div_unit(safe_pow(y - e, p0) - b, a); }
        } else if (y < c * d + f) {
            x = safe_div_unit(y - f, c);
        } else if (y > e) {
            x = safe_div_unit(safe_pow(y - e, p0) - b, a);
        } else {
            x = d;
        }
    } else if (fb == 7u) {
        // SMPTE ST 2084 PQ inverse EOTF.
        if (y <= 0.0) {
            x = 0.0;
        } else {
            let m1 = 2610.0 / 16384.0;
            let m2 = (2523.0 / 4096.0) * 128.0;
            let c1 = 3424.0 / 4096.0;
            let c2 = (2413.0 / 4096.0) * 32.0;
            let c3 = (2392.0 / 4096.0) * 32.0;
            let lp = pow(y, m1);
            x = pow(max((c1 + c2 * lp) / (1.0 + c3 * lp), 0.0), m2);
        }
    } else if (fb == 8u) {
        // ITU-R BT.2100 HLG inverse OOTF (gamma 1.2) + OETF.
        let scene = safe_pow(y, 1.0 / 1.2);
        if (scene <= 1.0 / 12.0) {
            x = sqrt(max(3.0 * scene, 0.0));
        } else {
            let ha = 0.17883277;
            let hb = 1.0 - 4.0 * ha;
            let hc = 0.55991073;
            x = ha * log(max(12.0 * scene - hb, 1e-12)) + hc;
        }
    } else if (fb == 9u) {
        x = safe_pow(y * (48.0 / 52.37), 1.0 / 2.6);
    } else if (fb == 10u) {
        if (y < 0.01) { x = 0.0; } else { x = 1.0 + (log(y) * LOG10_E) * 0.5; }
    } else if (fb == 11u) {
        if (y < 0.00316227766) { x = 0.0; } else { x = 1.0 + (log(y) * LOG10_E) * 0.4; }
    }
    return sanitize_unit(x);
}

fn interp_f32_table(data_off: u32, len: u32, u: f32) -> f32 {
    if (len == 0u) {
        return u;
    }
    if (len == 1u) {
        return prog_f32(data_off);
    }
    let last = len - 1u;
    let s = clamp(u * f32(last), 0.0, f32(last));
    let idx = min(u32(floor(s)), last - 1u);
    let frac = clamp(s - f32(idx), 0.0, 1.0);
    let a = prog_f32(data_off + idx);
    let b = prog_f32(data_off + idx + 1u);
    return a + (b - a) * frac;
}

fn eval_curve(off: u32, x: f32) -> f32 {
    let u = sanitize_unit(x);
    if (off == 0u) {
        return u;
    }
    let kind = prog_u32(off);
    if (kind == 0u) {
        return u;
    }
    let data_off = prog_u32(off + 2u);
    let len = prog_u32(off + 3u);
    var t = u;
    if (kind == 2u) {
        let fb = prog_u32(off + 1u);
        let use_fb = (fb != 0u && u < STEEP_EXACT_CUTOFF)
            || (fb == 4u && abs(u - prog_f32(off + 7u)) < STEEP_EXACT_CUTOFF);
        if (use_fb) {
            return eval_steep_fallback(fb, off, u);
        }
        t = sqrt(u);
    }
    return interp_f32_table(data_off, len, t);
}

fn apply_curves(v_in: vec4<f32>, base_off: u32, count: u32, clamp_out: bool) -> vec4<f32> {
    var a = array<f32, 4>(v_in.x, v_in.y, v_in.z, v_in.w);
    let n = min(count, 4u);
    for (var c = 0u; c < n; c = c + 1u) {
        let r = eval_curve(prog_u32(base_off + c), a[c]);
        a[c] = select(r, sanitize_unit(r), clamp_out);
    }
    return vec4<f32>(a[0], a[1], a[2], a[3]);
}

fn mul_stage_mat(stage_off: u32, v: vec3<f32>) -> vec3<f32> {
    let m = stage_off + 2u;
    return vec3<f32>(
        prog_f32(m) * v.x + prog_f32(m + 1u) * v.y + prog_f32(m + 2u) * v.z,
        prog_f32(m + 3u) * v.x + prog_f32(m + 4u) * v.y + prog_f32(m + 5u) * v.z,
        prog_f32(m + 6u) * v.x + prog_f32(m + 7u) * v.y + prog_f32(m + 8u) * v.z,
    );
}

fn clut_sample(data_off: u32, fmt: u32, idx: u32) -> f32 {
    if (fmt == 1u) {
        let w = prog_u32(data_off + (idx >> 1u));
        let raw = (w >> ((idx & 1u) * 16u)) & 0xffffu;
        return f32(raw) * (1.0 / 65535.0);
    }
    if (fmt == 2u) {
        let w = prog_u32(data_off + (idx >> 2u));
        let raw = (w >> ((idx & 3u) * 8u)) & 0xffu;
        return f32(raw) * (1.0 / 255.0);
    }
    return prog_f32(data_off + idx);
}

struct GridCoord {
    i0: u32,
    step: u32,
    frac: f32,
}

fn grid_coord(u: f32, n: u32) -> GridCoord {
    if (n <= 1u) {
        return GridCoord(0u, 0u, 0.0);
    }
    let last = n - 1u;
    let s = clamp(sanitize_unit(u) * f32(last), 0.0, f32(last));
    let i0 = min(u32(floor(s)), last - 1u);
    return GridCoord(i0, 1u, clamp(s - f32(i0), 0.0, 1.0));
}

fn interp_cube_3d(
    data_off: u32,
    fmt: u32,
    base: u32,
    steps: vec3<u32>,
    frac: vec3<f32>,
    out_ch: u32,
    trilinear: bool,
) -> vec4<f32> {
    let ox = steps.x;
    let oy = steps.y;
    let oz = steps.z;
    let dx = frac.x;
    let dy = frac.y;
    let dz = frac.z;
    var out = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    let nc = min(out_ch, 4u);
    if (trilinear) {
        for (var c = 0u; c < nc; c = c + 1u) {
            let b = base + c;
            let c000 = clut_sample(data_off, fmt, b);
            let c100 = clut_sample(data_off, fmt, b + ox);
            let c010 = clut_sample(data_off, fmt, b + oy);
            let c110 = clut_sample(data_off, fmt, b + ox + oy);
            let c001 = clut_sample(data_off, fmt, b + oz);
            let c101 = clut_sample(data_off, fmt, b + ox + oz);
            let c011 = clut_sample(data_off, fmt, b + oy + oz);
            let c111 = clut_sample(data_off, fmt, b + ox + oy + oz);
            let c00 = c000 + (c100 - c000) * dx;
            let c10 = c010 + (c110 - c010) * dx;
            let c01 = c001 + (c101 - c001) * dx;
            let c11 = c011 + (c111 - c011) * dx;
            let c0 = c00 + (c10 - c00) * dy;
            let c1 = c01 + (c11 - c01) * dy;
            out[c] = c0 + (c1 - c0) * dz;
        }
    } else {
        var i1 = 0u;
        var i2 = 0u;
        var w0 = 0.0;
        var w1 = 0.0;
        var w2 = 0.0;
        var w3 = 0.0;
        if (dx >= dy) {
            if (dy >= dz) {
                i1 = ox; i2 = ox + oy;
                w0 = 1.0 - dx; w1 = dx - dy; w2 = dy - dz; w3 = dz;
            } else if (dx >= dz) {
                i1 = ox; i2 = ox + oz;
                w0 = 1.0 - dx; w1 = dx - dz; w2 = dz - dy; w3 = dy;
            } else {
                i1 = oz; i2 = ox + oz;
                w0 = 1.0 - dz; w1 = dz - dx; w2 = dx - dy; w3 = dy;
            }
        } else if (dx >= dz) {
            i1 = oy; i2 = ox + oy;
            w0 = 1.0 - dy; w1 = dy - dx; w2 = dx - dz; w3 = dz;
        } else if (dy >= dz) {
            i1 = oy; i2 = oy + oz;
            w0 = 1.0 - dy; w1 = dy - dz; w2 = dz - dx; w3 = dx;
        } else {
            i1 = oz; i2 = oy + oz;
            w0 = 1.0 - dz; w1 = dz - dy; w2 = dy - dx; w3 = dx;
        }
        let i3 = ox + oy + oz;
        for (var c = 0u; c < nc; c = c + 1u) {
            let b = base + c;
            let v0 = clut_sample(data_off, fmt, b);
            let v1 = clut_sample(data_off, fmt, b + i1);
            let v2 = clut_sample(data_off, fmt, b + i2);
            let v3 = clut_sample(data_off, fmt, b + i3);
            out[c] = w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3;
        }
    }
    return vec4<f32>(out[0], out[1], out[2], out[3]);
}

fn eval_clut(stage_off: u32, v: vec4<f32>, trilinear: bool) -> vec4<f32> {
    let clut_meta = prog_u32(stage_off + 27u);
    let in_ch = clut_meta & 0xffu;
    let out_ch = (clut_meta >> 8u) & 0xffu;
    let fmt = (clut_meta >> 16u) & 0xffu;
    let g0 = prog_u32(stage_off + 28u);
    let g1 = prog_u32(stage_off + 29u);
    let g2 = prog_u32(stage_off + 30u);
    let g3 = prog_u32(stage_off + 31u);
    let data_off = prog_u32(stage_off + 32u);
    if (in_ch == 1u) {
        let gx = grid_coord(v.x, g0);
        let b0 = gx.i0 * out_ch;
        let b1 = (gx.i0 + gx.step) * out_ch;
        var out = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        let nc = min(out_ch, 4u);
        for (var c = 0u; c < nc; c = c + 1u) {
            let s0 = clut_sample(data_off, fmt, b0 + c);
            let s1 = clut_sample(data_off, fmt, b1 + c);
            out[c] = s0 + (s1 - s0) * gx.frac;
        }
        return vec4<f32>(out[0], out[1], out[2], out[3]);
    }
    if (in_ch == 3u || in_ch == 4u) {
        let gx = grid_coord(v.x, g0);
        let gy = grid_coord(v.y, g1);
        let gz = grid_coord(v.z, g2);
        var sz = out_ch;
        var k_off = 0u;
        var k_step = 0u;
        var dk = 0.0;
        var n_slices = 1u;
        if (in_ch == 4u) {
            let gk = grid_coord(v.w, g3);
            sz = g3 * out_ch;
            k_off = gk.i0 * out_ch;
            k_step = out_ch;
            dk = gk.frac;
            if (gk.step != 0u && dk != 0.0) {
                n_slices = 2u;
            }
        }
        let sy = g2 * sz;
        let sx = g1 * sy;
        let base0 = gx.i0 * sx + gy.i0 * sy + gz.i0 * sz + k_off;
        let steps = vec3<u32>(gx.step * sx, gy.step * sy, gz.step * sz);
        let frac = vec3<f32>(gx.frac, gy.frac, gz.frac);
        var v0 = vec4<f32>(0.0);
        for (var ks = 0u; ks < n_slices; ks = ks + 1u) {
            let slice = interp_cube_3d(
                data_off,
                fmt,
                base0 + ks * k_step,
                steps,
                frac,
                out_ch,
                trilinear,
            );
            if (ks == 0u) {
                v0 = slice;
            } else {
                v0 = v0 + (slice - v0) * dk;
            }
        }
        return v0;
    }
    return vec4<f32>(0.0);
}

// Single-call-site 5-step LUT interpreter (avoids exponential function-inlining
// blowup in SPIR-V/NIR/MSL compilers across Legacy, mAB, and mBA stages).
// Opcode encoding: 0 = nop, 1 = curves_a, 2 = curves_m, 3 = curves_b,
//                  4 = matrix (+ bias), 5 = CLUT.
fn eval_lut_stage(stage_off: u32, flags: u32, v_in: vec4<f32>) -> vec4<f32> {
    var v = v_in;
    let counts = prog_u32(stage_off + 26u);
    let a_len = counts & 0xffu;
    let m_len = (counts >> 8u) & 0xffu;
    let b_len = (counts >> 16u) & 0xffu;
    let trilinear = (flags & 512u) != 0u;
    let has_mat = (flags & 16u) != 0u;
    let has_clut = (flags & 32u) != 0u;
    let has_a = (flags & 64u) != 0u;
    let has_b = (flags & 256u) != 0u;
    var ops = array<u32, 5>(0u, 0u, 0u, 0u, 0u);
    var n_ops = 0u;
    if ((flags & 4u) == 0u) {
        // Legacy lut8 / lut16: pre-matrix -> in_curves -> CLUT -> out_curves.
        if (has_mat) { ops[n_ops] = 4u; n_ops = n_ops + 1u; }
        if (has_a) { ops[n_ops] = 1u; n_ops = n_ops + 1u; }
        ops[n_ops] = 5u; n_ops = n_ops + 1u;
        if (has_b) { ops[n_ops] = 3u; n_ops = n_ops + 1u; }
    } else if ((flags & 8u) != 0u) {
        // mAB: A -> CLUT -> M -> Matrix -> B.
        if (has_clut) {
            ops[n_ops] = 1u; n_ops = n_ops + 1u;
            ops[n_ops] = 5u; n_ops = n_ops + 1u;
        }
        if (has_mat) {
            ops[n_ops] = 2u; n_ops = n_ops + 1u;
            ops[n_ops] = 4u; n_ops = n_ops + 1u;
        }
        if (has_b) { ops[n_ops] = 3u; n_ops = n_ops + 1u; }
    } else {
        // mBA: B -> Matrix -> M -> CLUT -> A.
        if (has_b) { ops[n_ops] = 3u; n_ops = n_ops + 1u; }
        if (has_mat) {
            ops[n_ops] = 4u; n_ops = n_ops + 1u;
            ops[n_ops] = 2u; n_ops = n_ops + 1u;
        }
        if (has_clut) {
            ops[n_ops] = 5u; n_ops = n_ops + 1u;
            ops[n_ops] = 1u; n_ops = n_ops + 1u;
        }
    }
    for (var s = 0u; s < n_ops; s = s + 1u) {
        let op = ops[s];
        if (op <= 3u) {
            var coff = stage_off + 14u;
            var clen = a_len;
            if (op == 2u) {
                coff = stage_off + 18u;
                clen = m_len;
            } else if (op == 3u) {
                coff = stage_off + 22u;
                clen = b_len;
            }
            v = apply_curves(v, coff, clen, true);
        } else if (op == 4u) {
            let mv = mul_stage_mat(stage_off, v.xyz);
            v.x = sanitize_unit(mv.x + prog_f32(stage_off + 11u));
            v.y = sanitize_unit(mv.y + prog_f32(stage_off + 12u));
            v.z = sanitize_unit(mv.z + prog_f32(stage_off + 13u));
        } else {
            v = eval_clut(stage_off, v, trilinear);
        }
    }
    return v;
}

fn lab_f(t: f32) -> f32 {
    if (t > LAB_EPSILON) {
        let r = pow(t, 1.0 / 3.0);
        if (is_finite_f32(r) && r > 0.0) {
            return r - (r - t / (r * r)) * (1.0 / 3.0);
        }
        return r;
    }
    return (LAB_KAPPA * t + 16.0) * (1.0 / 116.0);
}

fn lab_f_inv(t: f32) -> f32 {
    if (t > LAB_DELTA) {
        return t * t * t;
    }
    return (116.0 * t - 16.0) * (1.0 / LAB_KAPPA);
}

fn xyz_to_lab_v4_norm(xyz: vec3<f32>) -> vec3<f32> {
    let fx = lab_f(max(xyz.x * (1.0 / D50_X), 0.0));
    let fy = lab_f(max(xyz.y * (1.0 / D50_Y), 0.0));
    let fz = lab_f(max(xyz.z * (1.0 / D50_Z), 0.0));
    let l = 116.0 * fy - 16.0;
    let a = 500.0 * (fx - fy);
    let b = 200.0 * (fy - fz);
    return vec3<f32>(
        sanitize_unit(l * 0.01),
        sanitize_unit((a + 128.0) * (1.0 / 255.0)),
        sanitize_unit((b + 128.0) * (1.0 / 255.0)),
    );
}

fn lab_v4_norm_to_xyz(lab: vec3<f32>) -> vec3<f32> {
    let l = lab.x * 100.0;
    let a = lab.y * 255.0 - 128.0;
    let b = lab.z * 255.0 - 128.0;
    let fy = (l + 16.0) * (1.0 / 116.0);
    let fx = fy + a * (1.0 / 500.0);
    let fz = fy - b * (1.0 / 200.0);
    let xr = lab_f_inv(fx);
    let yr = select(l * (1.0 / LAB_KAPPA), fy * fy * fy, l > LAB_KAPPA * LAB_EPSILON);
    let zr = lab_f_inv(fz);
    return vec3<f32>(max(xr * D50_X, 0.0), max(yr * D50_Y, 0.0), max(zr * D50_Z, 0.0));
}

// Unified forward (kind 0..=2: device -> XYZ) and inverse (kind 3..=5: XYZ -> device)
// stage evaluator so the entry point invokes `eval_lut_stage` and `apply_curves` once.
fn eval_pcs_stage(stage_off: u32, input: vec4<f32>) -> vec4<f32> {
    let kind = prog_u32(stage_off);
    let flags = prog_u32(stage_off + 1u);
    if (kind == 2u || kind == 5u) {
        var inp: vec4<f32>;
        if (kind == 2u) {
            inp = vec4<f32>(
                sanitize_unit(input.x),
                sanitize_unit(input.y),
                sanitize_unit(input.z),
                sanitize_unit(input.w),
            );
        } else {
            let xyz = sanitize_nonneg_xyz(input.xyz);
            var p: vec3<f32>;
            if ((flags & 1u) != 0u) {
                p = xyz_to_lab_v4_norm(xyz);
                if ((flags & 2u) != 0u) {
                    p = clamp(p * LAB_V4_TO_V2, vec3<f32>(0.0), vec3<f32>(1.0));
                }
            } else {
                p = vec3<f32>(
                    sanitize_unit(xyz.x * PCS_XYZ_TO_NORM),
                    sanitize_unit(xyz.y * PCS_XYZ_TO_NORM),
                    sanitize_unit(xyz.z * PCS_XYZ_TO_NORM),
                );
            }
            inp = vec4<f32>(p, 0.0);
        }
        let raw = eval_lut_stage(stage_off, flags, inp);
        if (kind == 2u) {
            var p = raw.xyz;
            var xyz: vec3<f32>;
            if ((flags & 1u) != 0u) {
                if ((flags & 2u) != 0u) {
                    p = clamp(p * LAB_V2_TO_V4, vec3<f32>(0.0), vec3<f32>(1.0));
                }
                xyz = lab_v4_norm_to_xyz(p);
            } else {
                xyz = p * PCS_XYZ_FROM_NORM;
            }
            return vec4<f32>(sanitize_nonneg_xyz(xyz), 0.0);
        }
        return vec4<f32>(
            sanitize_unit(raw.x),
            sanitize_unit(raw.y),
            sanitize_unit(raw.z),
            sanitize_unit(raw.w),
        );
    }

    var cin = vec4<f32>(0.0);
    let is_rgb = kind == 0u || kind == 3u;
    let is_inv = kind >= 3u;
    if (kind == 0u) {
        cin = vec4<f32>(
            sanitize_unit(input.x),
            sanitize_unit(input.y),
            sanitize_unit(input.z),
            0.0,
        );
    } else if (kind == 1u) {
        cin.x = sanitize_unit(input.x);
    } else if (kind == 3u) {
        cin = vec4<f32>(mul_stage_mat(stage_off, sanitize_nonneg_xyz(input.xyz)), 0.0);
    } else {
        let xyz = sanitize_nonneg_xyz(input.xyz);
        cin.x = select(xyz.y, xyz_to_lab_v4_norm(xyz).x, (flags & 1u) != 0u);
    }
    let cout = apply_curves(cin, stage_off + 14u, select(1u, 3u, is_rgb), is_inv);
    if (kind == 0u) {
        return vec4<f32>(sanitize_nonneg_xyz(mul_stage_mat(stage_off, cout.xyz)), 0.0);
    }
    if (kind == 1u) {
        var xyz: vec3<f32>;
        if ((flags & 1u) != 0u) {
            xyz = lab_v4_norm_to_xyz(vec3<f32>(cout.x, 128.0 / 255.0, 128.0 / 255.0));
        } else {
            xyz = vec3<f32>(cout.x * D50_X, cout.x * D50_Y, cout.x * D50_Z);
        }
        return vec4<f32>(sanitize_nonneg_xyz(xyz), 0.0);
    }
    if (kind == 3u) {
        return vec4<f32>(cout.xyz, 0.0);
    }
    return vec4<f32>(cout.x, 0.0, 0.0, 0.0);
}

fn delta_e_76_xyz_d50(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let la = xyz_to_lab_v4_norm(a);
    let lb = xyz_to_lab_v4_norm(b);
    let dl = (la.x - lb.x) * 100.0;
    let da = (la.y - lb.y) * 255.0;
    let db = (la.z - lb.z) * 255.0;
    let de = sqrt(dl * dl + da * da + db * db);
    return select(0.0, de, is_finite_f32(de));
}

fn outside_matrix_gamut(v: f32) -> bool {
    return !is_finite_f32(v) || v < -MATRIX_GAMUT_EPS || v > (1.0 + MATRIX_GAMUT_EPS);
}

struct SoftProofResult {
    rgba: vec4<f32>,
    diag: u32,
}

fn apply_softproof_px(
    px: vec4<f32>,
    flags: u32,
    disp_inv: u32,
    stages: vec4<u32>,
    src_abs: vec4<f32>,
    bpc: vec4<f32>,
    disp_scale: vec4<f32>,
    overlay: vec4<f32>,
) -> SoftProofResult {
    let premul = (flags & 1u) != 0u;
    let alpha = sanitize_unit(px.w);

    var rgb = px.xyz;
    if (premul) {
        if (alpha > 0.0) {
            rgb = vec3<f32>(px.x / alpha, px.y / alpha, px.z / alpha);
        } else {
            rgb = vec3<f32>(0.0);
        }
    }

    let need_gamut = (flags & 96u) != 0u;
    let has_rel = stages.w != STAGE_NONE;
    let rel_off = select(stages.y, stages.w, has_rel);
    var xyz = vec3<f32>(0.0);
    var proof_xyz = vec3<f32>(0.0);
    var rt_xyz = vec3<f32>(0.0);
    var cur = vec4<f32>(rgb, 0.0);
    var disp = vec4<f32>(0.0);
    var check_de = false;
    var is_mat_rel = false;
    var outside = false;
    var need_rel_rt = false;

    // 6-phase loop sharing a single `eval_pcs_stage` call site:
    //   0: src_fwd, 1: proof_inv, 2: proof_fwd_rel,
    //   3: proof_inv_rel (optional), 4: proof_fwd_rel for rt (optional), 5: disp_inv.
    for (var phase = 0u; phase < 6u; phase = phase + 1u) {
        if ((phase == 3u || phase == 4u) && !need_rel_rt) {
            continue;
        }
        var st_off = stages.x;
        var st_in = cur;
        if (phase == 1u) {
            st_off = stages.y;
            st_in = vec4<f32>(xyz, 0.0);
        } else if (phase == 2u || phase == 4u) {
            st_off = stages.z;
        } else if (phase == 3u) {
            st_off = rel_off;
            st_in = vec4<f32>(xyz, 0.0);
        } else if (phase == 5u) {
            st_off = disp_inv;
            var dxyz = proof_xyz;
            if ((flags & 8u) != 0u) {
                dxyz = dxyz * disp_scale.xyz;
            }
            st_in = vec4<f32>(dxyz, 0.0);
        }
        let res = eval_pcs_stage(st_off, st_in);
        if (phase == 0u) {
            xyz = res.xyz;
            if ((flags & 2u) != 0u) {
                xyz = xyz * src_abs.xyz;
            }
            if ((flags & 4u) != 0u) {
                xyz = max(xyz * bpc.w + bpc.xyz, vec3<f32>(0.0));
            }
        } else if (phase == 1u || phase == 3u) {
            cur = res;
        } else if (phase == 2u) {
            proof_xyz = res.xyz;
            rt_xyz = proof_xyz;
            if (need_gamut) {
                if (prog_u32(rel_off) == 3u) {
                    is_mat_rel = true;
                    let lin = mul_stage_mat(rel_off, xyz);
                    outside = outside_matrix_gamut(lin.x)
                        || outside_matrix_gamut(lin.y)
                        || outside_matrix_gamut(lin.z);
                    check_de = outside || disp_scale.w > 1e-5;
                } else {
                    check_de = true;
                }
                need_rel_rt = check_de && has_rel;
            }
        } else if (phase == 4u) {
            rt_xyz = res.xyz;
        } else {
            disp = res;
        }
    }

    var de = 0.0;
    var oog = false;
    if (check_de) {
        let thresh = src_abs.w;
        de = delta_e_76_xyz_d50(xyz, rt_xyz);
        if (is_mat_rel && thresh == 0.0) {
            oog = outside || de > 1e-3;
        } else {
            oog = de > thresh;
        }
    }

    var drgb = disp.xyz;
    if ((flags & 16u) != 0u) {
        drgb = vec3<f32>(disp.x, disp.x, disp.x);
    }
    if ((flags & 32u) != 0u && oog) {
        let oa = overlay.w;
        drgb = drgb * (1.0 - oa) + overlay.xyz * oa;
    }
    if (premul) {
        if (alpha == 0.0) {
            drgb = vec3<f32>(0.0);
        } else {
            drgb = drgb * alpha;
        }
    }
    var diag = 0u;
    if ((flags & 64u) != 0u) {
        let de_clean = select(0.0, max(de, 0.0), is_finite_f32(de));
        diag = (bitcast<u32>(de_clean) & 0x7fffffffu) | select(0u, 0x80000000u, oog);
    }
    return SoftProofResult(
        vec4<f32>(
            sanitize_unit(drgb.x),
            sanitize_unit(drgb.y),
            sanitize_unit(drgb.z),
            alpha,
        ),
        diag,
    );
}
"#
    };
}

/// Exact ICC v2/v4 `source -> proof -> display` soft-proofing compute shader
/// executing a flattened `libimg_ops::SoftProofProgram` (`RgbaF32 -> RgbaF32`).
///
/// Matches `libimg_ops::SoftProofTransform::apply_rgba_f32` across RGB/Gray
/// matrix-shapers, legacy `lut8`/`lut16`, `mAB`/`mBA` multi-LUTs, 1D/3D/4D CMYK
/// CLUTs (tetrahedral & trilinear), `sqrt`-indexed curves with exact steep-knee
/// analytic fallbacks, ISO 18619 BPC, paper-white simulation, CIE76 `ΔE*ab`
/// gamut round-trip checks, optional straight-space out-of-gamut overlay, and
/// optional packed per-pixel diagnostic output (`bit 31 = oog`,
/// `bits 0..31 = non-negative f32 ΔE*ab`).
pub const ICC_SOFTPROOF_WGSL: &str = concat!(
    r#"
struct SoftProofParams {
    // x = width, y = height, z = flags, w = disp_inv stage offset
    // flags: bit 0 premultiplied, bit 1 has_src_abs, bit 2 has_bpc,
    //        bit 3 has_disp_scale, bit 4 disp_is_gray, bit 5 has_overlay,
    //        bit 6 write_diag
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    // [src_fwd, proof_inv, proof_fwd_rel, proof_inv_rel (0xffffffff = none)]
    stages: vec4<u32>,
    // xyz = src_to_proof_abs, w = gamut_delta_e_threshold
    src_abs: vec4<f32>,
    // xyz = bpc offset, w = bpc scale
    bpc: vec4<f32>,
    // xyz = proof_to_disp_scale, w = proof_black_y
    disp_scale: vec4<f32>,
    // xyz = overlay RGB, w = overlay opacity in [0, 1]
    overlay: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: SoftProofParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> program: array<u32>;
@group(0) @binding(4) var<storage, read_write> diag_out: array<u32>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_unit(v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0.0;
    }
    if (bits == 0x7f800000u) {
        return 1.0;
    }
    if ((bits & 0x80000000u) != 0u) {
        return 0.0;
    }
    return min(v, 1.0);
}

fn prog_u32(off: u32) -> u32 {
    return program[off];
}
"#,
    icc_softproof_core_wgsl!(),
    r#"
@compute @workgroup_size(16, 16, 1)
fn icc_softproof(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    let w = params.dims.x;
    let h = params.dims.y;
    if (x >= w || y >= h) {
        return;
    }
    let idx = y * w + x;
    let flags = params.dims.z;
    let out = apply_softproof_px(
        src_rgba[idx],
        flags,
        params.dims.w,
        params.stages,
        params.src_abs,
        params.bpc,
        params.disp_scale,
        params.overlay,
    );
    dst_rgba[idx] = out.rgba;
    if ((flags & 64u) != 0u) {
        diag_out[idx] = out.diag;
    }
}
"#
);

macro_rules! sharpen_core_wgsl {
    () => {
        r#"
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

fn fetch_h(sx: i32, sy: u32, w: u32, luma_only: bool) -> vec4<f32> {
    if (sx < 0) {
        return vec4<f32>(0.0);
    }
    let px = src_rgba[sy * w + u32(sx)];
    if (luma_only) {
        let r = sanitize_unit(px.x);
        let g = sanitize_unit(px.y);
        let b = sanitize_unit(px.z);
        return vec4<f32>(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(sanitize_f32(px.x), sanitize_f32(px.y), sanitize_f32(px.z), 0.0);
}

fn fetch_v(sx: u32, sy: i32, w: u32) -> vec4<f32> {
    if (sy < 0) {
        return vec4<f32>(0.0);
    }
    return blur_buf[u32(sy) * w + sx];
}

fn combine_pixel(orig: vec4<f32>, blur: vec4<f32>, flags: u32, radius: u32) -> vec4<f32> {
    let mode = flags & 3u;
    let amount = params.knobs.x;
    let thresh = params.knobs.y;
    let halo = params.knobs.z;
    let has_halo = (flags & 32u) != 0u;
    let clamp_out = (flags & 64u) != 0u;

    if (mode == 1u) {
        // Per-channel RGB unsharp mask (matches libimg_ir::unsharp when unclamped/no halo).
        if (amount == 0.0 || radius == 0u) {
            if (clamp_out) {
                return vec4<f32>(
                    sanitize_unit(orig.x),
                    sanitize_unit(orig.y),
                    sanitize_unit(orig.z),
                    orig.w,
                );
            }
            return orig;
        }
        var o = array<f32, 3>(sanitize_f32(orig.x), sanitize_f32(orig.y), sanitize_f32(orig.z));
        var b = array<f32, 3>(blur.x, blur.y, blur.z);
        var out = array<f32, 3>(o[0], o[1], o[2]);
        for (var c = 0u; c < 3u; c = c + 1u) {
            let diff = o[c] - b[c];
            if (abs(diff) >= thresh) {
                var delta = amount * diff;
                if (has_halo) {
                    delta = clamp(delta, -halo, halo);
                }
                out[c] = o[c] + delta;
            }
            if (clamp_out) {
                out[c] = sanitize_unit(out[c]);
            }
        }
        return vec4<f32>(out[0], out[1], out[2], orig.w);
    }

    let r = sanitize_unit(orig.x);
    let g = sanitize_unit(orig.y);
    let b = sanitize_unit(orig.z);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let diff = luma - blur.x;
    let ad = abs(diff);
    var delta = 0.0;
    if (ad > thresh) {
        var gain = amount;
        if (mode == 2u) {
            // Midtone-weighted clarity bell: peaks at 1.0 for luma = 0.5, 0.0 at 0 and 1.
            gain = amount * (4.0 * luma * (1.0 - luma));
        }
        let mag = (ad - thresh) * gain;
        var signed_d = select(-mag, mag, diff >= 0.0);
        if (has_halo) {
            signed_d = clamp(signed_d, -halo, halo);
        }
        delta = signed_d;
    }
    return vec4<f32>(
        clamp(r + delta, 0.0, 1.0),
        clamp(g + delta, 0.0, 1.0),
        clamp(b + delta, 0.0, 1.0),
        orig.w,
    );
}

"#
    };
}

macro_rules! sharpen_header_wgsl {
    () => {
        r#"
struct SharpenParams {
    // x = width, y = height, z = radius, w = flags:
    //   bits 0..2: mode (0 = OutputLuma, 1 = UnsharpMask, 2 = Clarity)
    //   bit 2: pass (0 = horizontal blur, 1 = vertical blur + combine)
    //   bits 3..5: border (0 = Clamp, 1 = Zero, 2 = Reflect101)
    //   bit 5: has_halo_limit
    //   bit 6: clamp_output
    dims: vec4<u32>,
    wg_offset: vec4<u32>,
    // x = amount, y = threshold, z = halo_limit, w = unused
    knobs: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: SharpenParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> blur_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;

fn sanitize_f32(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u) {
        return 0.0;
    }
    return x;
}

fn sanitize_unit(v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0.0;
    }
    if (bits == 0x7f800000u) {
        return 1.0;
    }
    if ((bits & 0x80000000u) != 0u) {
        return 0.0;
    }
    return min(v, 1.0);
}
"#
    };
}

/// Two-pass `var<workgroup>`-tiled separable Gaussian sharpen & clarity compute
/// shader (`RgbaF32 -> RgbaF32`, `14,500 B` shared memory for `radius <= 20`,
/// direct global-memory fallback for `radius > 20`).
///
/// - Pass 0 (`pass == 0`): horizontal Gaussian blur from `src_rgba` into
///   `dst_rgba` (Rec.709 luminance of `[0, 1]`-sanitized RGB for `OutputLuma`
///   and `Clarity`; finite-sanitized RGB for `UnsharpMask`).
/// - Pass 1 (`pass == 1`): vertical Gaussian blur from `blur_buf` fused with
///   the sharpen/clarity combine against `src_rgba` into `dst_rgba`, preserving
///   alpha.
pub const SHARPEN_WGSL: &str = concat!(
    sharpen_header_wgsl!(),
    r#"
const TILE: u32 = 16u;
const MAX_SHARED_RADIUS: u32 = 20u;
const SHARED_STRIDE: u32 = 56u; // TILE + 2 * MAX_SHARED_RADIUS

var<workgroup> shared_tile: array<vec4<f32>, 896>; // 16 * 56 * 16 B = 14,336 B
var<workgroup> shared_weights: array<f32, 41>;     // 164 B
"#,
    sharpen_core_wgsl!(),
    r#"
@compute @workgroup_size(16, 16, 1)
fn sharpen(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let w = params.dims.x;
    let h = params.dims.y;
    let radius = params.dims.z;
    let flags = params.dims.w;
    let is_vert = (flags & 4u) != 0u;
    let border = (flags >> 3u) & 3u;
    let luma_only = (flags & 3u) != 1u;
    let taps = 2u * radius + 1u;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    let wi = i32(w);
    let hi = i32(h);
    let ri = i32(radius);

    if (radius <= MAX_SHARED_RADIUS) {
        let tid = lid.y * TILE + lid.x;
        if (tid < taps) {
            shared_weights[tid] = weights[tid];
        }
        let span = TILE + 2u * radius;
        if (!is_vert) {
            let base_x = i32(wid.x * TILE + params.wg_offset.x) - ri;
            let row_base = lid.y * SHARED_STRIDE;
            if (y < h) {
                for (var col = lid.x; col < span; col = col + TILE) {
                    let sx = resolve_border(base_x + i32(col), wi, border);
                    shared_tile[row_base + col] = fetch_h(sx, y, w, luma_only);
                }
            }
            workgroupBarrier();
            if (x >= w || y >= h) {
                return;
            }
            var acc = vec4<f32>(0.0);
            for (var k = 0u; k < taps; k = k + 1u) {
                acc = acc + shared_tile[row_base + lid.x + k] * shared_weights[k];
            }
            dst_rgba[y * w + x] = acc;
            return;
        } else {
            let base_y = i32(wid.y * TILE + params.wg_offset.y) - ri;
            if (x < w) {
                for (var row = lid.y; row < span; row = row + TILE) {
                    let sy = resolve_border(base_y + i32(row), hi, border);
                    shared_tile[row * TILE + lid.x] = fetch_v(x, sy, w);
                }
            }
            workgroupBarrier();
            if (x >= w || y >= h) {
                return;
            }
            var acc = vec4<f32>(0.0);
            for (var k = 0u; k < taps; k = k + 1u) {
                acc = acc + shared_tile[(lid.y + k) * TILE + lid.x] * shared_weights[k];
            }
            let idx = y * w + x;
            dst_rgba[idx] = combine_pixel(src_rgba[idx], acc, flags, radius);
            return;
        }
    }

    if (x >= w || y >= h) {
        return;
    }
    var acc = vec4<f32>(0.0);
    if (!is_vert) {
        let xi = i32(x);
        for (var k = 0u; k < taps; k = k + 1u) {
            let sx = resolve_border(xi + i32(k) - ri, wi, border);
            acc = acc + fetch_h(sx, y, w, luma_only) * weights[k];
        }
        dst_rgba[y * w + x] = acc;
    } else {
        let yi = i32(y);
        for (var k = 0u; k < taps; k = k + 1u) {
            let sy = resolve_border(yi + i32(k) - ri, hi, border);
            acc = acc + fetch_v(x, sy, w) * weights[k];
        }
        let idx = y * w + x;
        dst_rgba[idx] = combine_pixel(src_rgba[idx], acc, flags, radius);
    }
}
"#
);

/// Barrier-free direct-memory `sharpen` variant for CPU-executed `Software`
/// adapters (avoids `workgroupBarrier()` coroutine overhead on Lavapipe while
/// sharing the exact `sharpen_core_wgsl!` math and bind-group layout).
pub(crate) const SHARPEN_DIRECT_WGSL: &str = concat!(
    sharpen_header_wgsl!(),
    sharpen_core_wgsl!(),
    r#"
@compute @workgroup_size(16, 16, 1)
fn sharpen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    if (x >= w || y >= h) {
        return;
    }
    let radius = params.dims.z;
    let flags = params.dims.w;
    let is_vert = (flags & 4u) != 0u;
    let border = (flags >> 3u) & 3u;
    let luma_only = (flags & 3u) != 1u;
    let taps = 2u * radius + 1u;
    let ri = i32(radius);
    var acc = vec4<f32>(0.0);
    if (!is_vert) {
        let wi = i32(w);
        let xi = i32(x);
        for (var k = 0u; k < taps; k = k + 1u) {
            let sx = resolve_border(xi + i32(k) - ri, wi, border);
            acc = acc + fetch_h(sx, y, w, luma_only) * weights[k];
        }
        dst_rgba[y * w + x] = acc;
    } else {
        let hi = i32(h);
        let yi = i32(y);
        for (var k = 0u; k < taps; k = k + 1u) {
            let sy = resolve_border(yi + i32(k) - ri, hi, border);
            acc = acc + fetch_v(x, sy, w) * weights[k];
        }
        let idx = y * w + x;
        dst_rgba[idx] = combine_pixel(src_rgba[idx], acc, flags, radius);
    }
}
"#
);

macro_rules! mega_helpers_wgsl {
    () => {
        r#"
const MEGA_OP_OPCHAIN: u32 = 1u;
const MEGA_OP_TONEMAP: u32 = 2u;
const MEGA_OP_CUBE_LUT: u32 = 3u;
const MEGA_OP_SOFTPROOF: u32 = 4u;

var<private> mega_lut_base: u32 = 0u;
var<private> mega_sp_base: u32 = 0u;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_f32(x: f32) -> f32 {
    if (!is_finite_f32(x)) {
        return 0.0;
    }
    return x;
}

fn sanitize_unit(v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0.0;
    }
    if (bits == 0x7f800000u) {
        return 1.0;
    }
    if ((bits & 0x80000000u) != 0u) {
        return 0.0;
    }
    return min(v, 1.0);
}

fn mega_f32(off: u32) -> f32 {
    return bitcast<f32>(mega_data[off]);
}

fn mega_vec4_f32(off: u32) -> vec4<f32> {
    return vec4<f32>(
        bitcast<f32>(mega_data[off]),
        bitcast<f32>(mega_data[off + 1u]),
        bitcast<f32>(mega_data[off + 2u]),
        bitcast<f32>(mega_data[off + 3u]),
    );
}

fn mega_vec4_u32(off: u32) -> vec4<u32> {
    return vec4<u32>(
        mega_data[off],
        mega_data[off + 1u],
        mega_data[off + 2u],
        mega_data[off + 3u],
    );
}

fn lut_f32(off: u32) -> f32 {
    return bitcast<f32>(mega_data[mega_lut_base + off]);
}

fn prog_u32(off: u32) -> u32 {
    return mega_data[mega_sp_base + off];
}
"#
    };
}

macro_rules! mega_dispatch_wgsl {
    () => {
        r#"
// Execute `stage_count` packed pointwise `RgbaF32 -> RgbaF32` stages in registers.
// Each 4-word header at `table_off + s * 4` is `(kind, param_off, data_off, aux)`.
fn run_mega_stages(px_in: vec4<f32>, stage_count: u32, table_off: u32) -> vec4<f32> {
    var px = px_in;
    for (var s = 0u; s < stage_count; s = s + 1u) {
        let h = table_off + s * 4u;
        let kind = mega_data[h];
        let poff = mega_data[h + 1u];
        let doff = mega_data[h + 2u];
        let aux = mega_data[h + 3u];
        if (kind == MEGA_OP_OPCHAIN) {
            px = apply_opchain_px(
                px,
                aux,
                mega_vec4_f32(poff),
                mega_vec4_f32(poff + 4u),
                mega_vec4_f32(poff + 8u),
                mega_vec4_f32(poff + 12u),
                mega_vec4_f32(poff + 16u),
                mega_vec4_f32(poff + 20u),
                mega_vec4_f32(poff + 24u),
                mega_vec4_f32(poff + 28u),
                mega_vec4_f32(poff + 32u),
            );
        } else if (kind == MEGA_OP_TONEMAP) {
            let coeffs = mega_vec4_f32(poff);
            let extra = vec3<f32>(
                mega_f32(poff + 4u),
                mega_f32(poff + 5u),
                mega_f32(poff + 6u),
            );
            px = apply_tonemap_px(px, aux, coeffs, extra);
        } else if (kind == MEGA_OP_CUBE_LUT) {
            mega_lut_base = doff;
            let n = mega_data[poff];
            let dmin = mega_vec4_f32(poff + 1u);
            let dmax = vec3<f32>(
                mega_f32(poff + 5u),
                mega_f32(poff + 6u),
                mega_f32(poff + 7u),
            );
            px = apply_cube_lut_px(px, n, aux, dmin, dmax);
        } else if (kind == MEGA_OP_SOFTPROOF) {
            mega_sp_base = doff;
            let disp_inv = mega_data[poff];
            let stages = mega_vec4_u32(poff + 1u);
            let src_abs = mega_vec4_f32(poff + 5u);
            let bpc = mega_vec4_f32(poff + 9u);
            let disp_scale = mega_vec4_f32(poff + 13u);
            let overlay = mega_vec4_f32(poff + 17u);
            px = apply_softproof_px(
                px,
                aux,
                disp_inv,
                stages,
                src_abs,
                bpc,
                disp_scale,
                overlay,
            ).rgba;
        }
    }
    return px;
}
"#
    };
}

/// Fused multi-stage pointwise `RgbaF32 -> RgbaF32` mega-pipeline compute shader
/// (`0 B` `var<workgroup>`, zero intermediate global VRAM roundtrips).
///
/// Executes any contiguous sequence of `OpChain`, `ToneMap` / `ToneMapRolloff`,
/// 1D/3D `.cube` `CubeLut`, and exact ICC v2/v4 `SoftProof` stages packed into a
/// single `mega_data` storage buffer, sharing the exact WGSL math cores of the
/// standalone shaders. Supports optional compact ROI output (`params.roi =
/// (roi_x, roi_y, dst_w, dst_h)`) so the final pass of a halo-overlapped 2D
/// tile skips halo pixels and writes a single contiguous readback span.
pub const RGBA_MEGA_WGSL: &str = concat!(
    r#"
struct RgbaMegaParams {
    // x = src_width, y = src_height, z = stage_count, w = stage_table_off
    dims: vec4<u32>,
    // x = offset_x, y = offset_y, z = 0, w = 0
    wg_offset: vec4<u32>,
    // x = roi_x, y = roi_y, z = dst_width, w = dst_height
    roi: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: RgbaMegaParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> mega_data: array<u32>;
"#,
    mega_helpers_wgsl!(),
    opchain_core_wgsl!(),
    tonemap_core_wgsl!(),
    cube_lut_core_wgsl!(),
    icc_softproof_core_wgsl!(),
    mega_dispatch_wgsl!(),
    r#"
@compute @workgroup_size(16, 16, 1)
fn rgba_mega(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gx = gid.x + params.wg_offset.x;
    let gy = gid.y + params.wg_offset.y;
    let dst_w = params.roi.z;
    let dst_h = params.roi.w;
    if (gx >= dst_w || gy >= dst_h) {
        return;
    }
    let x = params.roi.x + gx;
    let y = params.roi.y + gy;
    let w = params.dims.x;
    if (x >= w || y >= params.dims.y) {
        return;
    }
    let px = src_rgba[y * w + x];
    dst_rgba[gy * dst_w + gx] = run_mega_stages(px, params.dims.z, params.dims.w);
}
"#
);

macro_rules! sharpen_mega_header_wgsl {
    () => {
        r#"
struct SharpenMegaParams {
    // x = src_width, y = src_height, z = radius, w = sharpen flags
    dims: vec4<u32>,
    // x = offset_x, y = offset_y, z = stage_count, w = stage_table_off
    wg_offset: vec4<u32>,
    // x = amount, y = threshold, z = halo_limit, w = unused
    knobs: vec4<f32>,
    // x = roi_x, y = roi_y, z = dst_width, w = dst_height
    roi: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: SharpenMegaParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> blur_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> mega_data: array<u32>;
"#
    };
}

/// Fused `var<workgroup>`-tiled `Sharpen` vertical-blur + combine + trailing
/// pointwise `RgbaF32` mega-pipeline shader (`14,500 B` shared memory for
/// `radius <= 20`, direct global-memory fallback for `radius > 20`).
///
/// Gaussian kernel weights reside at `mega_data[0..2*radius+1]` (so Pass 0 of
/// [`SHARPEN_WGSL`] binds the same buffer directly with zero extra allocation),
/// followed by the packed pointwise epilogue (`OpChain`, `ToneMap`,
/// `ToneMapRolloff`, `CubeLut`, `SoftProof`) at `params.wg_offset.w`. Supports
/// compact ROI output via `params.roi = (roi_x, roi_y, dst_w, dst_h)`.
pub const SHARPEN_MEGA_WGSL: &str = concat!(
    sharpen_mega_header_wgsl!(),
    r#"
const TILE: u32 = 16u;
const MAX_SHARED_RADIUS: u32 = 20u;

var<workgroup> shared_tile: array<vec4<f32>, 896>; // 16 * 56 * 16 B = 14,336 B
var<workgroup> shared_weights: array<f32, 41>;     // 164 B
"#,
    mega_helpers_wgsl!(),
    opchain_core_wgsl!(),
    tonemap_core_wgsl!(),
    cube_lut_core_wgsl!(),
    icc_softproof_core_wgsl!(),
    sharpen_core_wgsl!(),
    mega_dispatch_wgsl!(),
    r#"
@compute @workgroup_size(16, 16, 1)
fn sharpen_mega(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let w = params.dims.x;
    let h = params.dims.y;
    let radius = params.dims.z;
    let flags = params.dims.w;
    let border = (flags >> 3u) & 3u;
    let taps = 2u * radius + 1u;
    let gx = gid.x + params.wg_offset.x;
    let gy = gid.y + params.wg_offset.y;
    let dst_w = params.roi.z;
    let dst_h = params.roi.w;
    let x = params.roi.x + gx;
    let y = params.roi.y + gy;
    let hi = i32(h);
    let ri = i32(radius);
    var acc = vec4<f32>(0.0);

    if (radius <= MAX_SHARED_RADIUS) {
        let tid = lid.y * TILE + lid.x;
        if (tid < taps) {
            shared_weights[tid] = mega_f32(tid);
        }
        let span = TILE + 2u * radius;
        let base_y = i32(params.roi.y + wid.y * TILE + params.wg_offset.y) - ri;
        if (gx < dst_w && x < w) {
            for (var row = lid.y; row < span; row = row + TILE) {
                let sy = resolve_border(base_y + i32(row), hi, border);
                shared_tile[row * TILE + lid.x] = fetch_v(x, sy, w);
            }
        }
        workgroupBarrier();
        if (gx >= dst_w || gy >= dst_h || x >= w || y >= h) {
            return;
        }
        for (var k = 0u; k < taps; k = k + 1u) {
            acc = acc + shared_tile[(lid.y + k) * TILE + lid.x] * shared_weights[k];
        }
    } else {
        if (gx >= dst_w || gy >= dst_h || x >= w || y >= h) {
            return;
        }
        let yi = i32(y);
        for (var k = 0u; k < taps; k = k + 1u) {
            let sy = resolve_border(yi + i32(k) - ri, hi, border);
            acc = acc + fetch_v(x, sy, w) * mega_f32(k);
        }
    }

    let sharpened = combine_pixel(src_rgba[y * w + x], acc, flags, radius);
    dst_rgba[gy * dst_w + gx] = run_mega_stages(sharpened, params.wg_offset.z, params.wg_offset.w);
}
"#
);

/// Barrier-free direct-memory `sharpen_mega` variant for CPU-executed `Software`
/// adapters (avoids `workgroupBarrier()` coroutine overhead on Lavapipe while
/// sharing the exact `sharpen_mega` math and bind-group layout).
pub(crate) const SHARPEN_MEGA_DIRECT_WGSL: &str = concat!(
    sharpen_mega_header_wgsl!(),
    mega_helpers_wgsl!(),
    opchain_core_wgsl!(),
    tonemap_core_wgsl!(),
    cube_lut_core_wgsl!(),
    icc_softproof_core_wgsl!(),
    sharpen_core_wgsl!(),
    mega_dispatch_wgsl!(),
    r#"
@compute @workgroup_size(16, 16, 1)
fn sharpen_mega(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gx = gid.x + params.wg_offset.x;
    let gy = gid.y + params.wg_offset.y;
    let dst_w = params.roi.z;
    let dst_h = params.roi.w;
    if (gx >= dst_w || gy >= dst_h) {
        return;
    }
    let w = params.dims.x;
    let h = params.dims.y;
    let x = params.roi.x + gx;
    let y = params.roi.y + gy;
    if (x >= w || y >= h) {
        return;
    }
    let radius = params.dims.z;
    let flags = params.dims.w;
    let border = (flags >> 3u) & 3u;
    let taps = 2u * radius + 1u;
    let hi = i32(h);
    let yi = i32(y);
    let ri = i32(radius);
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < taps; k = k + 1u) {
        let sy = resolve_border(yi + i32(k) - ri, hi, border);
        acc = acc + fetch_v(x, sy, w) * mega_f32(k);
    }
    let sharpened = combine_pixel(src_rgba[y * w + x], acc, flags, radius);
    dst_rgba[gy * dst_w + gx] = run_mega_stages(sharpened, params.wg_offset.z, params.wg_offset.w);
}
"#
);

macro_rules! style_oklab_core_wgsl {
    () => {
        r#"
const STYLE_MAX_APPLY_LINEAR: f32 = 1024.0;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_nonneg_f32(x: f32) -> f32 {
    if (is_finite_f32(x) && x > 0.0) {
        return x;
    }
    return 0.0;
}

fn style_clamp_unit_rgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        min(sanitize_nonneg_f32(rgb.x), 1.0),
        min(sanitize_nonneg_f32(rgb.y), 1.0),
        min(sanitize_nonneg_f32(rgb.z), 1.0),
    );
}

fn style_clamp_apply_rgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        min(sanitize_nonneg_f32(rgb.x), STYLE_MAX_APPLY_LINEAR),
        min(sanitize_nonneg_f32(rgb.y), STYLE_MAX_APPLY_LINEAR),
        min(sanitize_nonneg_f32(rgb.z), STYLE_MAX_APPLY_LINEAR),
    );
}

fn style_fast_cbrt_nonneg(x: f32) -> f32 {
    if (!is_finite_f32(x) || x <= 0.0) {
        return 0.0;
    }
    if (x < 1.0e-12) {
        return pow(x, 1.0 / 3.0);
    }
    var y = bitcast<f32>(bitcast<u32>(x) / 3u + 0x2a517d3cu);
    y = (2.0 * y + x / (y * y)) * (1.0 / 3.0);
    y = (2.0 * y + x / (y * y)) * (1.0 / 3.0);
    return y;
}

fn style_linear_srgb_to_oklab(rgb: vec3<f32>) -> vec3<f32> {
    let r = sanitize_nonneg_f32(rgb.x);
    let g = sanitize_nonneg_f32(rgb.y);
    let b = sanitize_nonneg_f32(rgb.z);

    let l = 0.41222146 * r + 0.53633255 * g + 0.051445995 * b;
    let m = 0.2119035 * r + 0.6806995 * g + 0.10739696 * b;
    let s = 0.08830246 * r + 0.28171885 * g + 0.6299787 * b;

    let lc = style_fast_cbrt_nonneg(l);
    let mc = style_fast_cbrt_nonneg(m);
    let sc = style_fast_cbrt_nonneg(s);

    return vec3<f32>(
        0.21045426 * lc + 0.7936178 * mc - 0.004072047 * sc,
        1.9779985 * lc - 2.4285922 * mc + 0.4505937 * sc,
        0.025904037 * lc + 0.78277177 * mc - 0.80867577 * sc,
    );
}

fn style_oklab_to_linear_srgb(lab: vec3<f32>) -> vec3<f32> {
    if (!is_finite_f32(lab.x) || !is_finite_f32(lab.y) || !is_finite_f32(lab.z)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let lc = max(lab.x + 0.39633778 * lab.y + 0.21580376 * lab.z, 0.0);
    let mc = max(lab.x - 0.105561346 * lab.y - 0.06385417 * lab.z, 0.0);
    let sc = max(lab.x - 0.08948418 * lab.y - 1.2914855 * lab.z, 0.0);

    let l = lc * lc * lc;
    let m = mc * mc * mc;
    let s = sc * sc * sc;

    let r = 4.0767417 * l - 3.3077116 * m + 0.23096994 * s;
    let g = -1.268438 * l + 2.6097574 * m - 0.34131938 * s;
    let b = -0.0041960863 * l - 0.7034186 * m + 1.7076147 * s;
    return vec3<f32>(
        sanitize_nonneg_f32(r),
        sanitize_nonneg_f32(g),
        sanitize_nonneg_f32(b),
    );
}
"#
    };
}

/// Fused pointwise `StyleProfile` compute shader (`RgbaF32 -> RgbaF32`, `0 B`
/// `var<workgroup>`), executing any bitmask subset of Stage 2 (EV/WB/OKLab
/// tonal shaping/chroma + `C1` `HighlightCompression`), Stage 3a (global-coord
/// radial vignette), Stage 4 (monotonic 1D `ToneCurve1D` + optional 1D/3D
/// `CubeLut` sharing `cube_lut_core_wgsl!`), and Stage 6 (deterministic
/// luminance-keyed film grain via exact `vec2<u32>` `splitmix64` and `Q4.60`
/// fixed-point `inv_size` lattice coordinates).
///
/// Uses global tile coordinates `(origin_x + x, origin_y + y)` and full-frame
/// vignette geometry for `0.0` tile-boundary seams, and supports compact ROI
/// output (`params.roi`) on the final pass of a 2D-tiled graph.
pub const STYLE_POINTWISE_WGSL: &str = concat!(
    r#"
const STYLE_FLAG_STAGE2: u32 = 1u;
const STYLE_FLAG_VIGNETTE: u32 = 2u;
const STYLE_FLAG_STAGE4: u32 = 4u;
const STYLE_FLAG_GRAIN: u32 = 8u;
const STYLE_MAX_VIGNETTE_GAIN: f32 = 5.0;
const STYLE_SQRT_3: f32 = 1.7320508075688772;

struct StylePointwiseParams {
    // x = src_width, y = src_height, z = stage_mask, w = unused
    dims: vec4<u32>,
    // x = offset_x, y = offset_y, z = origin_x, w = origin_y
    wg_offset: vec4<u32>,
    // x = roi_x, y = roi_y, z = dst_width, w = dst_height
    roi: vec4<u32>,
    // x = vig_cx, y = vig_cy, z = vig_inv_half_diag, w = unused
    vig_geom: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: StylePointwiseParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> style_data: array<u32>;

var<private> style_lut_base: u32 = 0u;

fn sd_f32(off: u32) -> f32 {
    return bitcast<f32>(style_data[off]);
}

fn lut_f32(off: u32) -> f32 {
    return bitcast<f32>(style_data[style_lut_base + off]);
}
"#,
    style_oklab_core_wgsl!(),
    cube_lut_core_wgsl!(),
    r#"
fn style_shape_oklab_l(
    l_in: f32,
    black_lift: f32,
    shadow_lift: f32,
    highlight_protect: f32,
    contrast_delta: f32,
) -> f32 {
    let l = max(l_in, 0.0);
    let u = min(l, 1.0);
    let om = 1.0 - u;
    let w_black = om * om * om;
    let w_shadow = 9.481482 * u * om * om * om;
    var w_hl = 1.0;
    if (l <= 1.0) {
        w_hl = u * u * u * (1.0 - 0.5 * u) * 2.0;
    }
    let w_contrast = (u - 0.5) * 4.0 * u * om;
    let out = l + black_lift * w_black + shadow_lift * w_shadow
        - highlight_protect * w_hl + contrast_delta * w_contrast;
    return max(out, 0.0);
}

fn style_hc_scalar(x: f32, knee: f32, ceiling: f32, rolloff: f32) -> f32 {
    let v = sanitize_nonneg_f32(x);
    if (rolloff == 0.0 || v <= knee) {
        return v;
    }
    let head = ceiling - knee;
    if (head <= 1.0e-6) {
        return ceiling;
    }
    let u = (v - knee) / head;
    var frac = 1.0;
    if (abs(rolloff - 1.0) < 1.0e-6) {
        if (is_finite_f32(u) && u <= 1.0e8) {
            frac = u / (1.0 + u);
        }
    } else if (is_finite_f32(u) && u <= 1.0e6) {
        if (u > 1.0) {
            let iu = 1.0 / u;
            frac = 1.0 / pow(1.0 + pow(iu, rolloff), 1.0 / rolloff);
        } else {
            frac = u / pow(1.0 + pow(u, rolloff), 1.0 / rolloff);
        }
    }
    return min(knee + head * clamp(frac, 0.0, 1.0), ceiling);
}

fn style_apply_stage2(rgb_in: vec3<f32>) -> vec3<f32> {
    let src = style_clamp_apply_rgb(rgb_in);
    let gains = vec3<f32>(sd_f32(0u), sd_f32(1u), sd_f32(2u));
    let chroma_scale = sd_f32(3u);
    let scaled = vec3<f32>(
        select(0.0, src.x * gains.x, src.x > 0.0),
        select(0.0, src.y * gains.y, src.y > 0.0),
        select(0.0, src.z * gains.z, src.z > 0.0),
    );
    let lab = style_linear_srgb_to_oklab(scaled);
    let l_out = style_shape_oklab_l(lab.x, sd_f32(4u), sd_f32(5u), sd_f32(6u), sd_f32(7u));
    let ed = style_oklab_to_linear_srgb(vec3<f32>(l_out, lab.y * chroma_scale, lab.z * chroma_scale));

    let knee = sd_f32(8u);
    let ceiling = sd_f32(9u);
    let rolloff = sd_f32(10u);
    let cp = sd_f32(11u);
    if (rolloff == 0.0) {
        return ed;
    }
    let mx = max(ed.x, max(ed.y, ed.z));
    if (mx <= knee) {
        return ed;
    }
    let mx_c = style_hc_scalar(mx, knee, ceiling, rolloff);
    let scale = mx_c / mx;
    let om = 1.0 - cp;
    return vec3<f32>(
        min(om * style_hc_scalar(ed.x, knee, ceiling, rolloff) + cp * (ed.x * scale), ceiling),
        min(om * style_hc_scalar(ed.y, knee, ceiling, rolloff) + cp * (ed.y * scale), ceiling),
        min(om * style_hc_scalar(ed.z, knee, ceiling, rolloff) + cp * (ed.z * scale), ceiling),
    );
}

fn style_apply_vignette(rgb_in: vec3<f32>, global_x: u32, global_y: u32) -> vec3<f32> {
    let inv_hd = params.vig_geom.z;
    let dx = ((f32(global_x) + 0.5) - params.vig_geom.x) * inv_hd;
    let dy = ((f32(global_y) + 0.5) - params.vig_geom.y) * inv_hd;
    let r2 = dx * dx + dy * dy;
    let k2 = sd_f32(12u);
    let k4 = sd_f32(13u);
    let g_raw = 1.0 + r2 * (k2 + r2 * k4);
    var gain = 1.0;
    if (is_finite_f32(g_raw)) {
        gain = clamp(g_raw, 0.0, STYLE_MAX_VIGNETTE_GAIN);
    }
    let c = style_clamp_apply_rgb(rgb_in);
    return min(c * gain, vec3<f32>(STYLE_MAX_APPLY_LINEAR));
}

fn style_eval_tone_curve(x: f32, tc_off: u32, n: u32) -> f32 {
    var v = 0.0;
    if (is_finite_f32(x)) {
        v = clamp(x, 0.0, 1.0);
    }
    if (n < 2u) {
        return v;
    }
    if (v <= sd_f32(tc_off)) {
        return sd_f32(tc_off + 1u);
    }
    let last_off = tc_off + (n - 1u) * 2u;
    if (v >= sd_f32(last_off)) {
        return sd_f32(last_off + 1u);
    }
    var lo = 0u;
    var hi = n;
    while (lo < hi) {
        let mid = lo + ((hi - lo) >> 1u);
        if (sd_f32(tc_off + mid * 2u) <= v) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let idx = clamp(lo, 1u, n - 1u);
    let p0 = tc_off + (idx - 1u) * 2u;
    let x0 = sd_f32(p0);
    let y0 = sd_f32(p0 + 1u);
    let x1 = sd_f32(p0 + 2u);
    let y1 = sd_f32(p0 + 3u);
    let span = x1 - x0;
    if (span <= 0.0) {
        return y0;
    }
    let t = clamp((v - x0) / span, 0.0, 1.0);
    return y0 * (1.0 - t) + y1 * t;
}

fn style_encode_rgb(rgb: vec3<f32>, is_srgb: bool) -> vec3<f32> {
    if (!is_srgb) {
        return rgb;
    }
    return vec3<f32>(
        lut_linear_to_srgb_ch(rgb.x),
        lut_linear_to_srgb_ch(rgb.y),
        lut_linear_to_srgb_ch(rgb.z),
    );
}

fn style_decode_rgb(rgb: vec3<f32>, is_srgb: bool) -> vec3<f32> {
    if (!is_srgb) {
        return rgb;
    }
    return vec3<f32>(
        lut_srgb_to_linear_ch(rgb.x),
        lut_srgb_to_linear_ch(rgb.y),
        lut_srgb_to_linear_ch(rgb.z),
    );
}

fn style_apply_stage4(rgb_in: vec3<f32>) -> vec3<f32> {
    let clamped = style_clamp_unit_rgb(rgb_in);
    let tc_off = style_data[14u];
    let tc_len = style_data[15u];
    let tc_is_srgb = (style_data[16u] & 1u) != 0u;
    let lut_off = style_data[17u];
    let lut_size = style_data[18u];
    let lut_flags = style_data[19u];

    let enc = style_encode_rgb(clamped, tc_is_srgb);
    let tc = vec3<f32>(
        style_eval_tone_curve(enc.x, tc_off, tc_len),
        style_eval_tone_curve(enc.y, tc_off, tc_len),
        style_eval_tone_curve(enc.z, tc_off, tc_len),
    );
    if (lut_size == 0u) {
        return clamp(style_decode_rgb(tc, tc_is_srgb), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    style_lut_base = lut_off;
    let dmin = vec4<f32>(sd_f32(20u), sd_f32(21u), sd_f32(22u), sd_f32(23u));
    let dmax = vec3<f32>(sd_f32(24u), sd_f32(25u), sd_f32(26u));
    let lut_is_srgb = (lut_flags & 4u) != 0u;
    if (tc_is_srgb == lut_is_srgb && dmin.w == 1.0) {
        let mapped = eval_lut(tc, lut_size, lut_flags, dmin.xyz, dmax);
        return clamp(style_decode_rgb(mapped, lut_is_srgb), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let tc_lin = style_decode_rgb(tc, tc_is_srgb);
    let out = apply_cube_lut_px(vec4<f32>(tc_lin, 1.0), lut_size, lut_flags, dmin, dmax).xyz;
    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn u32_mul_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p = u32_mul_wide(a.x, b.x);
    return vec2<u32>(p.x, p.y + a.x * b.y + a.y * b.x);
}

fn u64_shr_lt32(a: vec2<u32>, s: u32) -> vec2<u32> {
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

fn u64_rotl17(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>((a.x << 17u) | (a.y >> 15u), (a.y << 17u) | (a.x >> 15u));
}

fn splitmix64_u2(x_in: vec2<u32>) -> vec2<u32> {
    var x = u64_add(x_in, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
    x = u64_mul(x ^ u64_shr_lt32(x, 30u), vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
    x = u64_mul(x ^ u64_shr_lt32(x, 27u), vec2<u32>(0x133111ebu, 0x94d049bbu));
    return x ^ u64_shr_lt32(x, 31u);
}

fn style_lattice_grain(ix: vec2<u32>, iy: vec2<u32>, ch_seed: vec2<u32>) -> f32 {
    let lhs = u64_add(ch_seed, u64_mul(ix, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u)));
    let rhs = splitmix64_u2(u64_add(iy, u64_rotl17(ch_seed)));
    let h = splitmix64_u2(lhs ^ rhs);
    let s0 = h.x & 0xffffu;
    let s1 = h.x >> 16u;
    let s2 = h.y & 0xffffu;
    let s3 = h.y >> 16u;
    let centered = i32(s0 + s1 + s2 + s3) - 131070;
    return (f32(centered) * (1.0 / 65536.0)) * STYLE_SQRT_3;
}

// Multiply global `coord` by Q4.60 `inv_size_q` -> (ix_lo, ix_hi, frac_28).
fn style_grain_coord(coord: u32, inv_q: vec2<u32>) -> vec3<u32> {
    let lo = u32_mul_wide(coord, inv_q.x);
    let hi = u32_mul_wide(coord, inv_q.y);
    let mid = u64_add(hi, vec2<u32>(lo.y, 0u));
    let ix_lo = (mid.y << 4u) | (mid.x >> 28u);
    let ix_hi = mid.y >> 28u;
    let frac28 = mid.x & 0x0fffffffu;
    return vec3<u32>(ix_lo, ix_hi, frac28);
}

fn style_sample_grain_2d(
    ix: vec2<u32>,
    iy: vec2<u32>,
    fx: f32,
    fy: f32,
    inv_norm: f32,
    size_is_one: bool,
    ch_seed: vec2<u32>,
) -> f32 {
    if (size_is_one) {
        return style_lattice_grain(ix, iy, ch_seed);
    }
    let one = vec2<u32>(1u, 0u);
    let ix1 = u64_add(ix, one);
    let iy1 = u64_add(iy, one);
    let wx0 = 1.0 - fx;
    let wy0 = 1.0 - fy;
    let g00 = style_lattice_grain(ix, iy, ch_seed);
    let g10 = style_lattice_grain(ix1, iy, ch_seed);
    let g01 = style_lattice_grain(ix, iy1, ch_seed);
    let g11 = style_lattice_grain(ix1, iy1, ch_seed);
    return (wx0 * wy0 * g00 + fx * wy0 * g10 + wx0 * fy * g01 + fx * fy * g11) * inv_norm;
}

fn style_apply_grain(rgb_in: vec3<f32>, global_x: u32, global_y: u32) -> vec3<f32> {
    let rgb = style_clamp_unit_rgb(rgb_in);
    let s = vec3<f32>(
        clamp(lut_linear_to_srgb_ch(rgb.x), 0.0, 1.0),
        clamp(lut_linear_to_srgb_ch(rgb.y), 0.0, 1.0),
        clamp(lut_linear_to_srgb_ch(rgb.z), 0.0, 1.0),
    );
    let y = clamp(0.2126 * s.x + 0.7152 * s.y + 0.0722 * s.z, 0.0, 1.0);
    let om = 1.0 - y;
    let env = (om * om) * sd_f32(28u) + (2.0 * y * om) * sd_f32(29u) + (y * y) * sd_f32(30u);
    let sigma = sd_f32(27u) * env;
    if (sigma <= 0.0) {
        return rgb;
    }
    let cw = sd_f32(31u);
    let lw = sd_f32(32u);
    let size_is_one = (style_data[35u] & 1u) != 0u;
    var ix = vec2<u32>(global_x, 0u);
    var iy = vec2<u32>(global_y, 0u);
    var fx = 0.0;
    var fy = 0.0;
    var inv_norm = 1.0;
    if (!size_is_one) {
        let inv_q = vec2<u32>(style_data[33u], style_data[34u]);
        let cx = style_grain_coord(global_x, inv_q);
        let cy = style_grain_coord(global_y, inv_q);
        ix = cx.xy;
        iy = cy.xy;
        fx = f32(cx.z) * (1.0 / 268435456.0);
        fy = f32(cy.z) * (1.0 / 268435456.0);
        let wx0 = 1.0 - fx;
        let wy0 = 1.0 - fy;
        inv_norm = 1.0 / sqrt((wx0 * wx0 + fx * fx) * (wy0 * wy0 + fy * fy));
    }
    let nl = style_sample_grain_2d(
        ix, iy, fx, fy, inv_norm, size_is_one, vec2<u32>(style_data[36u], style_data[37u])
    );
    var d = vec3<f32>(nl, nl, nl);
    if (cw != 0.0) {
        let nr = style_sample_grain_2d(
            ix, iy, fx, fy, inv_norm, size_is_one, vec2<u32>(style_data[38u], style_data[39u])
        );
        let ng = style_sample_grain_2d(
            ix, iy, fx, fy, inv_norm, size_is_one, vec2<u32>(style_data[40u], style_data[41u])
        );
        let nb = style_sample_grain_2d(
            ix, iy, fx, fy, inv_norm, size_is_one, vec2<u32>(style_data[42u], style_data[43u])
        );
        d = vec3<f32>(lw * nl + cw * nr, lw * nl + cw * ng, lw * nl + cw * nb);
    }
    return vec3<f32>(
        lut_srgb_to_linear_ch(clamp(s.x + sigma * d.x, 0.0, 1.0)),
        lut_srgb_to_linear_ch(clamp(s.y + sigma * d.y, 0.0, 1.0)),
        lut_srgb_to_linear_ch(clamp(s.z + sigma * d.z, 0.0, 1.0)),
    );
}

@compute @workgroup_size(16, 16, 1)
fn style_pointwise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gx = gid.x + params.wg_offset.x;
    let gy = gid.y + params.wg_offset.y;
    let dst_w = params.roi.z;
    let dst_h = params.roi.w;
    if (gx >= dst_w || gy >= dst_h) {
        return;
    }
    let x = params.roi.x + gx;
    let y = params.roi.y + gy;
    let w = params.dims.x;
    if (x >= w || y >= params.dims.y) {
        return;
    }
    let px = src_rgba[y * w + x];
    var rgb = px.xyz;
    let mask = params.dims.z;
    let global_x = params.wg_offset.z + x;
    let global_y = params.wg_offset.w + y;
    if ((mask & STYLE_FLAG_STAGE2) != 0u) {
        rgb = style_apply_stage2(rgb);
    }
    if ((mask & STYLE_FLAG_VIGNETTE) != 0u) {
        rgb = style_apply_vignette(rgb, global_x, global_y);
    }
    if ((mask & STYLE_FLAG_STAGE4) != 0u) {
        rgb = style_apply_stage4(rgb);
    }
    if ((mask & STYLE_FLAG_GRAIN) != 0u) {
        rgb = style_apply_grain(rgb, global_x, global_y);
    }
    dst_rgba[gy * dst_w + gx] = vec4<f32>(rgb, px.w);
}
"#
);

/// Separable spatial `StyleProfile` compute shader (`0 B` `var<workgroup>`,
/// specialized to `horiz_workgroup_2d` for horizontal blurs and `workgroup_2d`
/// for prep/vertical-apply passes), matching `libimg_ops::color_match` Stages
/// 3b (2-pass dual-radius bloom + tinted halation), 5a (5-pass OKLab-L Gaussian
/// self-guided Clarity), and 5b (3-pass OKLab-L thresholded Sharpen/soften)
/// with `BorderMode::Clamp` and compact ROI output on final apply passes.
pub const STYLE_SPATIAL_WGSL: &str = concat!(
    r#"
const STYLE_SP_HALATION_H: u32 = 0u;
const STYLE_SP_HALATION_V_APPLY: u32 = 1u;
const STYLE_SP_OKLAB_L_PREP: u32 = 2u;
const STYLE_SP_BLUR_H_XY: u32 = 3u;
const STYLE_SP_CLARITY_V_AB: u32 = 4u;
const STYLE_SP_CLARITY_V_APPLY: u32 = 5u;
const STYLE_SP_SHARPEN_V_APPLY: u32 = 6u;

struct StyleSpatialParams {
    // x = src_width, y = src_height, z = mode, w = flags
    dims: vec4<u32>,
    // x = offset_x, y = offset_y, z = 0, w = 0
    wg_offset: vec4<u32>,
    // x = roi_x, y = roi_y, z = dst_width, w = dst_height
    roi: vec4<u32>,
    // x = off_a, y = rad_a, z = off_b, w = rad_b
    kern: vec4<u32>,
    // mode-specific scalar coefficients
    coeffs: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: StyleSpatialParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux_rgba: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> style_data: array<u32>;

fn sw_f32(off: u32) -> f32 {
    return bitcast<f32>(style_data[off]);
}
"#,
    style_oklab_core_wgsl!(),
    r#"
fn style_highlight_excess(rgb: vec3<f32>, threshold: f32) -> vec4<f32> {
    let c = style_clamp_apply_rgb(rgb);
    let peak = max(c.x, max(c.y, c.z));
    if (peak > threshold) {
        let ex = peak - threshold;
        let s = ex / peak;
        return vec4<f32>(c.x * s, c.y * s, c.z * s, ex);
    }
    return vec4<f32>(0.0);
}

// Opaque rounding barrier (`params.wg_offset.z` is always `0u` in `style_spatial`)
// preventing SPIR-V/NIR reassociation and Metal default fast-math from folding
// the Dekker error-free square below.
fn style_ds_pin(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) | params.wg_offset.z);
}

// Cancellation-free `m1 - m0 * m0` via an overflow-free, pinned 12+12-bit
// mantissa split, matching `f64::from(m1) - f64::from(m0) * f64::from(m0)`
// even under shader-compiler fast-math reassociation.
fn style_sub_sq_nonneg(m1: f32, m0: f32) -> f32 {
    let p = style_ds_pin(m0 * m0);
    if ((bitcast<u32>(p) & 0x7f800000u) == 0x7f800000u) {
        return max(m1 - p, 0.0);
    }
    let hi = bitcast<f32>((bitcast<u32>(m0) & 0xfffff000u) | params.wg_offset.z);
    let lo = style_ds_pin(m0 - hi);
    let hl = style_ds_pin(hi * lo);
    let t0 = style_ds_pin(style_ds_pin(hi * hi) - p);
    let t1 = style_ds_pin(t0 + hl);
    let t2 = style_ds_pin(t1 + hl);
    let err = style_ds_pin(t2 + style_ds_pin(lo * lo));
    return max(style_ds_pin(style_ds_pin(m1 - p) - err), 0.0);
}

@compute @workgroup_size(16, 16, 1)
fn style_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gx = gid.x + params.wg_offset.x;
    let gy = gid.y + params.wg_offset.y;
    let dst_w = params.roi.z;
    let dst_h = params.roi.w;
    if (gx >= dst_w || gy >= dst_h) {
        return;
    }
    let x = params.roi.x + gx;
    let y = params.roi.y + gy;
    let w = params.dims.x;
    let h = params.dims.y;
    if (x >= w || y >= h) {
        return;
    }
    let mode = params.dims.z;
    let flags = params.dims.w;
    let xi = i32(x);
    let yi = i32(y);
    let max_x = i32(w - 1u);
    let max_y = i32(h - 1u);
    let out_idx = gy * dst_w + gx;

    if (mode == STYLE_SP_HALATION_H) {
        let thresh = params.coeffs.x;
        let bloom_on = (flags & 1u) != 0u;
        let hal_on = (flags & 2u) != 0u;
        let is_shared = (flags & 4u) != 0u;
        let off_a = params.kern.x;
        let ra = i32(params.kern.y);
        let off_b = params.kern.z;
        let rb = i32(params.kern.w);
        let row = y * w;
        if (is_shared) {
            var acc = vec4<f32>(0.0);
            for (var d = -ra; d <= ra; d = d + 1) {
                let sx = u32(clamp(xi + d, 0, max_x));
                let ex = style_highlight_excess(src_rgba[row + sx].xyz, thresh);
                acc = acc + ex * sw_f32(off_a + u32(d + ra));
            }
            dst_rgba[out_idx] = acc;
            return;
        }
        let rmax = max(select(0, ra, bloom_on), select(0, rb, hal_on));
        var b_acc = vec3<f32>(0.0);
        var h_acc = 0.0;
        for (var d = -rmax; d <= rmax; d = d + 1) {
            let sx = u32(clamp(xi + d, 0, max_x));
            let ex = style_highlight_excess(src_rgba[row + sx].xyz, thresh);
            if (bloom_on && d >= -ra && d <= ra) {
                b_acc = b_acc + ex.xyz * sw_f32(off_a + u32(d + ra));
            }
            if (hal_on && d >= -rb && d <= rb) {
                h_acc = h_acc + ex.w * sw_f32(off_b + u32(d + rb));
            }
        }
        dst_rgba[out_idx] = vec4<f32>(b_acc, h_acc);
        return;
    }

    if (mode == STYLE_SP_HALATION_V_APPLY) {
        let bloom_on = (flags & 1u) != 0u;
        let hal_on = (flags & 2u) != 0u;
        let is_shared = (flags & 4u) != 0u;
        let off_a = params.kern.x;
        let ra = i32(params.kern.y);
        let off_b = params.kern.z;
        let rb = i32(params.kern.w);
        var b_acc = vec3<f32>(0.0);
        var h_acc = 0.0;
        if (is_shared) {
            var acc = vec4<f32>(0.0);
            for (var d = -ra; d <= ra; d = d + 1) {
                let sy = u32(clamp(yi + d, 0, max_y));
                acc = acc + aux_rgba[sy * w + x] * sw_f32(off_a + u32(d + ra));
            }
            b_acc = acc.xyz;
            h_acc = acc.w;
        } else {
            let rmax = max(select(0, ra, bloom_on), select(0, rb, hal_on));
            for (var d = -rmax; d <= rmax; d = d + 1) {
                let sy = u32(clamp(yi + d, 0, max_y));
                let hv = aux_rgba[sy * w + x];
                if (bloom_on && d >= -ra && d <= ra) {
                    b_acc = b_acc + hv.xyz * sw_f32(off_a + u32(d + ra));
                }
                if (hal_on && d >= -rb && d <= rb) {
                    h_acc = h_acc + hv.w * sw_f32(off_b + u32(d + rb));
                }
            }
        }
        let orig = src_rgba[y * w + x];
        var rgb = style_clamp_apply_rgb(orig.xyz);
        if (bloom_on) {
            rgb = rgb + params.coeffs.x * b_acc;
        }
        if (hal_on && h_acc > 0.0) {
            rgb = rgb + h_acc * params.coeffs.yzw;
        }
        dst_rgba[out_idx] = vec4<f32>(
            clamp(rgb, vec3<f32>(0.0), vec3<f32>(STYLE_MAX_APPLY_LINEAR)),
            orig.w,
        );
        return;
    }

    if (mode == STYLE_SP_OKLAB_L_PREP) {
        let l = clamp(style_linear_srgb_to_oklab(style_clamp_unit_rgb(src_rgba[y * w + x].xyz)).x, 0.0, 1.0);
        dst_rgba[out_idx] = vec4<f32>(l, l * l, 0.0, 0.0);
        return;
    }

    let off_a = params.kern.x;
    let ra = i32(params.kern.y);

    if (mode == STYLE_SP_BLUR_H_XY) {
        let row = y * w;
        if ((flags & 1u) != 0u) {
            var acc_x = 0.0;
            for (var d = -ra; d <= ra; d = d + 1) {
                let sx = u32(clamp(xi + d, 0, max_x));
                acc_x = acc_x + src_rgba[row + sx].x * sw_f32(off_a + u32(d + ra));
            }
            dst_rgba[out_idx] = vec4<f32>(acc_x, 0.0, 0.0, 0.0);
        } else {
            var acc = vec2<f32>(0.0, 0.0);
            for (var d = -ra; d <= ra; d = d + 1) {
                let sx = u32(clamp(xi + d, 0, max_x));
                acc = acc + src_rgba[row + sx].xy * sw_f32(off_a + u32(d + ra));
            }
            dst_rgba[out_idx] = vec4<f32>(acc, 0.0, 0.0);
        }
        return;
    }

    if (mode == STYLE_SP_CLARITY_V_AB) {
        var acc = vec2<f32>(0.0, 0.0);
        for (var d = -ra; d <= ra; d = d + 1) {
            let sy = u32(clamp(yi + d, 0, max_y));
            acc = acc + aux_rgba[sy * w + x].xy * sw_f32(off_a + u32(d + ra));
        }
        let mean_l = acc.x;
        let var_l = style_sub_sq_nonneg(acc.y, mean_l);
        let eps = params.coeffs.x;
        let denom = var_l + eps;
        let a = select(0.0, var_l / denom, denom > 0.0);
        let b = (1.0 - a) * mean_l;
        dst_rgba[out_idx] = vec4<f32>(a, b, 0.0, 0.0);
        return;
    }

    if (mode == STYLE_SP_CLARITY_V_APPLY) {
        var ab = vec2<f32>(0.0, 0.0);
        for (var d = -ra; d <= ra; d = d + 1) {
            let sy = u32(clamp(yi + d, 0, max_y));
            ab = ab + aux_rgba[sy * w + x].xy * sw_f32(off_a + u32(d + ra));
        }
        let orig = src_rgba[y * w + x];
        let rgb = style_clamp_unit_rgb(orig.xyz);
        let lab = style_linear_srgb_to_oklab(rgb);
        let l = clamp(lab.x, 0.0, 1.0);
        let base = clamp(ab.x * l + ab.y, 0.0, 1.0);
        let detail = l - base;
        if (abs(detail) > 1.0e-7) {
            let l_new = clamp(l + params.coeffs.x * detail, 0.0, 1.0);
            let out = style_oklab_to_linear_srgb(vec3<f32>(l_new, lab.y, lab.z));
            dst_rgba[out_idx] = vec4<f32>(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), orig.w);
        } else {
            dst_rgba[out_idx] = vec4<f32>(rgb, orig.w);
        }
        return;
    }

    // STYLE_SP_SHARPEN_V_APPLY
    var blur = 0.0;
    for (var d = -ra; d <= ra; d = d + 1) {
        let sy = u32(clamp(yi + d, 0, max_y));
        blur = blur + aux_rgba[sy * w + x].x * sw_f32(off_a + u32(d + ra));
    }
    let orig = src_rgba[y * w + x];
    let rgb = style_clamp_unit_rgb(orig.xyz);
    let lab = style_linear_srgb_to_oklab(rgb);
    let l = clamp(lab.x, 0.0, 1.0);
    let diff = l - blur;
    let ad = abs(diff);
    let thresh = params.coeffs.y;
    if (ad > thresh && ad > 1.0e-7) {
        let sgn = select(-1.0, 1.0, diff >= 0.0);
        let delta = sgn * (ad - thresh) * params.coeffs.x;
        let l_new = clamp(l + delta, 0.0, 1.0);
        let out = style_oklab_to_linear_srgb(vec3<f32>(l_new, lab.y, lab.z));
        dst_rgba[out_idx] = vec4<f32>(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), orig.w);
    } else {
        dst_rgba[out_idx] = vec4<f32>(rgb, orig.w);
    }
}
"#
);

/// Single-pass editorial geometry, perspective, radial distortion, and crop
/// compute shader (`RgbaF32 -> RgbaF32`, `0 B` `var<workgroup>`), matching
/// `libimg_ops::apply_geometry_plan_rgba_f32_into`.
///
/// Evaluates the composed `3×3` inverse homography and Brown-Conrady `k1`/`k2`
/// radial distortion in double-single (`vec2<f32>` `(hi, lo)`) arithmetic for
/// sub-`1e-6` coordinate parity against CPU `f64` under strict IEEE-754 (falling
/// back gracefully to `f32` if a driver reassociates under fast-math), supports
/// `Bilinear` / `Bicubic` (Catmull-Rom) / `Lanczos3` and `BorderMode::{Zero,
/// Clamp, Reflect}` (with in-domain tap clamping under `Zero` to avoid edge
/// fringes), and copies in-bounds identity-warp crops verbatim.
pub const GEOMETRY_WARP_WGSL: &str = r#"
const GEOM_PI: f32 = 3.141592653589793;
const GEOM_MIN_W: f32 = 1.0e-6;
const GEOM_FLAG_IDENTITY_COPY: u32 = 1u;
const GEOM_FLAG_IS_IDENTITY: u32 = 2u;
const GEOM_FLAG_HAS_DISTORTION: u32 = 4u;
const GEOM_FLAG_HAS_MAX_R2: u32 = 8u;

struct GeometryWarpUniform {
    // x = src_w, y = src_h, z = dst_w, w = dst_h
    dims: vec4<u32>,
    // x = offset_x, y = offset_y, z = rect_x, w = rect_y
    wg_offset: vec4<u32>,
    // x = filter (0=Bilinear, 1=Bicubic, 2=Lanczos3),
    // y = border (0=Zero, 1=Clamp, 2=Reflect), z = flags, w = 0
    cfg: vec4<u32>,
    // xyz = inv_homography row i (hi), w = (k1_hi, k2_hi, inv_r_norm_sq_hi)
    m_hi_0: vec4<f32>,
    m_hi_1: vec4<f32>,
    m_hi_2: vec4<f32>,
    // xyz = inv_homography row i (lo), w = (k1_lo, k2_lo, inv_r_norm_sq_lo)
    m_lo_0: vec4<f32>,
    m_lo_1: vec4<f32>,
    m_lo_2: vec4<f32>,
    // x = dist_cx, y = dist_cy, z = max_r2, w = 0
    dist_hi: vec4<f32>,
    dist_lo: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: GeometryWarpUniform;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;

fn g_is_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn g_finite_or_zero(x: f32) -> f32 {
    return select(0.0, x, g_is_finite(x));
}

fn g_clamp_finite(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        return x;
    }
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0.0;
    }
    if ((bits & 0x80000000u) == 0u) {
        return bitcast<f32>(0x7f7fffffu);
    }
    return bitcast<f32>(0xff7fffffu);
}

// Opaque rounding barrier (`params.cfg.w` is always `0u`) preventing GPU shader
// compilers (SPIR-V/NIR algebraic reassociation and Metal default fast-math,
// where WGSL cannot emit `NoContraction`) from folding Knuth/Dekker error-free
// transforms such as `(a + b) - a -> b` or contracting `a_hi * b_hi - p`.
fn ds_pin(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) | params.cfg.w);
}

fn ds_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = ds_pin(a + b);
    if (!g_is_finite(s)) {
        return vec2<f32>(s, 0.0);
    }
    let v = ds_pin(s - a);
    let e = ds_pin(ds_pin(a - ds_pin(s - v)) + ds_pin(b - v));
    return vec2<f32>(s, e);
}

fn ds_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = ds_pin(a + b);
    if (!g_is_finite(s)) {
        return vec2<f32>(s, 0.0);
    }
    return vec2<f32>(s, ds_pin(b - ds_pin(s - a)));
}

fn ds_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = ds_two_sum(a.x, b.x);
    if (!g_is_finite(s.x)) {
        return s;
    }
    let t = ds_two_sum(a.y, b.y);
    let c = ds_quick_two_sum(s.x, ds_pin(s.y + t.x));
    return ds_quick_two_sum(c.x, ds_pin(c.y + t.y));
}

fn ds_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return ds_add(a, vec2<f32>(-b.x, -b.y));
}

fn ds_two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = ds_pin(a * b);
    if (!g_is_finite(p)) {
        return vec2<f32>(p, 0.0);
    }
    // Exact 12+12-bit mantissa split via bitmask (overflow-free, no Veltkamp
    // `4097 * a` cancellation).
    let a_hi = bitcast<f32>((bitcast<u32>(a) & 0xfffff000u) | params.cfg.w);
    let a_lo = ds_pin(a - a_hi);
    let b_hi = bitcast<f32>((bitcast<u32>(b) & 0xfffff000u) | params.cfg.w);
    let b_lo = ds_pin(b - b_hi);
    let t0 = ds_pin(ds_pin(a_hi * b_hi) - p);
    let t1 = ds_pin(t0 + ds_pin(a_hi * b_lo));
    let t2 = ds_pin(t1 + ds_pin(a_lo * b_hi));
    let err = ds_pin(t2 + ds_pin(a_lo * b_lo));
    return vec2<f32>(p, err);
}

fn ds_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = ds_two_prod(a.x, b.x);
    if (!g_is_finite(p.x)) {
        return p;
    }
    let e = ds_pin(p.y + ds_pin(ds_pin(a.x * b.y) + ds_pin(a.y * b.x)));
    return ds_quick_two_sum(p.x, e);
}

fn ds_mul_f(a: vec2<f32>, b: f32) -> vec2<f32> {
    let p = ds_two_prod(a.x, b);
    if (!g_is_finite(p.x)) {
        return p;
    }
    return ds_quick_two_sum(p.x, ds_pin(p.y + ds_pin(a.y * b)));
}

fn ds_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = ds_pin(a.x / b.x);
    if (!g_is_finite(q1)) {
        return vec2<f32>(q1, 0.0);
    }
    let r = ds_sub(a, ds_mul_f(b, q1));
    let q2 = ds_pin(r.x / b.x);
    if (!g_is_finite(q2)) {
        return vec2<f32>(q1, 0.0);
    }
    return ds_quick_two_sum(q1, q2);
}

fn ds_lt(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

fn ds_gt(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x > b.x || (a.x == b.x && a.y > b.y);
}

fn ds_from_u32_plus_half(v: u32) -> vec2<f32> {
    let hi_bits = v & 0xffff0000u;
    let lo_bits = v & 0x0000ffffu;
    return ds_two_sum(f32(hi_bits), f32(lo_bits) + 0.5);
}

fn ds_dot_row(r_hi: vec4<f32>, r_lo: vec4<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec2<f32> {
    let t0 = ds_mul(vec2<f32>(r_hi.x, r_lo.x), dx);
    let t1 = ds_mul(vec2<f32>(r_hi.y, r_lo.y), dy);
    let t2 = vec2<f32>(r_hi.z, r_lo.z);
    return ds_add(ds_add(t0, t1), t2);
}

fn g_resolve_border(pos: i32, len: u32, mode: u32) -> u32 {
    if (len <= 1u) {
        return 0u;
    }
    if (pos >= 0 && u32(pos) < len) {
        return u32(pos);
    }
    if (mode != 2u) {
        // Clamp (and Zero uses Clamp for in-domain outer filter taps).
        return select(len - 1u, 0u, pos < 0);
    }
    // Reflect: period = 2 * (len - 1).
    let two_p = (len - 1u) * 2u;
    var idx = 0u;
    if (pos >= 0) {
        idx = u32(pos) % two_p;
    } else {
        let mag = u32(-(pos + 1)) + 1u;
        let rem = mag % two_p;
        idx = select(two_p - rem, 0u, rem == 0u);
    }
    if (idx >= len) {
        idx = two_p - idx;
    }
    return idx;
}

fn g_catmull_rom(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1.0) {
        return (1.5 * ax - 2.5) * ax * ax + 1.0;
    }
    if (ax < 2.0) {
        return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
    }
    return 0.0;
}

fn g_sinc(x: f32) -> f32 {
    let ax = abs(x);
    let px = GEOM_PI * x;
    if (ax < 1.0e-4) {
        return 1.0 - (px * px) * (1.0 / 6.0);
    }
    return sin(px) / px;
}

fn g_lanczos3(x: f32) -> f32 {
    if (abs(x) < 3.0) {
        return g_sinc(x) * g_sinc(x * (1.0 / 3.0));
    }
    return 0.0;
}

struct GeomTaps {
    count: u32,
    idx: array<u32, 6>,
    wt: array<f32, 6>,
}

fn g_build_taps(coord_in: vec2<f32>, len: u32, flt: u32, tap_border: u32) -> GeomTaps {
    var out: GeomTaps;
    out.count = 0u;
    out.idx = array<u32, 6>(0u, 0u, 0u, 0u, 0u, 0u);
    out.wt = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    var c = coord_in;
    if (len <= 1u || !g_is_finite(c.x)) {
        c = vec2<f32>(0.0, 0.0);
    } else if (tap_border != 2u) {
        let lo = vec2<f32>(-4.0, 0.0);
        let hi = vec2<f32>(f32(len) + 3.0, 0.0);
        if (ds_lt(c, lo)) {
            c = lo;
        } else if (ds_gt(c, hi)) {
            c = hi;
        }
    } else if (abs(c.x) > 8388608.0) {
        let period = vec2<f32>(2.0 * f32(len - 1u), 0.0);
        let q1 = floor(ds_pin(c.x / period.x));
        var wrapped = ds_sub(c, ds_mul_f(period, q1));
        if (g_is_finite(wrapped.x)) {
            let q2 = floor(ds_pin(wrapped.x / period.x));
            wrapped = ds_sub(wrapped, ds_mul_f(period, q2));
        }
        if (ds_lt(wrapped, vec2<f32>(0.0, 0.0))) {
            wrapped = ds_add(wrapped, period);
        } else if (!ds_lt(wrapped, period)) {
            wrapped = ds_sub(wrapped, period);
        }
        if (g_is_finite(wrapped.x)) {
            c = wrapped;
        } else {
            c = vec2<f32>(0.0, 0.0);
        }
    }

    let bf = floor(c.x);
    let cy = select(0.0, c.y, g_is_finite(c.y));
    let f = ds_pin(ds_pin(c.x - bf) + cy);
    let fi = floor(f);
    let base = i32(clamp(bf, -1073741824.0, 1073741824.0))
        + i32(clamp(fi, -1048576.0, 1048576.0));
    let frac = clamp(ds_pin(f - fi), 0.0, 1.0);

    var count = 2u;
    var start_off = 0;
    if (flt == 0u) {
        out.wt[0] = 1.0 - frac;
        out.wt[1] = frac;
    } else if (flt == 1u) {
        count = 4u;
        start_off = -1;
        for (var k = 0u; k < 4u; k = k + 1u) {
            out.wt[k] = g_catmull_rom(frac - f32(i32(k) - 1));
        }
    } else {
        count = 6u;
        start_off = -2;
        for (var k = 0u; k < 6u; k = k + 1u) {
            out.wt[k] = g_lanczos3(frac - f32(i32(k) - 2));
        }
    }

    var sum = 0.0;
    for (var k = 0u; k < count; k = k + 1u) {
        out.idx[k] = g_resolve_border(base + start_off + i32(k), len, tap_border);
        sum = sum + out.wt[k];
    }
    if (g_is_finite(sum) && abs(sum) > 1.0e-12) {
        let inv = 1.0 / sum;
        for (var k = 0u; k < count; k = k + 1u) {
            out.wt[k] = out.wt[k] * inv;
        }
        out.count = count;
    } else {
        out.wt[0] = 1.0;
        out.idx[0] = g_resolve_border(base, len, tap_border);
        out.count = 1u;
    }
    return out;
}

@compute @workgroup_size(16, 16, 1)
fn geometry_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x + params.wg_offset.x;
    let oy = gid.y + params.wg_offset.y;
    let dst_w = params.dims.z;
    let dst_h = params.dims.w;
    if (ox >= dst_w || oy >= dst_h) {
        return;
    }
    let sw = params.dims.x;
    let sh = params.dims.y;
    let out_idx = oy * dst_w + ox;
    if (sw == 0u || sh == 0u) {
        dst_rgba[out_idx] = vec4<f32>(0.0);
        return;
    }
    let cx = params.wg_offset.z + ox;
    let cy = params.wg_offset.w + oy;
    let flags = params.cfg.z;

    if ((flags & GEOM_FLAG_IDENTITY_COPY) != 0u) {
        dst_rgba[out_idx] = src_rgba[cy * sw + cx];
        return;
    }

    let dx = ds_from_u32_plus_half(cx);
    let dy = ds_from_u32_plus_half(cy);
    var ux = dx;
    var uy = dy;
    if ((flags & GEOM_FLAG_IS_IDENTITY) == 0u) {
        let vx = ds_dot_row(params.m_hi_0, params.m_lo_0, dx, dy);
        let vy = ds_dot_row(params.m_hi_1, params.m_lo_1, dx, dy);
        let vw = ds_dot_row(params.m_hi_2, params.m_lo_2, dx, dy);
        if (!g_is_finite(vw.x) || !ds_gt(vw, vec2<f32>(GEOM_MIN_W, 0.0))) {
            dst_rgba[out_idx] = vec4<f32>(0.0);
            return;
        }
        ux = ds_div(vx, vw);
        uy = ds_div(vy, vw);
        if (!g_is_finite(ux.x) || !g_is_finite(uy.x)) {
            dst_rgba[out_idx] = vec4<f32>(0.0);
            return;
        }
    }

    var px = ux;
    var py = uy;
    if ((flags & GEOM_FLAG_HAS_DISTORTION) != 0u) {
        let dcx = vec2<f32>(params.dist_hi.x, params.dist_lo.x);
        let dcy = vec2<f32>(params.dist_hi.y, params.dist_lo.y);
        let rx = ds_sub(ux, dcx);
        let ry = ds_sub(uy, dcy);
        let inv_rn2 = vec2<f32>(params.m_hi_2.w, params.m_lo_2.w);
        let r2 = ds_mul(ds_add(ds_mul(rx, rx), ds_mul(ry, ry)), inv_rn2);
        if (!g_is_finite(r2.x)) {
            dst_rgba[out_idx] = vec4<f32>(0.0);
            return;
        }
        if ((flags & GEOM_FLAG_HAS_MAX_R2) != 0u) {
            let max_r2 = vec2<f32>(params.dist_hi.z, params.dist_lo.z);
            if (!ds_lt(r2, max_r2)) {
                dst_rgba[out_idx] = vec4<f32>(0.0);
                return;
            }
        }
        let k1 = vec2<f32>(params.m_hi_0.w, params.m_lo_0.w);
        let k2 = vec2<f32>(params.m_hi_1.w, params.m_lo_1.w);
        let rad = ds_add(vec2<f32>(1.0, 0.0), ds_mul(r2, ds_add(k1, ds_mul(r2, k2))));
        if (!g_is_finite(rad.x) || !ds_gt(rad, vec2<f32>(0.0, 0.0))) {
            dst_rgba[out_idx] = vec4<f32>(0.0);
            return;
        }
        px = ds_add(dcx, ds_mul(rx, rad));
        py = ds_add(dcy, ds_mul(ry, rad));
        if (!g_is_finite(px.x) || !g_is_finite(py.x)) {
            dst_rgba[out_idx] = vec4<f32>(0.0);
            return;
        }
    }

    let half_ds = vec2<f32>(0.5, 0.0);
    let sx = ds_sub(px, half_ds);
    let sy = ds_sub(py, half_ds);
    if (!g_is_finite(sx.x) || !g_is_finite(sy.x)) {
        dst_rgba[out_idx] = vec4<f32>(0.0);
        return;
    }

    let border = params.cfg.y;
    var tap_border = border;
    if (border == 0u) {
        let zero = vec2<f32>(0.0, 0.0);
        let max_x = ds_two_sum(f32((sw - 1u) & 0xffff0000u), f32((sw - 1u) & 0x0000ffffu));
        let max_y = ds_two_sum(f32((sh - 1u) & 0xffff0000u), f32((sh - 1u) & 0x0000ffffu));
        if (ds_lt(sx, zero) || ds_lt(sy, zero) || ds_gt(sx, max_x) || ds_gt(sy, max_y)) {
            dst_rgba[out_idx] = vec4<f32>(0.0);
            return;
        }
        tap_border = 1u;
    }

    let flt = params.cfg.x;
    var tx = g_build_taps(sx, sw, flt, tap_border);
    var ty = g_build_taps(sy, sh, flt, tap_border);

    var acc = vec4<f32>(0.0);
    for (var j = 0u; j < ty.count; j = j + 1u) {
        let wy = ty.wt[j];
        if (wy == 0.0) {
            continue;
        }
        let row = ty.idx[j] * sw;
        var r_acc = vec4<f32>(0.0);
        for (var i = 0u; i < tx.count; i = i + 1u) {
            let wx = tx.wt[i];
            if (wx == 0.0) {
                continue;
            }
            let p = src_rgba[row + tx.idx[i]];
            r_acc = r_acc + wx * vec4<f32>(
                g_finite_or_zero(p.x),
                g_finite_or_zero(p.y),
                g_finite_or_zero(p.z),
                g_finite_or_zero(p.w),
            );
        }
        acc = acc + wy * r_acc;
    }

    let a_out = select(0.0, clamp(acc.w, 0.0, 1.0), g_is_finite(acc.w));
    dst_rgba[out_idx] = vec4<f32>(
        g_clamp_finite(acc.x),
        g_clamp_finite(acc.y),
        g_clamp_finite(acc.z),
        a_out,
    );
}
"#;

/// GPU-resident display/swapchain packing compute shader (`0 B` `var<workgroup>`),
/// converting linear sRGB `RgbaF32` storage pixels into a 256-byte-row-aligned
/// `Bgra8UnormSrgb` (4 B/px, IEC 61966-2-1 sRGB OETF) or `Rgba16Float` (8 B/px,
/// extended-range linear HDR/EDR via exact IEEE-754 RTNE `d_f32_to_f16_bits`) staging buffer ready for
/// zero-readback `copy_buffer_to_texture` (requiring zero optional WebGPU
/// storage-texture features, since `Bgra8UnormSrgb` is not storage-writeable).
///
/// Supports optional linear sRGB (D65) -> Display P3 (SMPTE EG 432-1, D65)
/// gamut conversion, linear-light alpha premultiplication, and finite `f16`
/// HDR headroom clamping.
pub const DISPLAY_EXPORT_WGSL: &str = r#"
const DISP_FLAG_RGBA16F: u32 = 1u;
const DISP_FLAG_DISPLAY_P3: u32 = 2u;
const DISP_FLAG_PREMULTIPLY: u32 = 4u;
const DISP_FLAG_HAS_MAX_HDR: u32 = 8u;
const DISP_F16_MAX: f32 = 65504.0;

struct DisplayExportParams {
    // x = width, y = height, z = words_per_row (multiple of 64), w = flags
    dims: vec4<u32>,
    // x = offset_x, y = offset_y, z = 0, w = 0
    wg_offset: vec4<u32>,
    // x = max_hdr_value, yzw = unused
    opts: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: DisplayExportParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_words: array<u32>;

fn d_finite_or_zero(x: f32) -> f32 {
    let ok = (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
    return select(0.0, x, ok);
}

fn d_linear_to_srgb_u8(x: f32) -> u32 {
    let c = clamp(x, 0.0, 1.0);
    var s = 0.0;
    if (c <= 0.0031308) {
        s = c * 12.92;
    } else {
        s = min(1.055 * pow(c, 1.0 / 2.4) - 0.055, 1.0);
    }
    return u32(clamp(floor(s * 255.0 + 0.5), 0.0, 255.0));
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (finite inputs
// saturated to +-65504.0), avoiding optional SHADER_FLOAT16_IN_FLOAT32 so
// `display_export` validates under `Capabilities::empty()`.
fn d_f32_to_f16_bits(x: f32) -> u32 {
    let bits = bitcast<u32>(x);
    let sign = (bits >> 16u) & 0x8000u;
    let abs_b = bits & 0x7fffffffu;
    if (abs_b >= 0x477fe000u) {
        return sign | 0x7bffu;
    }
    let exp = abs_b >> 23u;
    let mant = abs_b & 0x007fffffu;
    if (exp >= 113u) {
        let h_exp = exp - 112u;
        let round_bit = (mant >> 13u) & 1u;
        let rounded = (mant + 0x00000fffu + round_bit) >> 13u;
        return sign | ((h_exp << 10u) + rounded);
    }
    if (exp >= 102u) {
        let sig = mant | 0x00800000u;
        let shift = 126u - exp;
        let q = sig >> shift;
        let mid = 1u << (shift - 1u);
        let rem = sig & ((1u << shift) - 1u);
        let inc = select(0u, 1u, (rem > mid) || ((rem == mid) && ((q & 1u) != 0u)));
        return sign | (q + inc);
    }
    return sign;
}

@compute @workgroup_size(16, 16, 1)
fn display_export(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    let w = params.dims.x;
    let h = params.dims.y;
    if (x >= w || y >= h) {
        return;
    }
    let flags = params.dims.w;
    let px = src_rgba[y * w + x];
    var rgb = vec3<f32>(
        d_finite_or_zero(px.x),
        d_finite_or_zero(px.y),
        d_finite_or_zero(px.z),
    );
    let a = clamp(d_finite_or_zero(px.w), 0.0, 1.0);

    if ((flags & DISP_FLAG_DISPLAY_P3) != 0u) {
        // Exact IEC 61966-2-1 sRGB (D65) -> SMPTE EG 432-1 Display P3 (D65).
        rgb = vec3<f32>(
            0.8224619687 * rgb.x + 0.1775380313 * rgb.y,
            0.0331941989 * rgb.x + 0.9668058011 * rgb.y,
            0.0170826307 * rgb.x + 0.0723974407 * rgb.y + 0.9105199286 * rgb.z,
        );
    }

    let premul = (flags & DISP_FLAG_PREMULTIPLY) != 0u;
    let row_base = y * params.dims.z;
    if ((flags & DISP_FLAG_RGBA16F) != 0u) {
        let hi = select(
            DISP_F16_MAX,
            min(params.opts.x, DISP_F16_MAX),
            (flags & DISP_FLAG_HAS_MAX_HDR) != 0u,
        );
        rgb = clamp(rgb, vec3<f32>(-DISP_F16_MAX), vec3<f32>(hi));
        if (premul) {
            rgb = rgb * a;
        }
        let dst = row_base + x * 2u;
        dst_words[dst] = d_f32_to_f16_bits(rgb.x) | (d_f32_to_f16_bits(rgb.y) << 16u);
        dst_words[dst + 1u] = d_f32_to_f16_bits(rgb.z) | (d_f32_to_f16_bits(a) << 16u);
        return;
    }

    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (premul) {
        rgb = rgb * a;
    }
    let ru = d_linear_to_srgb_u8(rgb.x);
    let gu = d_linear_to_srgb_u8(rgb.y);
    let bu = d_linear_to_srgb_u8(rgb.z);
    let au = u32(clamp(floor(a * 255.0 + 0.5), 0.0, 255.0));
    dst_words[row_base + x] = bu | (gu << 8u) | (ru << 16u) | (au << 24u);
}
"#;

// ============================================================================
// M26 Wave 3 fused WGSL mega-kernels: pointwise grade, 24-blend+mask, spatial
// ============================================================================

macro_rules! m26_base_math_wgsl {
    () => {
        r#"
fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn m26_clamp_finite(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        return x;
    }
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0.0;
    }
    if ((bits & 0x80000000u) == 0u) {
        return bitcast<f32>(0x7f7fffffu);
    }
    return bitcast<f32>(0xff7fffffu);
}

fn m26_sanitize_finite(x: f32) -> f32 {
    if ((bitcast<u32>(x) & 0x7fffffffu) <= 0x7f7fffffu) {
        return x;
    }
    return 0.0;
}

fn m26_max0_pos(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if ((b & 0x80000000u) != 0u || b == 0u || b > 0x7f800000u) {
        return 0.0;
    }
    return x;
}

fn m26_clamp01_pos(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if ((b & 0x80000000u) != 0u || b == 0u || b > 0x7f800000u) {
        return 0.0;
    }
    if (b >= 0x3f800000u) {
        return 1.0;
    }
    return x;
}

fn m26_sanitize_unit(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if ((b & 0x80000000u) != 0u || b == 0u || b >= 0x7f800000u) {
        return 0.0;
    }
    if (b >= 0x3f800000u) {
        return 1.0;
    }
    return x;
}

fn m26_fast_exp2(y: f32) -> f32 {
    let b = bitcast<u32>(y);
    let ab = b & 0x7fffffffu;
    if (ab > 0x7f800000u) {
        return 0.0;
    }
    if (b == 0x7f800000u || y >= 128.0) {
        return bitcast<f32>(0x7f7fffffu);
    }
    if (b == 0xff800000u || y < -150.0) {
        return 0.0;
    }
    let kf = floor(y + 0.5);
    let r = y - kf;
    var poly = 0.00015469718;
    poly = poly * r + 0.0013390867;
    poly = poly * r + 0.009618031;
    poly = poly * r + 0.05550357;
    poly = poly * r + 0.2402265;
    poly = poly * r + bitcast<f32>(0x3f317218u);
    poly = poly * r + 1.0;
    let k = i32(kf);
    let k_hi = k >> 1u;
    let k_lo = k - k_hi;
    let s_hi = bitcast<f32>(u32(k_hi + 127) << 23u);
    let s_lo = bitcast<f32>(u32(k_lo + 127) << 23u);
    return m26_clamp_finite((poly * s_hi) * s_lo);
}
"#
    };
}

macro_rules! m26_oklab_math_wgsl {
    () => {
        r#"
const M26_LUMA_R: f32 = 0.2126;
const M26_LUMA_G: f32 = 0.7152;
const M26_LUMA_B: f32 = 0.0722;
const M26_HUE_NEUTRAL_EPS: f32 = 1.0e-6;

fn m26_smoothstep01(t: f32) -> f32 {
    let u = m26_clamp01_pos(t);
    return (u * u) * (3.0 - 2.0 * u);
}

fn m26_fast_cbrt_nonneg(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if ((b & 0x80000000u) != 0u || b == 0u || b > 0x7f800000u) {
        return 0.0;
    }
    let small = x < 1.0e-12;
    let xs = select(x, x * bitcast<f32>(247u << 23u), small);
    var y = bitcast<f32>(bitcast<u32>(xs) / 3u + 0x2a517d3cu);
    let inv3 = 1.0 / 3.0;
    y = (2.0 * y + xs / (y * y)) * inv3;
    y = (2.0 * y + xs / (y * y)) * inv3;
    return select(y, y * bitcast<f32>(87u << 23u), small);
}

fn m26_atan2_octants(b: f32, a: f32) -> f32 {
    let ax = bitcast<f32>(bitcast<u32>(a) & 0x7fffffffu);
    let ay = bitcast<f32>(bitcast<u32>(b) & 0x7fffffffu);
    let swap = ay > ax;
    let mn = select(ay, ax, swap);
    let mx = select(ax, ay, swap);
    var z = 0.0;
    if (mx > 0.0) {
        z = mn / mx;
    }
    let z2 = z * z;
    var p = 0.010194224;
    p = p * z2 + (-0.04767246);
    p = p * z2 + 0.107401386;
    p = p * z2 + (-0.17204157);
    p = p * z2 + 0.25321305;
    p = p * z2 + (-0.4243327);
    p = p * z2 + 1.2732388;
    var t = m26_clamp01_pos(z * p);
    if (swap) {
        t = 2.0 - t;
    }
    if (a < 0.0) {
        t = 4.0 - t;
    }
    if (b < 0.0) {
        t = 8.0 - t;
    }
    if (t >= 8.0) {
        return 0.0;
    }
    return t;
}

fn m26_linear_srgb_to_oklab(rgb: vec3<f32>) -> vec3<f32> {
    let r = m26_max0_pos(rgb.x);
    let g = m26_max0_pos(rgb.y);
    let b = m26_max0_pos(rgb.z);
    let l = m26_clamp_finite((0.41222146 * r + 0.53633255 * g) + 0.051445995 * b);
    let m = m26_clamp_finite((0.2119035 * r + 0.6806995 * g) + 0.10739696 * b);
    let s = m26_clamp_finite((0.08830246 * r + 0.28171885 * g) + 0.6299787 * b);
    let lc = m26_fast_cbrt_nonneg(l);
    let mc = m26_fast_cbrt_nonneg(m);
    let sc = m26_fast_cbrt_nonneg(s);
    return vec3<f32>(
        (0.21045426 * lc + 0.7936178 * mc) - 0.004072047 * sc,
        (1.9779985 * lc - 2.4285922 * mc) + 0.4505937 * sc,
        (0.025904037 * lc + 0.78277177 * mc) - 0.80867577 * sc,
    );
}
"#
    };
}

/// Single-pass fused pointwise color-grading mega-kernel matching
/// `libimg_ops::PointwiseGradeChain` / `PreparedGradeChain`:
/// fused `ev_gain * 3×3` matrix, 3-zone (shadow/midtone/highlight) + global
/// `ZoneGrade` (`LiftGammaGain`), 8-sector raised-cosine OKLCh `HueBandAdjust`,
/// per-channel uniform 1D curves (linear or sRGB), and optional trailing 1D/3D
/// `CubeLut` (tetrahedral or trilinear, linear or sRGB, arbitrary domain,
/// convex `strength`), preserving alpha bit-identically with zero intermediate
/// passes.
pub const M26_POINTWISE_GRADE_WGSL: &str = concat!(
    r#"
const M26_PI: f32 = 3.1415927;
const M26_FRAC_PI_2: f32 = 1.5707964;
const M26_SQRT_HALF_BITS: u32 = 0x3f3504f3u;
const M26_LOG2_BIAS_BITS: u32 = 0x3f800000u - 0x3f3504f3u;

struct M26GradeParams {
    // x = width, y = height, z = flags, w = lut_off (in u32 words)
    dims: vec4<u32>,
    // x = offset_x, y = offset_y, z = lut_size, w = lut_flags
    wg_offset: vec4<u32>,
    // xyz = curve word offsets (R, G, B), w = 0
    curve_off: vec4<u32>,
    // xyz = curve lengths (R, G, B), w = 0
    curve_len: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: M26GradeParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> grade_data: array<u32>;

fn gd_f32(i: u32) -> f32 {
    return bitcast<f32>(grade_data[i]);
}

fn lut_f32(i: u32) -> f32 {
    return bitcast<f32>(grade_data[params.dims.w + i]);
}
"#,
    m26_base_math_wgsl!(),
    m26_oklab_math_wgsl!(),
    cube_lut_core_wgsl!(),
    r#"
fn m26_fast_pow_pos(x: f32, p: f32) -> f32 {
    let b = bitcast<u32>(x);
    if ((b & 0x80000000u) != 0u || b == 0u || b > 0x7f800000u || p == 1.0) {
        return x;
    }
    let sub = b < 0x00800000u;
    let xn = select(x, x * bitcast<f32>(151u << 23u), sub);
    let e_bias = select(0, -24, sub);
    let adj = bitcast<u32>(xn) + M26_LOG2_BIAS_BITS;
    let e = i32(adj >> 23u) - 127 + e_bias;
    let m = bitcast<f32>((adj & 0x007fffffu) + M26_SQRT_HALF_BITS);
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    var lp = 0.4317482;
    lp = lp * u2 + 0.57671386;
    lp = lp * u2 + 0.96179885;
    lp = lp * u2 + 2.88539;
    let l2 = f32(e) + u * lp;
    return m26_fast_exp2(p * l2);
}

fn m26_sin_poly(r: f32) -> f32 {
    let r2 = r * r;
    var p = 2.6348746e-6;
    p = p * r2 + (-0.00019822783);
    p = p * r2 + 0.0083332425;
    p = p * r2 + (-0.16666666);
    p = p * r2 + 1.0;
    return r * p;
}

fn m26_cos_poly(r: f32) -> f32 {
    let r2 = r * r;
    var p = 2.347761e-5;
    p = p * r2 + (-0.0013868667);
    p = p * r2 + 0.041665673;
    p = p * r2 + (-0.4999999);
    p = p * r2 + 1.0;
    return p;
}

fn m26_sincos_poly(angle: f32) -> vec2<f32> {
    let ab = bitcast<u32>(angle);
    let abs_a = bitcast<f32>(ab & 0x7fffffffu);
    let flip = abs_a > M26_FRAC_PI_2;
    let signed_pi = bitcast<f32>(bitcast<u32>(M26_PI) | (ab & 0x80000000u));
    let r = select(angle, signed_pi - angle, flip);
    let s = m26_sin_poly(r);
    let c0 = m26_cos_poly(r);
    return vec2<f32>(s, select(c0, -c0, flip));
}

fn m26_apply_lgg(x: f32, lift: f32, gain: f32, offset: f32, gamma: f32, do_gamma: bool) -> f32 {
    let lifted = x + lift * (1.0 - m26_clamp01_pos(x));
    let x1 = m26_clamp_finite(gain * lifted + offset);
    if (do_gamma) {
        return m26_fast_pow_pos(x1, gamma);
    }
    return x1;
}

fn m26_eval_curve_1d(off: u32, len: u32, x: f32) -> f32 {
    let u = m26_sanitize_unit(x);
    let last = len - 1u;
    let scaled = u * f32(last);
    var idx = u32(floor(scaled));
    var frac = 0.0;
    if (idx >= last) {
        idx = last - 1u;
        frac = 1.0;
    } else {
        frac = m26_clamp01_pos(scaled - f32(idx));
    }
    return m26_clamp_finite(lerp_convex(gd_f32(off + idx), gd_f32(off + idx + 1u), frac));
}

fn m26_eval_curve_ch(x: f32, off: u32, len: u32, is_srgb: bool) -> f32 {
    if (len < 2u) {
        return x;
    }
    let u = m26_clamp01_pos(x);
    if (is_srgb) {
        let enc = lut_linear_to_srgb_ch(u);
        let mapped = m26_eval_curve_1d(off, len, enc);
        return m26_clamp_finite(lut_srgb_to_linear_ch(mapped));
    }
    return m26_eval_curve_1d(off, len, u);
}

@compute @workgroup_size(16, 16, 1)
fn m26_pointwise_grade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + params.wg_offset.x;
    let y = gid.y + params.wg_offset.y;
    let w = params.dims.x;
    let h = params.dims.y;
    if (x >= w || y >= h) {
        return;
    }
    let idx = y * w + x;
    let px = src_rgba[idx];
    let flags = params.dims.z;
    var v = vec3<f32>(
        m26_sanitize_finite(px.x),
        m26_sanitize_finite(px.y),
        m26_sanitize_finite(px.z),
    );

    if ((flags & 1u) != 0u) {
        v = vec3<f32>(
            m26_clamp_finite((gd_f32(0u) * v.x + gd_f32(1u) * v.y) + gd_f32(2u) * v.z),
            m26_clamp_finite((gd_f32(3u) * v.x + gd_f32(4u) * v.y) + gd_f32(5u) * v.z),
            m26_clamp_finite((gd_f32(6u) * v.x + gd_f32(7u) * v.y) + gd_f32(8u) * v.z),
        );
    }

    if ((flags & 2u) != 0u) {
        let do_zg = (flags & 4u) != 0u;
        let luma = (M26_LUMA_R * v.x + M26_LUMA_G * v.y) + M26_LUMA_B * v.z;
        let yc = m26_clamp01_pos(luma);
        let yb = m26_clamp01_pos(yc + gd_f32(12u));
        let inv_span = gd_f32(11u);
        var ws = 1.0 - m26_smoothstep01((yb - gd_f32(9u)) * inv_span);
        var wh = m26_smoothstep01((yb - gd_f32(10u)) * inv_span);
        let sh = ws + wh;
        var wm = 0.0;
        if (sh > 1.0) {
            let inv = 1.0 / sh;
            ws = ws * inv;
            wh = wh * inv;
        } else {
            wm = 1.0 - sh;
        }
        var ch = array<f32, 3>(v.x, v.y, v.z);
        for (var c = 0u; c < 3u; c = c + 1u) {
            let lift = (ws * gd_f32(13u + c) + wm * gd_f32(25u + c)) + wh * gd_f32(37u + c);
            let gain = (ws * gd_f32(16u + c) + wm * gd_f32(28u + c)) + wh * gd_f32(40u + c);
            let off = (ws * gd_f32(19u + c) + wm * gd_f32(31u + c)) + wh * gd_f32(43u + c);
            var gam = 1.0;
            if (do_zg) {
                gam = (ws * gd_f32(22u + c) + wm * gd_f32(34u + c)) + wh * gd_f32(46u + c);
            }
            ch[c] = m26_apply_lgg(ch[c], lift, gain, off, gam, do_zg);
        }
        v = vec3<f32>(ch[0], ch[1], ch[2]);
    }

    if ((flags & 8u) != 0u) {
        let do_gg = (flags & 16u) != 0u;
        v = vec3<f32>(
            m26_apply_lgg(v.x, gd_f32(49u), gd_f32(52u), gd_f32(55u), gd_f32(58u), do_gg),
            m26_apply_lgg(v.y, gd_f32(50u), gd_f32(53u), gd_f32(56u), gd_f32(59u), do_gg),
            m26_apply_lgg(v.z, gd_f32(51u), gd_f32(54u), gd_f32(57u), gd_f32(60u), do_gg),
        );
    }

    if ((flags & 32u) != 0u) {
        let lab = m26_linear_srgb_to_oklab(v);
        var nl = lab.x;
        var na = lab.y;
        var nb = lab.z;
        let chroma = sqrt(lab.y * lab.y + lab.z * lab.z);
        if (chroma > M26_HUE_NEUTRAL_EPS) {
            let oct = m26_atan2_octants(lab.z, lab.y);
            let kf = floor(oct);
            let k0 = u32(kf) & 7u;
            let k1 = (k0 + 1u) & 7u;
            let frac = oct - kf;
            let w1 = m26_clamp01_pos(0.5 + 0.5 * m26_sin_poly((frac - 0.5) * M26_PI));
            let w0 = 1.0 - w1;
            let dh = gd_f32(61u + k0) * w0 + gd_f32(61u + k1) * w1;
            let sat = gd_f32(69u + k0) * w0 + gd_f32(69u + k1) * w1;
            let dl = gd_f32(77u + k0) * w0 + gd_f32(77u + k1) * w1;
            let inv_gate = gd_f32(85u);
            var gate = 1.0;
            if (inv_gate > 0.0) {
                gate = m26_smoothstep01(chroma * inv_gate);
            }
            let sc = m26_sincos_poly(dh);
            na = (lab.y * sc.y - lab.z * sc.x) * sat;
            nb = (lab.y * sc.x + lab.z * sc.y) * sat;
            nl = m26_max0_pos(lab.x + dl * gate);
        }
        let ilc = m26_max0_pos((nl + 0.39633778 * na) + 0.21580376 * nb);
        let imc = m26_max0_pos((nl - 0.105561346 * na) - 0.06385417 * nb);
        let isc = m26_max0_pos((nl - 0.08948418 * na) - 1.2914855 * nb);
        let il = m26_clamp_finite((ilc * ilc) * ilc);
        let im = m26_clamp_finite((imc * imc) * imc);
        let is_v = m26_clamp_finite((isc * isc) * isc);
        v = vec3<f32>(
            m26_max0_pos(m26_clamp_finite((4.0767417 * il - 3.3077116 * im) + 0.23096994 * is_v)),
            m26_max0_pos(m26_clamp_finite((-1.268438 * il + 2.6097574 * im) - 0.34131938 * is_v)),
            m26_max0_pos(m26_clamp_finite((-0.0041960863 * il - 0.7034186 * im) + 1.7076147 * is_v)),
        );
    }

    if (params.curve_len.x > 0u || params.curve_len.y > 0u || params.curve_len.z > 0u) {
        let cs = (flags & 64u) != 0u;
        v = vec3<f32>(
            m26_eval_curve_ch(v.x, params.curve_off.x, params.curve_len.x, cs),
            m26_eval_curve_ch(v.y, params.curve_off.y, params.curve_len.y, cs),
            m26_eval_curve_ch(v.z, params.curve_off.z, params.curve_len.z, cs),
        );
    }

    var out_px = vec4<f32>(v, px.w);
    if ((flags & 128u) != 0u) {
        let dmin = vec4<f32>(gd_f32(86u), gd_f32(87u), gd_f32(88u), gd_f32(89u));
        let dmax = vec3<f32>(gd_f32(90u), gd_f32(91u), gd_f32(92u));
        out_px = apply_cube_lut_px(out_px, params.wg_offset.z, params.wg_offset.w, dmin, dmax);
    }
    dst_rgba[idx] = out_px;
}
"#
);

/// Single-pass in-place 24-mode blend + mask compute shader matching
/// `libimg_ops::{BlendMode, BlendOptions, PreparedMask}` with all 3
/// `AlphaMode`s (`Straight`, `Premultiplied`, `Opaque`), `opacity`,
/// analytical/range masks (`LinearGradient`, `RadialGradient`,
/// `LuminosityRange`, `ColorRange`) or per-pixel buffer mask, and optional
/// active-tile-only `256×256` tile-skip metadata (`Empty` skipped, `Uniform`
/// folded without mask read/eval, `dst` preserved bit-identically whenever
/// effective source alpha `<= 0.0`).
pub const M26_BLEND_MASK_WGSL: &str = concat!(
    r#"
struct M26BlendParams {
    // x = width, y = height, z = blend_mode (0..23), w = flags
    dims: vec4<u32>,
    // x = offset_x, y = offset_y, z = tile_base, w = active_tile_count
    wg_offset: vec4<u32>,
    // x = opacity, yzw = unused
    blend_f: vec4<f32>,
    mask_p0: vec4<f32>,
    mask_p1: vec4<f32>,
    mask_p2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: M26BlendParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> mask_buf: array<f32>;
@group(0) @binding(4) var<storage, read> tile_meta: array<vec4<u32>>;
"#,
    m26_base_math_wgsl!(),
    m26_oklab_math_wgsl!(),
    r#"
fn m26_eval_falloff(coord: f32, edge0: f32, inv_f: f32, smooth_on: bool, inv: bool) -> f32 {
    var f = 0.0;
    if (is_finite_f32(inv_f) && inv_f > 0.0) {
        let t = (coord - edge0) * inv_f;
        if (smooth_on) {
            f = m26_smoothstep01(t);
        } else {
            f = m26_clamp01_pos(t);
        }
    } else if (coord <= edge0) {
        f = 0.0;
    } else {
        f = 1.0;
    }
    return select(1.0 - f, f, inv);
}

fn m26_ramp_out(dist: f32, tol: f32, inv_s: f32) -> f32 {
    if (is_finite_f32(inv_s) && inv_s > 0.0) {
        return 1.0 - m26_smoothstep01((dist - tol) * inv_s);
    }
    return select(0.0, 1.0, dist <= tol);
}

fn m26_eval_mask(kind: u32, flags: u32, x: u32, y: u32, idx: u32) -> f32 {
    if (kind == 0u) {
        return 1.0;
    }
    if (kind == 1u) {
        return m26_sanitize_unit(mask_buf[idx]);
    }
    let smooth_on = (flags & 32u) != 0u;
    let inv = (flags & 64u) != 0u;
    let p0 = params.mask_p0;
    let p1 = params.mask_p1;
    if (kind == 2u) {
        let px = f32(x) + 0.5;
        let py = f32(y) + 0.5;
        let t = (px - p0.x) * p0.z + (py - p0.y) * p0.w;
        return m26_eval_falloff(t, p1.x, p1.y, smooth_on, inv);
    }
    if (kind == 3u) {
        let dx = (f32(x) + 0.5) - p0.x;
        let dy = (f32(y) + 0.5) - p0.y;
        let u = dx * p0.z + dy * p0.w;
        let v = dx * p1.x + dy * p1.y;
        let r = sqrt(u * u + v * v);
        return m26_eval_falloff(r, p1.z, p1.w, smooth_on, inv);
    }
    var ref_px: vec4<f32>;
    if ((flags & 256u) != 0u) {
        ref_px = src_rgba[idx];
    } else {
        ref_px = dst_rgba[idx];
    }
    let srgb = vec3<f32>(
        m26_sanitize_finite(ref_px.x),
        m26_sanitize_finite(ref_px.y),
        m26_sanitize_finite(ref_px.z),
    );
    if (kind == 4u) {
        let lum = m26_max0_pos(m26_clamp_finite(
            (M26_LUMA_R * srgb.x + M26_LUMA_G * srgb.y) + M26_LUMA_B * srgb.z
        ));
        var v = 0.0;
        if (is_finite_f32(p0.z) && p0.z > 0.0) {
            let w_lo = 1.0 - m26_smoothstep01((p0.x - lum) * p0.z);
            let w_hi = 1.0 - m26_smoothstep01((lum - p0.y) * p0.z);
            v = w_lo * w_hi;
        } else if (lum >= p0.x && lum <= p0.y) {
            v = 1.0;
        }
        return select(v, 1.0 - v, inv);
    }
    let p2 = params.mask_p2;
    let lab = m26_linear_srgb_to_oklab(srgb);
    let dl = lab.x - p0.x;
    let da = lab.y - p0.y;
    let db = lab.z - p0.z;
    let dist = sqrt((dl * dl + da * da) + db * db);
    let chroma = sqrt(lab.y * lab.y + lab.z * lab.z);
    let dc = abs(chroma - p0.w);
    let w_dist = m26_ramp_out(dist, p1.y, p2.x);
    let w_chroma = m26_ramp_out(dc, p1.z, p2.x);
    var w_hue = 1.0;
    if ((flags & 128u) != 0u) {
        if (chroma > M26_HUE_NEUTRAL_EPS) {
            let oct = m26_atan2_octants(lab.z, lab.y);
            let raw = abs(oct - p1.x);
            let dh = select(raw, 8.0 - raw, raw > 4.0);
            w_hue = m26_ramp_out(dh, p1.w, p2.y);
        } else {
            w_hue = 0.0;
        }
    }
    let v = (w_dist * w_chroma) * w_hue;
    return select(v, 1.0 - v, inv);
}

fn m26_screen(cb: f32, cs: f32) -> f32 {
    return m26_clamp01_pos((cb + cs) - cb * cs);
}

fn m26_color_dodge(cb: f32, cs: f32) -> f32 {
    if (cb == 0.0) { return 0.0; }
    if (cs >= 1.0) { return 1.0; }
    let d = 1.0 - cs;
    if (cb >= d) { return 1.0; }
    return m26_clamp01_pos(cb / d);
}

fn m26_color_burn(cb: f32, cs: f32) -> f32 {
    if (cb >= 1.0) { return 1.0; }
    if (cs == 0.0) { return 0.0; }
    let num = 1.0 - cb;
    if (num >= cs) { return 0.0; }
    return m26_clamp01_pos(1.0 - m26_clamp01_pos(num / cs));
}

fn m26_hard_light(cb: f32, cs: f32) -> f32 {
    if (cs <= 0.5) {
        return cb * (2.0 * cs);
    }
    return m26_screen(cb, 2.0 * cs - 1.0);
}

fn m26_soft_light(cb: f32, cs: f32) -> f32 {
    if (cs <= 0.5) {
        return m26_clamp01_pos(cb - ((1.0 - 2.0 * cs) * cb) * (1.0 - cb));
    }
    var d: f32;
    if (cb <= 0.25) {
        d = ((16.0 * cb - 12.0) * cb + 4.0) * cb;
    } else {
        d = sqrt(cb);
    }
    return m26_clamp01_pos(cb + (2.0 * cs - 1.0) * (d - cb));
}

fn m26_blend_sep(mode: u32, cb: f32, cs: f32) -> f32 {
    switch (mode) {
        case 0u: { return cs; }
        case 1u: { return cb * cs; }
        case 2u: { return m26_screen(cb, cs); }
        case 3u: { return m26_hard_light(cs, cb); }
        case 4u: { return min(cb, cs); }
        case 5u: { return max(cb, cs); }
        case 6u: { return m26_color_dodge(cb, cs); }
        case 7u: { return m26_color_burn(cb, cs); }
        case 8u: { return m26_hard_light(cb, cs); }
        case 9u: { return m26_soft_light(cb, cs); }
        case 10u: { return abs(cb - cs); }
        case 11u: { return m26_clamp01_pos((cb + cs) - (2.0 * cb) * cs); }
        case 12u: { return m26_clamp01_pos(cb + cs); }
        case 13u: { return m26_clamp01_pos((cb + cs) - 1.0); }
        case 14u: {
            if (cs <= 0.5) { return m26_color_burn(cb, 2.0 * cs); }
            return m26_color_dodge(cb, 2.0 * cs - 1.0);
        }
        case 15u: { return m26_clamp01_pos(cb + (2.0 * cs - 1.0)); }
        case 16u: {
            if (cs <= 0.5) { return min(cb, 2.0 * cs); }
            return max(cb, 2.0 * cs - 1.0);
        }
        case 17u: { return select(0.0, 1.0, cb + cs >= 1.0); }
        case 18u: { return m26_clamp01_pos(cb - cs); }
        case 19u: {
            if (cb == 0.0) { return 0.0; }
            if (cs == 0.0 || cb >= cs) { return 1.0; }
            return m26_clamp01_pos(cb / cs);
        }
        default: { return cs; }
    }
}

fn m26_w3c_lum(c: vec3<f32>) -> f32 {
    return (0.3 * c.x + 0.59 * c.y) + 0.11 * c.z;
}

fn m26_w3c_sat(c: vec3<f32>) -> f32 {
    return max(max(c.x, c.y), c.z) - min(min(c.x, c.y), c.z);
}

fn m26_w3c_clip(cin: vec3<f32>) -> vec3<f32> {
    var c = cin;
    let l = m26_w3c_lum(c);
    let n = min(min(c.x, c.y), c.z);
    let x = max(max(c.x, c.y), c.z);
    if (n < 0.0) {
        let denom = l - n;
        if (denom > 0.0) {
            c = vec3<f32>(
                l + ((c.x - l) * l) / denom,
                l + ((c.y - l) * l) / denom,
                l + ((c.z - l) * l) / denom,
            );
        } else {
            c = vec3<f32>(0.0);
        }
    }
    if (x > 1.0) {
        let denom = x - l;
        if (denom > 0.0) {
            let oml = 1.0 - l;
            c = vec3<f32>(
                l + ((c.x - l) * oml) / denom,
                l + ((c.y - l) * oml) / denom,
                l + ((c.z - l) * oml) / denom,
            );
        } else {
            c = vec3<f32>(1.0);
        }
    }
    return vec3<f32>(m26_clamp01_pos(c.x), m26_clamp01_pos(c.y), m26_clamp01_pos(c.z));
}

fn m26_w3c_set_lum(c: vec3<f32>, l: f32) -> vec3<f32> {
    let d = l - m26_w3c_lum(c);
    return m26_w3c_clip(c + vec3<f32>(d));
}

fn m26_w3c_set_sat_ch(v: f32, mn: f32, mx: f32, span: f32, s: f32) -> f32 {
    if (v == mn) { return 0.0; }
    if (v == mx) { return s; }
    return ((v - mn) * s) / span;
}

fn m26_w3c_set_sat(c: vec3<f32>, s: f32) -> vec3<f32> {
    let mn = min(min(c.x, c.y), c.z);
    let mx = max(max(c.x, c.y), c.z);
    if (mx > mn) {
        let span = mx - mn;
        return vec3<f32>(
            m26_w3c_set_sat_ch(c.x, mn, mx, span, s),
            m26_w3c_set_sat_ch(c.y, mn, mx, span, s),
            m26_w3c_set_sat_ch(c.z, mn, mx, span, s),
        );
    }
    return vec3<f32>(0.0);
}

fn m26_blend_rgb(mode: u32, cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    if (mode < 20u) {
        return vec3<f32>(
            m26_blend_sep(mode, cb.x, cs.x),
            m26_blend_sep(mode, cb.y, cs.y),
            m26_blend_sep(mode, cb.z, cs.z),
        );
    }
    if (mode == 20u) {
        return m26_w3c_set_lum(m26_w3c_set_sat(cs, m26_w3c_sat(cb)), m26_w3c_lum(cb));
    }
    if (mode == 21u) {
        return m26_w3c_set_lum(m26_w3c_set_sat(cb, m26_w3c_sat(cs)), m26_w3c_lum(cb));
    }
    if (mode == 22u) {
        return m26_w3c_set_lum(cs, m26_w3c_lum(cb));
    }
    return m26_w3c_set_lum(cb, m26_w3c_lum(cs));
}

fn m26_unpremul_ch(c: f32, a: f32) -> f32 {
    if (c >= a) { return 1.0; }
    return m26_clamp01_pos(c / a);
}

@compute @workgroup_size(16, 16, 1)
fn m26_blend_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    let flags = params.dims.w;
    let op = m26_sanitize_unit(params.blend_f.x);
    if (op <= 0.0) {
        return;
    }

    var x = 0u;
    var y = 0u;
    var has_uniform_cov = false;
    var cov = 1.0;
    if ((flags & 512u) != 0u) {
        let ti = params.wg_offset.z + gid.z;
        let lx = gid.x + params.wg_offset.x;
        let ly = gid.y + params.wg_offset.y;
        if (ti >= params.wg_offset.w || lx >= 256u || ly >= 256u) {
            return;
        }
        let tm = tile_meta[ti];
        if (tm.z == 0u || tm.x >= w || tm.y >= h || lx >= w - tm.x || ly >= h - tm.y) {
            return;
        }
        x = tm.x + lx;
        y = tm.y + ly;
        if (tm.z == 1u) {
            has_uniform_cov = true;
            cov = m26_sanitize_unit(bitcast<f32>(tm.w));
        }
    } else {
        x = gid.x + params.wg_offset.x;
        y = gid.y + params.wg_offset.y;
    }
    if (x >= w || y >= h) {
        return;
    }

    let idx = y * w + x;
    if (!has_uniform_cov) {
        let mask_kind = (flags >> 2u) & 7u;
        cov = m26_eval_mask(mask_kind, flags, x, y, idx);
    }
    let eff = op * cov;
    if (eff <= 0.0) {
        return;
    }

    let mode = params.dims.z;
    let alpha_mode = flags & 3u;
    let src = src_rgba[idx];
    if (alpha_mode == 2u) {
        let dst = dst_rgba[idx];
        let cb = vec3<f32>(m26_sanitize_unit(dst.x), m26_sanitize_unit(dst.y), m26_sanitize_unit(dst.z));
        let cs = vec3<f32>(m26_sanitize_unit(src.x), m26_sanitize_unit(src.y), m26_sanitize_unit(src.z));
        let bm = m26_blend_rgb(mode, cb, cs);
        let inv = 1.0 - eff;
        dst_rgba[idx] = vec4<f32>(
            m26_clamp01_pos(inv * cb.x + eff * bm.x),
            m26_clamp01_pos(inv * cb.y + eff * bm.y),
            m26_clamp01_pos(inv * cb.z + eff * bm.z),
            1.0,
        );
        return;
    }

    let as_raw = m26_sanitize_unit(src.w);
    let as_eff = as_raw * eff;
    if (as_eff <= 0.0) {
        return;
    }
    let dst = dst_rgba[idx];
    let ab = m26_sanitize_unit(dst.w);
    var cb: vec3<f32>;
    var cs: vec3<f32>;
    if (alpha_mode == 1u) {
        if (ab > 0.0) {
            cb = vec3<f32>(
                m26_unpremul_ch(m26_sanitize_unit(dst.x), ab),
                m26_unpremul_ch(m26_sanitize_unit(dst.y), ab),
                m26_unpremul_ch(m26_sanitize_unit(dst.z), ab),
            );
        } else {
            cb = vec3<f32>(0.0);
        }
        cs = vec3<f32>(
            m26_unpremul_ch(m26_sanitize_unit(src.x), as_raw),
            m26_unpremul_ch(m26_sanitize_unit(src.y), as_raw),
            m26_unpremul_ch(m26_sanitize_unit(src.z), as_raw),
        );
    } else {
        cb = vec3<f32>(m26_sanitize_unit(dst.x), m26_sanitize_unit(dst.y), m26_sanitize_unit(dst.z));
        cs = vec3<f32>(m26_sanitize_unit(src.x), m26_sanitize_unit(src.y), m26_sanitize_unit(src.z));
    }

    let bm = m26_blend_rgb(mode, cb, cs);
    let w_b = (1.0 - as_eff) * ab;
    let w_s = as_eff * (1.0 - ab);
    let w_m = as_eff * ab;
    let ao = m26_clamp01_pos(as_eff + w_b);
    let p = (w_b * cb + w_s * cs) + w_m * bm;
    if (alpha_mode == 1u) {
        dst_rgba[idx] = vec4<f32>(
            min(m26_clamp01_pos(p.x), ao),
            min(m26_clamp01_pos(p.y), ao),
            min(m26_clamp01_pos(p.z), ao),
            ao,
        );
    } else if (ao > 0.0) {
        dst_rgba[idx] = vec4<f32>(
            m26_clamp01_pos(p.x / ao),
            m26_clamp01_pos(p.y / ao),
            m26_clamp01_pos(p.z / ao),
            ao,
        );
    } else {
        dst_rgba[idx] = vec4<f32>(0.0);
    }
}
"#
);

/// Workgroup-tiled (`16 KiB` `var<workgroup>`) and separable GPU spatial
/// compute shader matching `libimg_ops::{GuidedFilter, UnsharpMask, HighPass,
/// BilateralFilter}` with `BorderMode::Clamp` and bit-identical alpha
/// preservation:
/// - `BilateralFilter`: 1 pass (2D `32×32` shared-memory tile for `r <= 8`,
///   direct clamped global reads for `9..=16`).
/// - `UnsharpMask` / `HighPass`: 2 passes (`GAUSS_H` + fused `GAUSS_V_USM` /
///   `GAUSS_V_HP`, `64×16` shared-memory tile for `r <= 24`, direct for
///   `r > 24`).
/// - `GuidedFilter`: 4 passes (`GUIDED_H_MOM`, shared-memory tiled for
///   `r <= 24`, + fused `GUIDED_V_AB` + `GUIDED_H_AB` + fused `GUIDED_V_APPLY`)
///   using shifted Chan-style law of total (co)variance and shifted linear
///   models `mean_p + a * (I - mean_i)` to eliminate catastrophic cancellation
///   even on constant or near-constant HDR patches.
pub const M26_SPATIAL_FX_WGSL: &str = concat!(
    r#"
const M26_SFX_GAUSS_H: u32 = 0u;
const M26_SFX_GAUSS_V_USM: u32 = 1u;
const M26_SFX_GAUSS_V_HP: u32 = 2u;
const M26_SFX_BILATERAL: u32 = 3u;
const M26_SFX_GUIDED_H_MOM: u32 = 4u;
const M26_SFX_GUIDED_V_AB: u32 = 5u;
const M26_SFX_GUIDED_H_AB: u32 = 6u;
const M26_SFX_GUIDED_V_APPLY: u32 = 7u;
const M26_SFX_MAX_SAMPLE: f32 = 65504.0;
const M26_SFX_SHARED_1D_R: u32 = 24u;
const M26_SFX_SHARED_2D_R: u32 = 8u;

struct M26SpatialParams {
    // x = width, y = height, z = mode, w = flags
    dims: vec4<u32>,
    // x = offset_x, y = offset_y, z = 0, w = 0
    wg_offset: vec4<u32>,
    // x = radius, y = side (2 * r + 1), z = 0, w = 0
    kern: vec4<u32>,
    // mode-specific coefficients
    coeffs: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: M26SpatialParams;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> src_c: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst_a: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> dst_b: array<vec4<f32>>;

var<workgroup> shared_tile: array<vec4<f32>, 1024>; // 16,384 B
"#,
    m26_base_math_wgsl!(),
    r#"
fn m26_san_sample(x: f32) -> f32 {
    let ab = bitcast<u32>(x) & 0x7fffffffu;
    if (ab == 0u || ab > 0x7f7fffffu) {
        return 0.0;
    }
    return clamp(x, -M26_SFX_MAX_SAMPLE, M26_SFX_MAX_SAMPLE);
}

fn m26_san_rgb(px: vec4<f32>) -> vec3<f32> {
    return vec3<f32>(m26_san_sample(px.x), m26_san_sample(px.y), m26_san_sample(px.z));
}

fn m26_guide_luma(rgb: vec3<f32>) -> f32 {
    return (0.2126 * rgb.x + 0.7152 * rgb.y) + 0.0722 * rgb.z;
}

fn m26_clamp_off(base: u32, add_v: u32, sub_v: u32, max_i: u32) -> u32 {
    var v = base;
    if (add_v >= sub_v) {
        let d = add_v - sub_v;
        if (v >= max_i || d >= max_i - v) {
            return max_i;
        }
        return v + d;
    }
    let d = sub_v - add_v;
    if (v <= d) {
        return 0u;
    }
    return min(v - d, max_i);
}

fn m26_usm_ch(s: f32, b: f32, amount: f32, thresh: f32) -> f32 {
    let diff = s - b;
    if (thresh == 0.0) {
        return m26_clamp_finite(s + amount * diff);
    }
    let ad = abs(diff);
    if (ad <= thresh) {
        return s;
    }
    let ex = select(-(ad - thresh), ad - thresh, diff >= 0.0);
    return m26_clamp_finite(s + amount * ex);
}

fn m26_apply_gauss_v(mode: u32, orig: vec4<f32>, blur: vec3<f32>) -> vec4<f32> {
    let s = m26_san_rgb(orig);
    if (mode == M26_SFX_GAUSS_V_USM) {
        let amt = params.coeffs.x;
        let thr = params.coeffs.y;
        return vec4<f32>(
            m26_usm_ch(s.x, blur.x, amt, thr),
            m26_usm_ch(s.y, blur.y, amt, thr),
            m26_usm_ch(s.z, blur.z, amt, thr),
            orig.w,
        );
    }
    let ct = params.coeffs.x;
    return vec4<f32>(
        m26_clamp01_pos(0.5 + ct * (s.x - blur.x)),
        m26_clamp01_pos(0.5 + ct * (s.y - blur.y)),
        m26_clamp01_pos(0.5 + ct * (s.z - blur.z)),
        orig.w,
    );
}

@compute @workgroup_size(16, 16, 1)
fn m26_spatial_fx(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let w = params.dims.x;
    let h = params.dims.y;
    let mode = params.dims.z;
    let flags = params.dims.w;
    let r = params.kern.x;
    let side = params.kern.y;
    let max_x = w - 1u;
    let max_y = h - 1u;
    let wg_x0 = wid.x * 16u + params.wg_offset.x;
    let wg_y0 = wid.y * 16u + params.wg_offset.y;
    let gx = gid.x + params.wg_offset.x;
    let gy = gid.y + params.wg_offset.y;
    let in_bounds = gx < w && gy < h;

    if (mode == M26_SFX_GAUSS_H) {
        if (r <= M26_SFX_SHARED_1D_R) {
            let stride = 16u + 2u * r;
            let sy = min(gy, max_y);
            let row_base = lid.y * stride;
            for (var lx = lid.x; lx < stride; lx = lx + 16u) {
                let sx = m26_clamp_off(wg_x0, lx, r, max_x);
                shared_tile[row_base + lx] = vec4<f32>(m26_san_rgb(src_a[sy * w + sx]), 0.0);
            }
            workgroupBarrier();
            if (in_bounds) {
                let cx = row_base + lid.x + r;
                var acc = shared_tile[cx].xyz * weights[0u];
                for (var d = 1u; d <= r; d = d + 1u) {
                    acc = acc + (shared_tile[cx - d].xyz + shared_tile[cx + d].xyz) * weights[d];
                }
                dst_a[gy * w + gx] = vec4<f32>(acc, 0.0);
            }
        } else if (in_bounds) {
            let ro = gy * w;
            var acc = m26_san_rgb(src_a[ro + gx]) * weights[0u];
            for (var d = 1u; d <= r; d = d + 1u) {
                let xl = m26_clamp_off(gx, 0u, d, max_x);
                let xr = m26_clamp_off(gx, d, 0u, max_x);
                acc = acc + (m26_san_rgb(src_a[ro + xl]) + m26_san_rgb(src_a[ro + xr])) * weights[d];
            }
            dst_a[ro + gx] = vec4<f32>(acc, 0.0);
        }
        return;
    }

    if (mode == M26_SFX_GAUSS_V_USM || mode == M26_SFX_GAUSS_V_HP) {
        if (r <= M26_SFX_SHARED_1D_R) {
            let tile_h = 16u + 2u * r;
            let sx = min(gx, max_x);
            for (var ly = lid.y; ly < tile_h; ly = ly + 16u) {
                let sy = m26_clamp_off(wg_y0, ly, r, max_y);
                shared_tile[ly * 16u + lid.x] = src_a[sy * w + sx];
            }
            workgroupBarrier();
            if (in_bounds) {
                let cy = lid.y + r;
                var acc = shared_tile[cy * 16u + lid.x].xyz * weights[0u];
                for (var d = 1u; d <= r; d = d + 1u) {
                    let lo = shared_tile[(cy - d) * 16u + lid.x].xyz;
                    let hi = shared_tile[(cy + d) * 16u + lid.x].xyz;
                    acc = acc + (lo + hi) * weights[d];
                }
                let idx = gy * w + gx;
                dst_a[idx] = m26_apply_gauss_v(mode, src_b[idx], acc);
            }
        } else if (in_bounds) {
            var acc = src_a[gy * w + gx].xyz * weights[0u];
            for (var d = 1u; d <= r; d = d + 1u) {
                let yl = m26_clamp_off(gy, 0u, d, max_y);
                let yr = m26_clamp_off(gy, d, 0u, max_y);
                acc = acc + (src_a[yl * w + gx].xyz + src_a[yr * w + gx].xyz) * weights[d];
            }
            let idx = gy * w + gx;
            dst_a[idx] = m26_apply_gauss_v(mode, src_b[idx], acc);
        }
        return;
    }

    if (mode == M26_SFX_BILATERAL) {
        let exact_only = (flags & 1u) != 0u;
        let neg_k = params.coeffs.x;
        let max_d2 = params.coeffs.y;
        if (r <= M26_SFX_SHARED_2D_R) {
            let stride = 16u + 2u * r;
            for (var ly = lid.y; ly < stride; ly = ly + 16u) {
                let sy = m26_clamp_off(wg_y0, ly, r, max_y);
                for (var lx = lid.x; lx < stride; lx = lx + 16u) {
                    let sx = m26_clamp_off(wg_x0, lx, r, max_x);
                    let raw = src_a[sy * w + sx];
                    shared_tile[ly * stride + lx] = vec4<f32>(m26_san_rgb(raw), raw.w);
                }
            }
            workgroupBarrier();
            if (in_bounds) {
                let cp = shared_tile[(lid.y + r) * stride + lid.x + r];
                var acc = vec3<f32>(0.0);
                var wsum = 0.0;
                for (var ky = 0u; ky < side; ky = ky + 1u) {
                    let rb = (lid.y + ky) * stride + lid.x;
                    let wb = ky * side;
                    for (var kx = 0u; kx < side; kx = kx + 1u) {
                        let w_s = weights[wb + kx];
                        if (w_s == 0.0) { continue; }
                        let q = shared_tile[rb + kx].xyz;
                        let df = q - cp.xyz;
                        let d2 = (df.x * df.x + df.y * df.y) + df.z * df.z;
                        var w_r = 0.0;
                        if (d2 == 0.0) {
                            w_r = 1.0;
                        } else if (!exact_only && d2 <= max_d2) {
                            w_r = m26_fast_exp2(d2 * neg_k);
                        }
                        let wt = w_s * w_r;
                        acc = acc + wt * q;
                        wsum = wsum + wt;
                    }
                }
                let inv = select(0.0, 1.0 / wsum, wsum > 0.0);
                dst_a[gy * w + gx] = vec4<f32>(
                    m26_clamp_finite(acc.x * inv),
                    m26_clamp_finite(acc.y * inv),
                    m26_clamp_finite(acc.z * inv),
                    cp.w,
                );
            }
        } else if (in_bounds) {
            let idx = gy * w + gx;
            let raw_c = src_a[idx];
            let cp = m26_san_rgb(raw_c);
            var acc = vec3<f32>(0.0);
            var wsum = 0.0;
            for (var ky = 0u; ky < side; ky = ky + 1u) {
                let sy = m26_clamp_off(gy, ky, r, max_y);
                let ro = sy * w;
                let wb = ky * side;
                for (var kx = 0u; kx < side; kx = kx + 1u) {
                    let w_s = weights[wb + kx];
                    if (w_s == 0.0) { continue; }
                    let sx = m26_clamp_off(gx, kx, r, max_x);
                    let q = m26_san_rgb(src_a[ro + sx]);
                    let df = q - cp;
                    let d2 = (df.x * df.x + df.y * df.y) + df.z * df.z;
                    var w_r = 0.0;
                    if (d2 == 0.0) {
                        w_r = 1.0;
                    } else if (!exact_only && d2 <= max_d2) {
                        w_r = m26_fast_exp2(d2 * neg_k);
                    }
                    let wt = w_s * w_r;
                    acc = acc + wt * q;
                    wsum = wsum + wt;
                }
            }
            let inv = select(0.0, 1.0 / wsum, wsum > 0.0);
            dst_a[idx] = vec4<f32>(
                m26_clamp_finite(acc.x * inv),
                m26_clamp_finite(acc.y * inv),
                m26_clamp_finite(acc.z * inv),
                raw_c.w,
            );
        }
        return;
    }

    let inv_win = 1.0 / f32(side);
    if (mode == M26_SFX_GUIDED_H_MOM) {
        if (r <= M26_SFX_SHARED_1D_R) {
            let stride = 16u + 2u * r;
            let sy = min(gy, max_y);
            let row_base = lid.y * stride;
            for (var lx = lid.x; lx < stride; lx = lx + 16u) {
                let sx = m26_clamp_off(wg_x0, lx, r, max_x);
                let si = sy * w + sx;
                let p = m26_san_rgb(src_a[si]);
                let iv = m26_guide_luma(m26_san_rgb(src_b[si]));
                shared_tile[row_base + lx] = vec4<f32>(p, iv);
            }
            workgroupBarrier();
            if (in_bounds) {
                let ref_v = shared_tile[row_base + lid.x + r];
                var sp = vec3<f32>(0.0);
                var si_s = 0.0;
                var sip = vec3<f32>(0.0);
                var sii = 0.0;
                for (var k = 0u; k < side; k = k + 1u) {
                    let cur = shared_tile[row_base + lid.x + k];
                    let dp = cur.xyz - ref_v.xyz;
                    let di = cur.w - ref_v.w;
                    sp = sp + dp;
                    si_s = si_s + di;
                    sip = sip + di * dp;
                    sii = sii + di * di;
                }
                let mdp = sp * inv_win;
                let mdi = si_s * inv_win;
                let idx = gy * w + gx;
                dst_a[idx] = vec4<f32>(ref_v.xyz + mdp, ref_v.w + mdi);
                let raw_v = sii * inv_win - mdi * mdi;
                let cov_v = select(vec3<f32>(0.0), sip * inv_win - mdi * mdp, raw_v > 0.0);
                dst_b[idx] = vec4<f32>(cov_v, select(0.0, raw_v, raw_v > 0.0));
            }
        } else if (in_bounds) {
            let ro = gy * w;
            let idx = ro + gx;
            let p0 = m26_san_rgb(src_a[idx]);
            let i0 = m26_guide_luma(m26_san_rgb(src_b[idx]));
            var sp = vec3<f32>(0.0);
            var si_s = 0.0;
            var sip = vec3<f32>(0.0);
            var sii = 0.0;
            for (var k = 0u; k < side; k = k + 1u) {
                let si = ro + m26_clamp_off(gx, k, r, max_x);
                let dp = m26_san_rgb(src_a[si]) - p0;
                let di = m26_guide_luma(m26_san_rgb(src_b[si])) - i0;
                sp = sp + dp;
                si_s = si_s + di;
                sip = sip + di * dp;
                sii = sii + di * di;
            }
            let mdp = sp * inv_win;
            let mdi = si_s * inv_win;
            dst_a[idx] = vec4<f32>(p0 + mdp, i0 + mdi);
            let raw_v = sii * inv_win - mdi * mdi;
            let cov_v = select(vec3<f32>(0.0), sip * inv_win - mdi * mdp, raw_v > 0.0);
            dst_b[idx] = vec4<f32>(cov_v, select(0.0, raw_v, raw_v > 0.0));
        }
        return;
    }

    if (!in_bounds) {
        return;
    }
    let idx = gy * w + gx;

    if (mode == M26_SFX_GUIDED_V_AB) {
        let ref_m = src_a[idx];
        var sdp = vec3<f32>(0.0);
        var sdi = 0.0;
        var sdip = vec3<f32>(0.0);
        var sdii = 0.0;
        var sc = vec3<f32>(0.0);
        var sv = 0.0;
        for (var k = 0u; k < side; k = k + 1u) {
            let si = m26_clamp_off(gy, k, r, max_y) * w + gx;
            let mv = src_a[si];
            let cv = src_b[si];
            let dp = mv.xyz - ref_m.xyz;
            let di = mv.w - ref_m.w;
            sdp = sdp + dp;
            sdi = sdi + di;
            sdip = sdip + di * dp;
            sdii = sdii + di * di;
            sc = sc + cv.xyz;
            sv = sv + cv.w;
        }
        let mdp = sdp * inv_win;
        let mdi = sdi * inv_win;
        let raw_bv = sdii * inv_win - mdi * mdi;
        let bv = select(0.0, raw_bv, raw_bv > 0.0);
        let bcov = select(vec3<f32>(0.0), sdip * inv_win - mdi * mdp, raw_bv > 0.0);
        let var_i = max(sv * inv_win + bv, 0.0);
        let cov_ip = sc * inv_win + bcov;
        let a = select(vec3<f32>(0.0), cov_ip / (var_i + params.coeffs.x), var_i > 0.0);
        // Store shifted linear model (a, mean_i) and (mean_p, 0) to avoid
        // catastrophic cancellation in `mean_p - a * mean_i` on HDR guides.
        dst_a[idx] = vec4<f32>(a, ref_m.w + mdi);
        dst_b[idx] = vec4<f32>(ref_m.xyz + mdp, 0.0);
        return;
    }

    if (mode == M26_SFX_GUIDED_H_AB) {
        let ro = gy * w;
        let i_ref = src_a[idx].w;
        let p_ref = src_b[idx].xyz;
        var sa = vec3<f32>(0.0);
        var sdb = vec3<f32>(0.0);
        for (var k = 0u; k < side; k = k + 1u) {
            let si = ro + m26_clamp_off(gx, k, r, max_x);
            let ai = src_a[si];
            let mp = src_b[si].xyz;
            sa = sa + ai.xyz;
            sdb = sdb + ((mp - p_ref) + ai.xyz * (i_ref - ai.w));
        }
        dst_a[idx] = vec4<f32>(sa * inv_win, i_ref);
        dst_b[idx] = vec4<f32>(p_ref + sdb * inv_win, 0.0);
        return;
    }

    if (mode == M26_SFX_GUIDED_V_APPLY) {
        let orig = src_c[idx];
        let sp = m26_san_rgb(orig);
        var iv: f32;
        if ((flags & 2u) != 0u) {
            let go = idx * 4u;
            iv = m26_guide_luma(vec3<f32>(
                m26_san_sample(weights[go]),
                m26_san_sample(weights[go + 1u]),
                m26_san_sample(weights[go + 2u]),
            ));
        } else {
            iv = m26_guide_luma(sp);
        }
        let p_ref = src_b[idx].xyz;
        var sdb = vec3<f32>(0.0);
        for (var k = 0u; k < side; k = k + 1u) {
            let si = m26_clamp_off(gy, k, r, max_y) * w + gx;
            let ai = src_a[si];
            let bk = src_b[si].xyz;
            sdb = sdb + ((bk - p_ref) + ai.xyz * (iv - ai.w));
        }
        let base = vec3<f32>(
            m26_clamp_finite(p_ref.x + sdb.x * inv_win),
            m26_clamp_finite(p_ref.y + sdb.y * inv_win),
            m26_clamp_finite(p_ref.z + sdb.z * inv_win),
        );
        let dg = params.coeffs.x;
        if (dg == 0.0) {
            dst_a[idx] = vec4<f32>(base, orig.w);
        } else {
            dst_a[idx] = vec4<f32>(
                m26_clamp_finite(base.x + dg * (sp.x - base.x)),
                m26_clamp_finite(base.y + dg * (sp.y - base.y)),
                m26_clamp_finite(base.z + dg * (sp.z - base.z)),
                orig.w,
            );
        }
    }
}
"#
);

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
    ShaderDescriptor {
        name: "hot_pixel",
        entry_point: "hot_pixel",
        source: HOT_PIXEL_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "bayer_rcd",
        entry_point: "bayer_rcd",
        source: BAYER_RCD_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "bayer_amaze",
        entry_point: "bayer_amaze",
        source: BAYER_AMAZE_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "guided_highlight",
        entry_point: "guided_highlight",
        source: GUIDED_HIGHLIGHT_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "defringe",
        entry_point: "defringe",
        source: DEFRINGE_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "xtrans_directional",
        entry_point: "xtrans_directional",
        source: XTRANS_DIRECTIONAL_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "xtrans_markesteijn",
        entry_point: "xtrans_markesteijn",
        source: XTRANS_MARKESTEIJN_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "dcp_transform",
        entry_point: "dcp_transform",
        source: DCP_TRANSFORM_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "burst_align",
        entry_point: "burst_align",
        source: BURST_ALIGN_WGSL,
        workgroup_size: [256, 1, 1],
    },
    ShaderDescriptor {
        name: "burst_merge",
        entry_point: "burst_merge",
        source: BURST_MERGE_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "cube_lut",
        entry_point: "cube_lut",
        source: CUBE_LUT_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "icc_softproof",
        entry_point: "icc_softproof",
        source: ICC_SOFTPROOF_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "sharpen",
        entry_point: "sharpen",
        source: SHARPEN_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "rgba_mega",
        entry_point: "rgba_mega",
        source: RGBA_MEGA_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "sharpen_mega",
        entry_point: "sharpen_mega",
        source: SHARPEN_MEGA_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "style_pointwise",
        entry_point: "style_pointwise",
        source: STYLE_POINTWISE_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "style_spatial",
        entry_point: "style_spatial",
        source: STYLE_SPATIAL_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "geometry_warp",
        entry_point: "geometry_warp",
        source: GEOMETRY_WARP_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "display_export",
        entry_point: "display_export",
        source: DISPLAY_EXPORT_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "m26_pointwise_grade",
        entry_point: "m26_pointwise_grade",
        source: M26_POINTWISE_GRADE_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "m26_blend_mask",
        entry_point: "m26_blend_mask",
        source: M26_BLEND_MASK_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "m26_spatial_fx",
        entry_point: "m26_spatial_fx",
        source: M26_SPATIAL_FX_WGSL,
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
    ShaderDescriptor {
        name: "sharpen_direct",
        entry_point: "sharpen",
        source: SHARPEN_DIRECT_WGSL,
        workgroup_size: [WORKGROUP_EDGE_2D, WORKGROUP_EDGE_2D, 1],
    },
    ShaderDescriptor {
        name: "sharpen_mega_direct",
        entry_point: "sharpen_mega",
        source: SHARPEN_MEGA_DIRECT_WGSL,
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
        let expected: [(&str, usize, bool); 41] = [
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
            ("hot_pixel", 3, false),
            ("bayer_rcd", 4, false),
            ("bayer_amaze", 5, false),
            ("guided_highlight", 4, false),
            ("defringe", 4, true),
            ("xtrans_directional", 4, false),
            ("xtrans_markesteijn", 5, false),
            ("dcp_transform", 4, false),
            ("burst_align", 5, true),
            ("burst_merge", 7, false),
            ("cube_lut", 4, false),
            ("icc_softproof", 5, false),
            ("sharpen", 5, true),
            ("rgba_mega", 4, false),
            ("sharpen_mega", 5, true),
            ("style_pointwise", 4, false),
            ("style_spatial", 5, false),
            ("geometry_warp", 3, false),
            ("display_export", 3, false),
            ("m26_pointwise_grade", 4, false),
            ("m26_blend_mask", 5, false),
            ("m26_spatial_fx", 7, true),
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
        let expected_direct = [
            ("convolve_h_direct", 4usize),
            ("convolve_v_direct", 4),
            ("sharpen_direct", 5),
            ("sharpen_mega_direct", 5),
        ];
        assert_eq!(SOFTWARE_DIRECT_SHADERS.len(), expected_direct.len());
        for (desc, &(exp_name, exp_bindings)) in
            SOFTWARE_DIRECT_SHADERS.iter().zip(&expected_direct)
        {
            assert_eq!(desc.name, exp_name);
            let s = validate_wgsl(desc.name, desc.source).expect("direct shader valid");
            assert_eq!(s.global_binding_count, exp_bindings, "{exp_name} bindings");
            assert_eq!(s.workgroup_storage_bytes, 0);
            assert!(!desc.source.contains("workgroupBarrier"));
        }
        let sm = validate_wgsl("sharpen_mega", SHARPEN_MEGA_WGSL).expect("sharpen_mega valid");
        assert_eq!(sm.workgroup_storage_bytes, 14_500);
        let tuned_mega = specialize_pointwise_workgroup("rgba_mega", RGBA_MEGA_WGSL, [32, 16])
            .expect("rgba_mega specializes cleanly for Apple [32, 16]");
        assert!(tuned_mega.contains("@compute @workgroup_size(32, 16, 1)"));
        for (name, src, wg) in [
            ("style_pointwise", STYLE_POINTWISE_WGSL, [32, 16]),
            ("style_pointwise", STYLE_POINTWISE_WGSL, [8, 8]),
            ("style_spatial", STYLE_SPATIAL_WGSL, [32, 8]),
            ("style_spatial", STYLE_SPATIAL_WGSL, [32, 16]),
            ("style_spatial", STYLE_SPATIAL_WGSL, [8, 8]),
            ("geometry_warp", GEOMETRY_WARP_WGSL, [16, 16]),
            ("geometry_warp", GEOMETRY_WARP_WGSL, [8, 8]),
            ("display_export", DISPLAY_EXPORT_WGSL, [32, 16]),
            ("display_export", DISPLAY_EXPORT_WGSL, [8, 8]),
            ("m26_pointwise_grade", M26_POINTWISE_GRADE_WGSL, [32, 16]),
            ("m26_pointwise_grade", M26_POINTWISE_GRADE_WGSL, [8, 8]),
            ("m26_blend_mask", M26_BLEND_MASK_WGSL, [32, 16]),
            ("m26_blend_mask", M26_BLEND_MASK_WGSL, [8, 8]),
        ] {
            let tuned = specialize_pointwise_workgroup(name, src, wg)
                .unwrap_or_else(|e| panic!("{name} [{}, {}]: {e}", wg[0], wg[1]));
            assert!(tuned.contains(&format!(
                "@compute @workgroup_size({}, {}, 1)",
                wg[0], wg[1]
            )));
        }
    }

    #[test]
    fn every_builtin_wgsl_shader_translates_cleanly_to_metal_msl() {
        use naga::back::msl::{
            BindTarget, BindingMap, EntryPointResourceMap, EntryPointResources, Options,
            PipelineOptions, write_string,
        };

        for lang_version in [(2, 3), (3, 0)] {
            for desc in ALL_SHADERS
                .iter()
                .chain(SOFTWARE_DIRECT_SHADERS.iter())
                .chain(crate::tensor::ALL_TENSOR_SHADERS.iter())
            {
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

    #[test]
    fn style_geom_display_specialized_workgroups_translate_to_metal_msl_families() {
        use naga::back::msl::{
            BindTarget, BindingMap, EntryPointResourceMap, EntryPointResources, Options,
            PipelineOptions, write_string,
        };

        let cases = [
            (
                "style_pointwise",
                STYLE_POINTWISE_WGSL,
                &[[8, 8], [16, 16], [32, 16]][..],
            ),
            (
                "style_spatial",
                STYLE_SPATIAL_WGSL,
                &[[8, 8], [16, 16], [32, 8], [32, 16]][..],
            ),
            ("geometry_warp", GEOMETRY_WARP_WGSL, &[[8, 8], [16, 16]][..]),
            (
                "display_export",
                DISPLAY_EXPORT_WGSL,
                &[[8, 8], [16, 16], [32, 16]][..],
            ),
        ];
        // Apple7 (2.3), Apple8 (3.0), Apple9 (3.1), Apple10 (3.2).
        for &(name, src, wgs) in &cases {
            for &wg in wgs {
                let spec = specialize_pointwise_workgroup(name, src, wg)
                    .unwrap_or_else(|e| panic!("{name} {wg:?} specialize failed: {e}"));
                let module = wgsl::parse_str(&spec).unwrap();
                let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
                let info = validator.validate(&module).unwrap();
                assert_eq!(module.entry_points[0].workgroup_size, [wg[0], wg[1], 1]);
                let mut resources = BindingMap::default();
                for (_, gv) in module.global_variables.iter() {
                    if let Some(rb) = gv.binding {
                        let mutable = matches!(
                            gv.space,
                            naga::AddressSpace::Storage { access }
                                if access.contains(naga::StorageAccess::STORE)
                        );
                        resources.insert(
                            rb,
                            BindTarget {
                                buffer: Some(u8::try_from(rb.binding).unwrap()),
                                mutable,
                                ..BindTarget::default()
                            },
                        );
                    }
                }
                let mut per_entry_point_map = EntryPointResourceMap::default();
                per_entry_point_map.insert(
                    name.to_string(),
                    EntryPointResources {
                        resources,
                        immediates_buffer: None,
                        sizes_buffer: Some(30),
                    },
                );
                for lang_version in [(2, 3), (3, 0), (3, 1), (3, 2)] {
                    let options = Options {
                        lang_version,
                        per_entry_point_map: per_entry_point_map.clone(),
                        fake_missing_bindings: false,
                        zero_initialize_workgroup_memory: true,
                        force_loop_bounding: true,
                        ..Options::default()
                    };
                    let pipeline_options = PipelineOptions {
                        entry_point: Some((naga::ShaderStage::Compute, name.to_string())),
                        ..PipelineOptions::default()
                    };
                    let (msl, tr) = write_string(&module, &info, &options, &pipeline_options)
                        .unwrap_or_else(|e| {
                            panic!(
                                "{name} {wg:?} MSL {}.{} failed: {e}",
                                lang_version.0, lang_version.1
                            )
                        });
                    assert!(msl.contains("kernel void "));
                    assert_eq!(tr.entry_point_names.len(), 1);
                    assert!(tr.entry_point_names[0].is_ok());
                }
            }
        }
    }
}
