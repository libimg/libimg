//! Static WGSL compute shaders and baseline-WebGPU `naga` validation.

use libimg_core::{ImgError, ImgResult};
use naga::valid::{Capabilities, ValidationFlags, Validator};

/// Canonical 2D compute workgroup edge (`16x16 = 256` invocations per workgroup).
pub const WORKGROUP_EDGE_2D: u32 = 16;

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

/// Separable 1D horizontal convolution over `array<vec4<f32>>`.
///
/// `params.dims`: `(width, height, radius, border_mode)` where `border_mode` is
/// `0 = Clamp`, `1 = Zero`, `2 = Reflect` (`weights` holds `2 * radius + 1` taps).
pub const CONVOLVE_H_WGSL: &str = r#"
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
    let radius = i32(params.dims.z);
    let taps = params.dims.z * 2u + 1u;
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

/// Separable 1D vertical convolution over `array<vec4<f32>>`.
///
/// `params.dims`: `(width, height, radius, border_mode)` where `border_mode` is
/// `0 = Clamp`, `1 = Zero`, `2 = Reflect` (`weights` holds `2 * radius + 1` taps).
pub const CONVOLVE_V_WGSL: &str = r#"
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
    let radius = i32(params.dims.z);
    let taps = params.dims.z * 2u + 1u;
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
];

/// Summary of a WGSL compute module that passed `naga` parsing and strict WebGPU validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedShader {
    pub name: String,
    pub entry_points: Vec<String>,
    pub workgroup_sizes: Vec<[u32; 3]>,
    pub global_binding_count: usize,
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

    Ok(ValidatedShader {
        name: name.to_string(),
        entry_points,
        workgroup_sizes,
        global_binding_count,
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
        out.push(validated);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::front::wgsl;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    #[test]
    fn every_builtin_wgsl_shader_passes_strict_naga_validation() {
        let expected_names = [
            "rgba_u8_to_f32",
            "opchain",
            "masked_lerp_rgba_f32",
            "convolve_h",
            "convolve_v",
            "rgba_f32_to_u8",
        ];
        assert_eq!(ALL_SHADERS.len(), expected_names.len());

        for (desc, &expected_name) in ALL_SHADERS.iter().zip(&expected_names) {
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
        assert_eq!(summary.len(), expected_names.len());
        assert_eq!(summary[0].global_binding_count, 3); // rgba_u8_to_f32
        assert_eq!(summary[1].global_binding_count, 3); // opchain
        assert_eq!(summary[2].global_binding_count, 7); // masked_lerp_rgba_f32
        assert_eq!(summary[3].global_binding_count, 4); // convolve_h
        assert_eq!(summary[4].global_binding_count, 4); // convolve_v
        assert_eq!(summary[5].global_binding_count, 3); // rgba_f32_to_u8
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
