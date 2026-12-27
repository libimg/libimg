//! Pure 3×3 matrix math, ICC.1 fixed-point codecs, Bradford chromatic adaptation,
//! PCSXYZ/PCSLAB conversions (ICC.1:2022 §6.3.4, Annex A, Annex E), and ITU-T H.273
//! (CICP) colorimetry definitions.

use libimg_core::{ImgError, ImgResult};

/// ICC.1:2022 §7.2.16 PCS illuminant D50 tristimulus values (`X = 0.9642, Y = 1.0, Z = 0.8249`).
pub(super) const D50_XYZ: [f64; 3] = [0.9642, 1.0, 0.8249];

/// ICC.1:2022 §7.2.16 PCS illuminant D50 encoded as `s15Fixed16Number` words.
pub(super) const D50_S15: [i32; 3] = [0x0000_F6D6, 0x0001_0000, 0x0000_D32D];

/// `3×3` identity matrix in `f64`.
pub(super) const MAT3_IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// ICC.1:2022 Annex E (eq. E.1) linearized Bradford cone-response matrix.
const BRADFORD: [[f64; 3]; 3] = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// Scale converting normalized `[0, 1]` `u1Fixed15` PCSXYZ LUT samples to CIE XYZ
/// (`0x8000` -> `1.0`, `0xFFFF` -> `1 + 32767/32768`, ICC.1:2022 §6.3.4.2).
pub(super) const PCS_XYZ_FROM_NORM: f32 = 65535.0 / 32768.0;
/// Inverse of [`PCS_XYZ_FROM_NORM`].
pub(super) const PCS_XYZ_TO_NORM: f32 = 32768.0 / 65535.0;

/// Scale converting legacy ICC v2 16-bit `lut16Type` normalized Lab (`0xFF00` = max)
/// to ICC v4 normalized Lab (`0xFFFF` = max), per ICC.1:2022 §10.11.
pub(super) const LAB_V2_TO_V4: f32 = 65535.0 / 65280.0;
/// Inverse of [`LAB_V2_TO_V4`].
pub(super) const LAB_V4_TO_V2: f32 = 65280.0 / 65535.0;

/// CIE 1976 Lab threshold `ε = (6/29)^3 = 216/24389` (ICC.1:2022 Annex A).
const LAB_EPSILON: f32 = 216.0 / 24389.0;
/// CIE 1976 Lab linear slope `κ = (29/3)^3 = 24389/27`.
const LAB_KAPPA: f32 = 24389.0 / 27.0;
/// `6 / 29` threshold in `f(t)` space for inverse Lab.
const LAB_DELTA: f32 = 6.0 / 29.0;

/// CIE 1931 `(x, y)` chromaticity coordinates for RGB primaries and white point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Chromaticities {
    pub r: (f64, f64),
    pub g: (f64, f64),
    pub b: (f64, f64),
    pub w: (f64, f64),
}

/// IEC 61966-2-1 sRGB / ITU-R BT.709 (D65).
pub(super) const CHROM_SRGB: Chromaticities = Chromaticities {
    r: (0.64, 0.33),
    g: (0.30, 0.60),
    b: (0.15, 0.06),
    w: (0.3127, 0.3290),
};

/// SMPTE EG 432-1 Display P3 (D65).
pub(super) const CHROM_DISPLAY_P3: Chromaticities = Chromaticities {
    r: (0.68, 0.32),
    g: (0.265, 0.69),
    b: (0.15, 0.06),
    w: (0.3127, 0.3290),
};

/// Adobe RGB (1998) (D65).
pub(super) const CHROM_ADOBE_RGB: Chromaticities = Chromaticities {
    r: (0.64, 0.33),
    g: (0.21, 0.71),
    b: (0.15, 0.06),
    w: (0.3127, 0.3290),
};

/// ISO 22028-2 ROMM RGB / ProPhoto RGB (D50).
pub(super) const CHROM_PRO_PHOTO_RGB: Chromaticities = Chromaticities {
    r: (0.7347, 0.2653),
    g: (0.1596, 0.8404),
    b: (0.0366, 0.0001),
    w: (0.3457, 0.3585),
};

/// ITU-R BT.2020 / BT.2100 (D65).
pub(super) const CHROM_BT2020: Chromaticities = Chromaticities {
    r: (0.708, 0.292),
    g: (0.170, 0.797),
    b: (0.131, 0.046),
    w: (0.3127, 0.3290),
};

/// ITU-T H.273 Table 2 `ColourPrimaries` with defined RGB/XYZ colorimetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum CicpPrimaries {
    Bt709 = 1,
    Bt470M = 4,
    Bt470Bg = 5,
    Bt601 = 6,
    Smpte240 = 7,
    GenericFilm = 8,
    Bt2020 = 9,
    Xyz = 10,
    Smpte431 = 11,
    Smpte432 = 12,
    Ebu3213 = 22,
}

impl CicpPrimaries {
    pub(super) const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Bt709),
            4 => Some(Self::Bt470M),
            5 => Some(Self::Bt470Bg),
            6 => Some(Self::Bt601),
            7 => Some(Self::Smpte240),
            8 => Some(Self::GenericFilm),
            9 => Some(Self::Bt2020),
            10 => Some(Self::Xyz),
            11 => Some(Self::Smpte431),
            12 => Some(Self::Smpte432),
            22 => Some(Self::Ebu3213),
            _ => None,
        }
    }

    /// Return `(rgb_to_xyz_native, native_white_xyz)`.
    pub(super) fn to_xyz_and_white(self) -> Option<([[f64; 3]; 3], [f64; 3])> {
        let chrom = match self {
            Self::Bt709 => CHROM_SRGB,
            Self::Bt470M => Chromaticities {
                r: (0.67, 0.33),
                g: (0.21, 0.71),
                b: (0.14, 0.08),
                w: (0.310, 0.316),
            },
            Self::Bt470Bg => Chromaticities {
                r: (0.64, 0.33),
                g: (0.29, 0.60),
                b: (0.15, 0.06),
                w: (0.3127, 0.3290),
            },
            Self::Bt601 | Self::Smpte240 => Chromaticities {
                r: (0.630, 0.340),
                g: (0.310, 0.595),
                b: (0.155, 0.070),
                w: (0.3127, 0.3290),
            },
            Self::GenericFilm => Chromaticities {
                r: (0.681, 0.319),
                g: (0.243, 0.692),
                b: (0.145, 0.049),
                w: (0.310, 0.316),
            },
            Self::Bt2020 => CHROM_BT2020,
            // SMPTE ST 428-1: CIE 1931 XYZ primaries (1,0), (0,1), (0,0), illuminant E (1/3,1/3).
            Self::Xyz => return Some((MAT3_IDENTITY, [1.0, 1.0, 1.0])),
            Self::Smpte431 => Chromaticities {
                r: (0.680, 0.320),
                g: (0.265, 0.690),
                b: (0.150, 0.060),
                w: (0.314, 0.351),
            },
            Self::Smpte432 => CHROM_DISPLAY_P3,
            Self::Ebu3213 => Chromaticities {
                r: (0.630, 0.340),
                g: (0.295, 0.605),
                b: (0.155, 0.077),
                w: (0.3127, 0.3290),
            },
        };
        primaries_to_xyz(&chrom)
    }
}

/// ITU-T H.273 Table 3 `TransferCharacteristics` with defined transfer curves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum CicpTransfer {
    Bt709 = 1,
    Bt470M = 4,
    Bt470Bg = 5,
    Bt601 = 6,
    Smpte240 = 7,
    Linear = 8,
    Log100 = 9,
    Log100Sqrt10 = 10,
    Iec61966_2_4 = 11,
    Bt1361 = 12,
    Srgb = 13,
    Bt2020_10 = 14,
    Bt2020_12 = 15,
    Smpte2084Pq = 16,
    Smpte428 = 17,
    Hlg = 18,
}

impl CicpTransfer {
    pub(super) const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Bt709),
            4 => Some(Self::Bt470M),
            5 => Some(Self::Bt470Bg),
            6 => Some(Self::Bt601),
            7 => Some(Self::Smpte240),
            8 => Some(Self::Linear),
            9 => Some(Self::Log100),
            10 => Some(Self::Log100Sqrt10),
            11 => Some(Self::Iec61966_2_4),
            12 => Some(Self::Bt1361),
            13 => Some(Self::Srgb),
            14 => Some(Self::Bt2020_10),
            15 => Some(Self::Bt2020_12),
            16 => Some(Self::Smpte2084Pq),
            17 => Some(Self::Smpte428),
            18 => Some(Self::Hlg),
            _ => None,
        }
    }

    /// Decode normalized non-linear signal `v` in `[0, 1]` to linear light.
    pub(super) fn to_linear(self, v: f64) -> f64 {
        let x = sanitize_unit_f64(v);
        let y = match self {
            Self::Bt709
            | Self::Bt601
            | Self::Iec61966_2_4
            | Self::Bt1361
            | Self::Bt2020_10
            | Self::Bt2020_12 => {
                const ALPHA: f64 = 1.099_296_826_809_44;
                const BETA: f64 = 0.018_053_968_510_807;
                if x < 4.5 * BETA {
                    x / 4.5
                } else {
                    ((x + (ALPHA - 1.0)) / ALPHA).powf(1.0 / 0.45)
                }
            }
            Self::Bt470M => x.powf(2.2),
            Self::Bt470Bg => x.powf(2.8),
            Self::Smpte240 => {
                const ALPHA: f64 = 1.1115;
                const BETA: f64 = 0.0228;
                if x < 4.0 * BETA {
                    x / 4.0
                } else {
                    ((x + (ALPHA - 1.0)) / ALPHA).powf(1.0 / 0.45)
                }
            }
            Self::Linear => x,
            Self::Log100 => {
                if x <= 0.0 {
                    0.0
                } else {
                    10.0_f64.powf(2.0 * (x - 1.0))
                }
            }
            Self::Log100Sqrt10 => {
                if x <= 0.0 {
                    0.0
                } else {
                    10.0_f64.powf(2.5 * (x - 1.0))
                }
            }
            Self::Srgb => {
                if x <= 0.04045 {
                    x / 12.92
                } else {
                    ((x + 0.055) / 1.055).powf(2.4)
                }
            }
            Self::Smpte2084Pq => {
                const M1: f64 = 2610.0 / 16384.0;
                const M2: f64 = (2523.0 / 4096.0) * 128.0;
                const C1: f64 = 3424.0 / 4096.0;
                const C2: f64 = (2413.0 / 4096.0) * 32.0;
                const C3: f64 = (2392.0 / 4096.0) * 32.0;
                if x <= 0.0 {
                    0.0
                } else {
                    let vp = x.powf(1.0 / M2);
                    let num = (vp - C1).max(0.0);
                    let den = C2 - C3 * vp;
                    if den <= 0.0 {
                        1.0
                    } else {
                        (num / den).powf(1.0 / M1)
                    }
                }
            }
            Self::Smpte428 => x.powf(2.6) * (52.37 / 48.0),
            Self::Hlg => {
                // ITU-R BT.2100-2 Table 5 inverse OETF with nominal 1000 cd/m^2 display-referred
                // system gamma (1.2) matching the display-referred ICC PCS.
                const A: f64 = 0.178_832_77;
                const B: f64 = 1.0 - 4.0 * A;
                // 0.5 - A * ln(4 * A)
                const C: f64 = 0.559_910_73;
                const SYSTEM_GAMMA: f64 = 1.2;
                let scene = if x <= 0.5 {
                    (x * x) / 3.0
                } else {
                    (((x - C) / A).exp() + B) / 12.0
                };
                scene.max(0.0).powf(SYSTEM_GAMMA)
            }
        };
        if y.is_finite() { y.max(0.0) } else { 0.0 }
    }

    /// Encode normalized linear light `l` in `[0, 1]` to non-linear signal in `[0, 1]`.
    pub(super) fn encode_linear(self, l: f64) -> f64 {
        let x = sanitize_unit_f64(l);
        let y = match self {
            Self::Bt709
            | Self::Bt601
            | Self::Iec61966_2_4
            | Self::Bt1361
            | Self::Bt2020_10
            | Self::Bt2020_12 => {
                const ALPHA: f64 = 1.099_296_826_809_44;
                const BETA: f64 = 0.018_053_968_510_807;
                if x < BETA {
                    4.5 * x
                } else {
                    ALPHA * x.powf(0.45) - (ALPHA - 1.0)
                }
            }
            Self::Bt470M => x.powf(1.0 / 2.2),
            Self::Bt470Bg => x.powf(1.0 / 2.8),
            Self::Smpte240 => {
                const ALPHA: f64 = 1.1115;
                const BETA: f64 = 0.0228;
                if x < BETA {
                    4.0 * x
                } else {
                    ALPHA * x.powf(0.45) - (ALPHA - 1.0)
                }
            }
            Self::Linear => x,
            Self::Log100 => {
                if x < 0.01 {
                    0.0
                } else {
                    1.0 + x.log10() / 2.0
                }
            }
            Self::Log100Sqrt10 => {
                // sqrt(10) / 1000 = 10^(-2.5)
                const CUT: f64 = 0.003_162_277_660_168_379_4;
                if x < CUT { 0.0 } else { 1.0 + x.log10() / 2.5 }
            }
            Self::Srgb => {
                if x <= 0.003_130_8 {
                    12.92 * x
                } else {
                    1.055 * x.powf(1.0 / 2.4) - 0.055
                }
            }
            Self::Smpte2084Pq => {
                const M1: f64 = 2610.0 / 16384.0;
                const M2: f64 = (2523.0 / 4096.0) * 128.0;
                const C1: f64 = 3424.0 / 4096.0;
                const C2: f64 = (2413.0 / 4096.0) * 32.0;
                const C3: f64 = (2392.0 / 4096.0) * 32.0;
                if x <= 0.0 {
                    0.0
                } else {
                    let lp = x.powf(M1);
                    ((C1 + C2 * lp) / (1.0 + C3 * lp)).powf(M2)
                }
            }
            Self::Smpte428 => (x * (48.0 / 52.37)).powf(1.0 / 2.6),
            Self::Hlg => {
                // Inverse of ITU-R BT.2100-2 Table 5 nominal 1000 cd/m^2 system gamma (1.2) + OETF.
                const A: f64 = 0.178_832_77;
                const B: f64 = 1.0 - 4.0 * A;
                const C: f64 = 0.559_910_73;
                const INV_SYSTEM_GAMMA: f64 = 1.0 / 1.2;
                let scene = x.powf(INV_SYSTEM_GAMMA);
                if scene <= 1.0 / 12.0 {
                    (3.0 * scene).sqrt()
                } else {
                    A * (12.0 * scene - B).ln() + C
                }
            }
        };
        sanitize_unit_f64(y)
    }

    /// Returns `true` when the inverse (linear -> encoded) curve has a very steep slope near zero
    /// where a uniform or `sqrt`-indexed LUT benefits from exact evaluation at tiny inputs.
    pub(super) const fn is_steep_near_zero(self) -> bool {
        matches!(
            self,
            Self::Smpte2084Pq
                | Self::Hlg
                | Self::Bt470M
                | Self::Bt470Bg
                | Self::Smpte428
                | Self::Log100
                | Self::Log100Sqrt10
        )
    }
}

/// Validate an ITU-T H.273 Table 4 `MatrixCoefficients` code (0..=14, excluding reserved 3).
pub(super) const fn is_valid_cicp_matrix_coefficients(code: u8) -> bool {
    matches!(code, 0..=2 | 4..=14)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn sanitize_unit(v: f32) -> f32 {
    // Non-nested form lowers to branchless `maxss` + `minss` and maps NaN, -0.0, and <0 to +0.0.
    let lo = if v > 0.0 { v } else { 0.0 };
    if lo < 1.0 { lo } else { 1.0 }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn clamp_nonneg(v: f32, max: f32) -> f32 {
    let lo = if v > 0.0 { v } else { 0.0 };
    if lo < max { lo } else { max }
}

/// Split `scaled` (clamped to `[0.0, last]`, with `1 <= last < 2^22`) into `(idx, frac)` with
/// `idx <= last - 1` and `frac in [0.0, 1.0]`, without branches or saturating `f32 -> usize`
/// casts. Uses IEEE-754 `1.5 * 2^23` (`0x4b40_0000`) mantissa biasing so `(s - 0.5) + BIAS` stays
/// strictly inside `[2^23, 2^24)` (ULP = `1.0` on both sides of `BIAS`) and rounds to `floor(s)`
/// (or `s - 1` at exact odd integers, where `frac == 1.0` hits the same sample).
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn split_index_frac(scaled: f32, last: usize) -> (usize, f32) {
    const BIAS: f32 = 12_582_912.0;
    const BIAS_BITS: u32 = 0x4b40_0000;
    let s = clamp_nonneg(scaled, last as f32);
    let max_idx = last - 1;
    let b = ((s - 0.5) + BIAS).min(BIAS + (max_idx as f32));
    let idx = (b.to_bits().wrapping_sub(BIAS_BITS) as usize).min(max_idx);
    (idx, s - (b - BIAS))
}

#[inline]
pub(super) fn sanitize_unit_f64(v: f64) -> f64 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

/// Decode an ICC `s15Fixed16Number` (ICC.1:2022 §4.6) from 4 big-endian bytes.
#[inline]
pub(super) fn decode_s15_fixed16(b: [u8; 4]) -> f64 {
    f64::from(i32::from_be_bytes(b)) / 65536.0
}

/// Encode an `f64` as an ICC `s15Fixed16Number` (ICC.1:2022 §4.6).
pub(super) fn encode_s15_fixed16(v: f64) -> ImgResult<i32> {
    if !v.is_finite() {
        return Err(ImgError::malformed(
            "non-finite value cannot be encoded as ICC s15Fixed16Number",
            None,
        ));
    }
    let scaled = (v * 65536.0).round();
    if scaled < f64::from(i32::MIN) || scaled > f64::from(i32::MAX) {
        return Err(ImgError::overflow("icc_encode_s15_fixed16", None, None));
    }
    Ok(scaled as i32)
}

/// Decode an ICC `u8Fixed8Number` (ICC.1:2022 §4.8) from a big-endian `u16`.
#[inline]
pub(super) fn decode_u8_fixed8(raw: u16) -> f64 {
    f64::from(raw) / 256.0
}

/// Multiply two `3×3` row-major `f64` matrices (`a * b`).
#[inline]
pub(super) fn mul_mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

/// Multiply a `3×3` row-major `f64` matrix by a 3-vector.
#[inline]
pub(super) fn mul_mat3_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Multiply a `3×3` row-major `f32` matrix by a 3-vector.
#[inline]
pub(super) fn mul_mat3_vec_f32(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Narrow a `3×3` `f64` matrix to `f32`.
#[inline]
pub(super) fn mat3_to_f32(m: &[[f64; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
    ]
}

/// Assemble a `3×3` RGB-to-XYZ matrix from `(r, g, b)` column vectors.
#[inline]
pub(super) const fn mat3_from_cols(r: [f64; 3], g: [f64; 3], b: [f64; 3]) -> [[f64; 3]; 3] {
    [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]]
}

/// Check whether a `3×3` matrix is finite and non-singular, returning its inverse.
pub(super) fn invert_mat3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv = [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];
    if is_mat3_finite(&inv) {
        Some(inv)
    } else {
        None
    }
}

#[inline]
pub(super) fn is_mat3_finite(m: &[[f64; 3]; 3]) -> bool {
    m.iter().all(|row| row.iter().all(|v| v.is_finite()))
}

#[inline]
pub(super) fn is_mat3_identity(m: &[[f64; 3]; 3], eps: f64) -> bool {
    for (r, row) in m.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            let target = if r == c { 1.0 } else { 0.0 };
            if (val - target).abs() > eps {
                return false;
            }
        }
    }
    true
}

/// Check whether two XYZ vectors agree within `eps` on every component.
#[inline]
pub(super) fn xyz_close(a: [f64; 3], b: [f64; 3], eps: f64) -> bool {
    (a[0] - b[0]).abs() <= eps && (a[1] - b[1]).abs() <= eps && (a[2] - b[2]).abs() <= eps
}

/// Convert CIE `(x, y)` chromaticity with `Y = 1.0` to CIE XYZ.
#[inline]
pub(super) fn xy_to_xyz(xy: (f64, f64)) -> Option<[f64; 3]> {
    let (x, y) = xy;
    if !x.is_finite() || !y.is_finite() || y.abs() < 1e-12 {
        return None;
    }
    Some([x / y, 1.0, (1.0 - x - y) / y])
}

/// Derive the native RGB-to-XYZ matrix and white-point XYZ from CIE `(x, y)` chromaticities.
pub(super) fn primaries_to_xyz(c: &Chromaticities) -> Option<([[f64; 3]; 3], [f64; 3])> {
    let r = xy_to_xyz(c.r)?;
    let g = xy_to_xyz(c.g)?;
    let b = xy_to_xyz(c.b)?;
    let w = xy_to_xyz(c.w)?;
    let p = mat3_from_cols(r, g, b);
    let p_inv = invert_mat3(&p)?;
    let s = mul_mat3_vec(&p_inv, w);
    let m = [
        [r[0] * s[0], g[0] * s[1], b[0] * s[2]],
        [r[1] * s[0], g[1] * s[1], b[1] * s[2]],
        [r[2] * s[0], g[2] * s[1], b[2] * s[2]],
    ];
    Some((m, w))
}

/// Compute the ICC.1 Annex E Bradford chromatic adaptation matrix from `src_wp` to `dst_wp`.
pub(super) fn bradford_adapt(src_wp: [f64; 3], dst_wp: [f64; 3]) -> Option<[[f64; 3]; 3]> {
    if xyz_close(src_wp, dst_wp, 1e-12) {
        return Some(MAT3_IDENTITY);
    }
    let bfd_inv = invert_mat3(&BRADFORD)?;
    let src_cone = mul_mat3_vec(&BRADFORD, src_wp);
    let dst_cone = mul_mat3_vec(&BRADFORD, dst_wp);
    for i in 0..3 {
        if !src_cone[i].is_finite() || !dst_cone[i].is_finite() || src_cone[i].abs() < 1e-9 {
            return None;
        }
    }
    let scale = [
        [dst_cone[0] / src_cone[0], 0.0, 0.0],
        [0.0, dst_cone[1] / src_cone[1], 0.0],
        [0.0, 0.0, dst_cone[2] / src_cone[2]],
    ];
    let cat = mul_mat3(&bfd_inv, &mul_mat3(&scale, &BRADFORD));
    if is_mat3_finite(&cat) {
        Some(cat)
    } else {
        None
    }
}

/// Row-major `3×3` `f64` matrix.
pub(super) type Mat3 = [[f64; 3]; 3];

/// Derive D50-adapted RGB colorants `(r, g, b)` and optional Bradford `chad` matrix from
/// `(rgb_to_xyz_native, native_white_xyz)`.
pub(super) fn adapt_rgb_to_d50(native: &Mat3, white: [f64; 3]) -> Option<(Mat3, Option<Mat3>)> {
    if xyz_close(white, D50_XYZ, 1e-4) {
        return Some((*native, None));
    }
    let chad = bradford_adapt(white, D50_XYZ)?;
    let adapted = mul_mat3(&chad, native);
    Some((adapted, Some(chad)))
}

/// Convert ICC v4 normalized PCSLAB `[0, 1]^3` (`L* = v0*100`, `a* = v1*255-128`,
/// `b* = v2*255-128`) to CIE XYZ relative to ICC D50.
#[inline]
pub(super) fn lab_v4_norm_to_xyz(lab: [f32; 3]) -> [f32; 3] {
    let l = lab[0] * 100.0;
    let a = lab[1] * 255.0 - 128.0;
    let b = lab[2] * 255.0 - 128.0;

    let fy = (l + 16.0) * (1.0 / 116.0);
    let fx = fy + a * (1.0 / 500.0);
    let fz = fy - b * (1.0 / 200.0);

    let xr = lab_f_inv(fx);
    let yr = if l > LAB_KAPPA * LAB_EPSILON {
        fy * fy * fy
    } else {
        l * (1.0 / LAB_KAPPA)
    };
    let zr = lab_f_inv(fz);

    [
        (xr * (D50_XYZ[0] as f32)).max(0.0),
        (yr * (D50_XYZ[1] as f32)).max(0.0),
        (zr * (D50_XYZ[2] as f32)).max(0.0),
    ]
}

#[inline]
fn lab_f_inv(t: f32) -> f32 {
    if t > LAB_DELTA {
        t * t * t
    } else {
        (116.0 * t - 16.0) * (1.0 / LAB_KAPPA)
    }
}

/// Convert CIE XYZ relative to ICC D50 to ICC v4 normalized PCSLAB clamped to `[0, 1]^3`.
#[inline]
pub(super) fn xyz_to_lab_v4_norm(xyz: [f32; 3]) -> [f32; 3] {
    let xr = (xyz[0] * (1.0 / D50_XYZ[0] as f32)).max(0.0);
    let yr = (xyz[1] * (1.0 / D50_XYZ[1] as f32)).max(0.0);
    let zr = (xyz[2] * (1.0 / D50_XYZ[2] as f32)).max(0.0);

    let fx = lab_f(xr);
    let fy = lab_f(yr);
    let fz = lab_f(zr);

    let l = 116.0 * fy - 16.0;
    let a = 500.0 * (fx - fy);
    let b = 200.0 * (fy - fz);

    [
        sanitize_unit(l * 0.01),
        sanitize_unit((a + 128.0) * (1.0 / 255.0)),
        sanitize_unit((b + 128.0) * (1.0 / 255.0)),
    ]
}

#[inline]
fn lab_f(t: f32) -> f32 {
    if t > LAB_EPSILON {
        t.cbrt()
    } else {
        (LAB_KAPPA * t + 16.0) * (1.0 / 116.0)
    }
}

/// Convert normalized `[0, 1]` `u1Fixed15` PCSXYZ to CIE XYZ.
#[inline]
pub(super) fn pcs_xyz_norm_to_xyz(v: [f32; 3]) -> [f32; 3] {
    [
        v[0] * PCS_XYZ_FROM_NORM,
        v[1] * PCS_XYZ_FROM_NORM,
        v[2] * PCS_XYZ_FROM_NORM,
    ]
}

/// Convert CIE XYZ to normalized `[0, 1]` `u1Fixed15` PCSXYZ.
#[inline]
pub(super) fn xyz_to_pcs_xyz_norm(v: [f32; 3]) -> [f32; 3] {
    [
        sanitize_unit(v[0] * PCS_XYZ_TO_NORM),
        sanitize_unit(v[1] * PCS_XYZ_TO_NORM),
        sanitize_unit(v[2] * PCS_XYZ_TO_NORM),
    ]
}

/// Convert legacy ICC v2 16-bit normalized Lab (`lut16Type`) to ICC v4 normalized Lab.
#[inline]
pub(super) fn lab_v2_to_v4_norm(v: [f32; 3]) -> [f32; 3] {
    [
        (v[0] * LAB_V2_TO_V4).clamp(0.0, 1.0),
        (v[1] * LAB_V2_TO_V4).clamp(0.0, 1.0),
        (v[2] * LAB_V2_TO_V4).clamp(0.0, 1.0),
    ]
}

/// Convert ICC v4 normalized Lab to legacy ICC v2 16-bit normalized Lab (`lut16Type`).
#[inline]
pub(super) fn lab_v4_to_v2_norm(v: [f32; 3]) -> [f32; 3] {
    [
        (v[0] * LAB_V4_TO_V2).clamp(0.0, 1.0),
        (v[1] * LAB_V4_TO_V2).clamp(0.0, 1.0),
        (v[2] * LAB_V4_TO_V2).clamp(0.0, 1.0),
    ]
}
