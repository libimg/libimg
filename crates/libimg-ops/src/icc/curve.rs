//! ICC.1:2022 tone reproduction curves (`curv` §10.6/10.7, `para` §10.18 types `0..=4`),
//! ITU-T H.273 CICP transfer curves, and budget-checked compiled 1D lookup curves.

use std::sync::Arc;

use libimg_core::ImgResult;

use crate::color::{linear_to_srgb_channel, srgb_to_linear_channel};

use super::LiveBudget;
use super::math::{
    CicpTransfer, clamp_nonneg, decode_u8_fixed8, sanitize_unit, sanitize_unit_f64,
    split_index_frac,
};

/// Number of intervals in a compiled 1D `f32` curve LUT (`4097` entries = `16,388` B, L1-resident).
pub(super) const CURVE_LUT_SEGMENTS: usize = 4096;
/// Total entry count of a compiled 1D `f32` curve LUT.
pub(super) const CURVE_LUT_LEN: usize = CURVE_LUT_SEGMENTS + 1;
/// Number of intervals in a fine inverse 1D `f32` LUT (`16,385` entries = `65,540` B, L2-resident;
/// keeps linear-to-sRGB interpolation error `< 1.2e-6` near the `0.0031308` toe).
pub(super) const FINE_LUT_SEGMENTS: usize = 16384;
/// Total entry count of a fine inverse 1D `f32` LUT.
pub(super) const FINE_LUT_LEN: usize = FINE_LUT_SEGMENTS + 1;
/// Threshold below which steep inverse curves evaluate analytically instead of indexing the LUT.
const STEEP_EXACT_CUTOFF: f32 = 1.0 / 256.0;

/// ICC.1:2022 §10.18 `parametricCurveType` function types `0..=4`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum ParametricCurve {
    /// Type 0: `Y = X^g`.
    Type0 { g: f64 },
    /// Type 1: `Y = (a*X + b)^g` for `X >= -b/a`, else `0`.
    Type1 { g: f64, a: f64, b: f64 },
    /// Type 2: `Y = (a*X + b)^g + c` for `X >= -b/a`, else `c`.
    Type2 { g: f64, a: f64, b: f64, c: f64 },
    /// Type 3: `Y = (a*X + b)^g` for `X >= d`, else `c*X`.
    Type3 {
        g: f64,
        a: f64,
        b: f64,
        c: f64,
        d: f64,
    },
    /// Type 4: `Y = (a*X + b)^g + e` for `X >= d`, else `c*X + f`.
    Type4 {
        g: f64,
        a: f64,
        b: f64,
        c: f64,
        d: f64,
        e: f64,
        f: f64,
    },
}

impl ParametricCurve {
    /// Standard IEC 61966-2-1 sRGB `para` type 3 curve.
    pub(super) const SRGB: Self = Self::Type3 {
        g: 2.4,
        a: 1.0 / 1.055,
        b: 0.055 / 1.055,
        c: 1.0 / 12.92,
        d: 0.04045,
    };

    /// Standard ITU-R BT.709 / BT.2020 `para` type 3 curve.
    pub(super) const BT2020: Self = Self::Type3 {
        g: 1.0 / 0.45,
        a: 1.0 / 1.099_296_826_809_44,
        b: 0.099_296_826_809_44 / 1.099_296_826_809_44,
        c: 1.0 / 4.5,
        d: 4.5 * 0.018_053_968_510_807,
    };

    /// Evaluate the parametric curve on `x` clamped to `[0, 1]`, returning `[0, 1]`.
    pub(super) fn eval(self, x: f64) -> f64 {
        let x = sanitize_unit_f64(x);
        let y = match self {
            Self::Type0 { g } => safe_pow(x, g),
            Self::Type1 { g, a, b } => {
                if a == 0.0 {
                    0.0
                } else {
                    let thresh = -b / a;
                    if x >= thresh {
                        safe_pow(a * x + b, g)
                    } else {
                        0.0
                    }
                }
            }
            Self::Type2 { g, a, b, c } => {
                if a == 0.0 {
                    c
                } else {
                    let thresh = -b / a;
                    if x >= thresh {
                        safe_pow(a * x + b, g) + c
                    } else {
                        c
                    }
                }
            }
            Self::Type3 { g, a, b, c, d } => {
                if x >= d {
                    safe_pow(a * x + b, g)
                } else {
                    c * x
                }
            }
            Self::Type4 {
                g,
                a,
                b,
                c,
                d,
                e,
                f,
            } => {
                if x >= d {
                    safe_pow(a * x + b, g) + e
                } else {
                    c * x + f
                }
            }
        };
        sanitize_unit_f64(y)
    }

    /// Returns `true` when this curve matches exact IEC 61966-2-1 sRGB within `1e-6`
    /// (tight enough for the `< 1e-6` polynomial fast path).
    pub(super) fn is_exact_srgb(self) -> bool {
        const EPS: f64 = 1e-6;
        match self {
            Self::Type3 { g, a, b, c, d } => {
                (g - 2.4).abs() <= EPS
                    && (a - 1.0 / 1.055).abs() <= EPS
                    && (b - 0.055 / 1.055).abs() <= EPS
                    && (c - 1.0 / 12.92).abs() <= EPS
                    && (d - 0.04045).abs() <= EPS
            }
            _ => false,
        }
    }

    /// Returns `true` when this curve is strictly invertible via the closed-form formula.
    fn has_analytic_inverse(self) -> bool {
        match self {
            Self::Type0 { g } => g.is_finite() && g > 1e-6,
            Self::Type1 { g, a, b } => g.is_finite() && g > 1e-6 && a > 1e-9 && b.is_finite(),
            Self::Type2 { g, a, b, c } => {
                g.is_finite() && g > 1e-6 && a > 1e-9 && b.is_finite() && c.is_finite()
            }
            Self::Type3 { g, a, b, c, d } => {
                if !(g.is_finite()
                    && g > 1e-6
                    && a > 1e-9
                    && c > 1e-9
                    && b.is_finite()
                    && d.is_finite())
                {
                    return false;
                }
                if d <= 0.0 || d >= 1.0 {
                    return true;
                }
                let y_lo = c * d;
                let y_hi = safe_pow(a * d + b, g);
                (y_hi - y_lo).abs() <= 2e-3 && a * d + b >= -1e-6
            }
            Self::Type4 {
                g,
                a,
                b,
                c,
                d,
                e,
                f,
            } => {
                if !(g.is_finite()
                    && g > 1e-6
                    && a > 1e-9
                    && c > 1e-9
                    && b.is_finite()
                    && d.is_finite()
                    && e.is_finite()
                    && f.is_finite())
                {
                    return false;
                }
                if d <= 0.0 || d >= 1.0 {
                    return true;
                }
                let y_lo = c * d + f;
                let y_hi = safe_pow(a * d + b, g) + e;
                (y_hi - y_lo).abs() <= 2e-3 && a * d + b >= -1e-6
            }
        }
    }

    /// Closed-form inverse for well-behaved monotonically increasing parametric curves.
    fn eval_inv_analytic(self, y: f64) -> f64 {
        let y = sanitize_unit_f64(y);
        let x = match self {
            Self::Type0 { g } => safe_pow(y, 1.0 / g),
            Self::Type1 { g, a, b } => {
                if y <= 0.0 {
                    0.0
                } else {
                    (safe_pow(y, 1.0 / g) - b) / a
                }
            }
            Self::Type2 { g, a, b, c } => {
                if y <= c {
                    0.0
                } else {
                    (safe_pow(y - c, 1.0 / g) - b) / a
                }
            }
            Self::Type3 { g, a, b, c, d } => {
                if d >= 1.0 {
                    y / c
                } else if d <= 0.0 {
                    if y <= 0.0 {
                        0.0
                    } else {
                        (safe_pow(y, 1.0 / g) - b) / a
                    }
                } else {
                    let y_d = c * d;
                    if y < y_d {
                        y / c
                    } else {
                        (safe_pow(y, 1.0 / g) - b) / a
                    }
                }
            }
            Self::Type4 {
                g,
                a,
                b,
                c,
                d,
                e,
                f,
            } => {
                if d >= 1.0 {
                    (y - f) / c
                } else if d <= 0.0 {
                    if y <= e {
                        0.0
                    } else {
                        (safe_pow(y - e, 1.0 / g) - b) / a
                    }
                } else {
                    let y_d = c * d + f;
                    if y < y_d {
                        (y - f) / c
                    } else if y > e {
                        (safe_pow(y - e, 1.0 / g) - b) / a
                    } else {
                        d
                    }
                }
            }
        };
        sanitize_unit_f64(x)
    }

    /// Returns `true` when the inverse has unbounded or very steep derivative near `y = 0`.
    const fn inverse_is_steep(self) -> bool {
        match self {
            Self::Type0 { g } => g > 1.05,
            Self::Type1 { g, .. } | Self::Type2 { g, .. } => g > 1.05,
            Self::Type3 { g, c, d, .. } | Self::Type4 { g, c, d, .. } => {
                (d <= 0.002 && g > 1.05) || c < 0.02
            }
        }
    }

    /// Return `(function_type, param_count, params_padded)`.
    pub(super) const fn to_raw_params(self) -> (u16, usize, [f64; 7]) {
        match self {
            Self::Type0 { g } => (0, 1, [g, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            Self::Type1 { g, a, b } => (1, 3, [g, a, b, 0.0, 0.0, 0.0, 0.0]),
            Self::Type2 { g, a, b, c } => (2, 4, [g, a, b, c, 0.0, 0.0, 0.0]),
            Self::Type3 { g, a, b, c, d } => (3, 5, [g, a, b, c, d, 0.0, 0.0]),
            Self::Type4 {
                g,
                a,
                b,
                c,
                d,
                e,
                f,
            } => (4, 7, [g, a, b, c, d, e, f]),
        }
    }
}

/// Parsed ICC tone reproduction curve (`curv` or `para`).
#[derive(Debug, Clone, PartialEq)]
pub(super) enum ToneCurve {
    /// `curv` with 0 entries (identity `Y = X`).
    Identity,
    /// `curv` with 1 entry (`u8Fixed8Number` gamma stored as raw `u16` for exact equality/encode).
    GammaU8Fixed8(u16),
    /// `curv` with `N >= 2` 16-bit entries (piecewise linear over `[0, 1]`).
    Table(Arc<Vec<u16>>),
    /// `para` types `0..=4`.
    Parametric(ParametricCurve),
}

impl ToneCurve {
    /// Evaluate `self` at `x` in `[0, 1]`, returning `[0, 1]`.
    pub(super) fn eval(&self, x: f64) -> f64 {
        let x = sanitize_unit_f64(x);
        match self {
            Self::Identity => x,
            Self::GammaU8Fixed8(raw) => safe_pow(x, decode_u8_fixed8(*raw)),
            Self::Table(tbl) => eval_u16_table_f64(tbl, x),
            Self::Parametric(p) => p.eval(x),
        }
    }

    pub(super) fn is_identity(&self) -> bool {
        match self {
            Self::Identity => true,
            Self::GammaU8Fixed8(256) => true,
            Self::Parametric(ParametricCurve::Type0 { g }) => (*g - 1.0).abs() <= 1e-12,
            Self::Table(t) => t.len() == 2 && t[0] == 0 && t[1] == 65535,
            _ => false,
        }
    }
}

/// Effective curve source: either a CICP transfer override or a parsed ICC [`ToneCurve`].
#[derive(Debug, Clone, Copy)]
pub(super) enum CurveSource<'a> {
    Cicp(CicpTransfer),
    Tone(&'a ToneCurve),
}

/// Optional exact analytic fallback used for tiny inputs `< STEEP_EXACT_CUTOFF` on steep
/// inverse curves (e.g. PQ, HLG, pure gamma `> 1.05`).
#[derive(Debug, Clone, Copy)]
pub(super) enum SteepFallback {
    None,
    CicpFromLinear(CicpTransfer),
    ParametricInv(ParametricCurve),
    GammaInv(f64),
}

/// Compiled, immutable, thread-safe 1D curve for fast per-pixel evaluation.
#[derive(Debug, Clone)]
pub(super) enum CompiledCurve {
    Identity,
    /// Uniformly sampled `CURVE_LUT_LEN` table over `[0, 1]` with linear interpolation.
    UniformLut(Arc<Vec<f32>>),
    /// Uniformly sampled `FINE_LUT_LEN` table over `[0, 1]` with linear interpolation (used for
    /// branchless, high-precision non-steep inverse curves such as linear-to-sRGB).
    FineLut(Arc<Vec<f32>>),
    /// `sqrt(x)`-indexed `CURVE_LUT_LEN` table over `[0, 1]` with linear interpolation, plus an
    /// optional exact analytic fallback near the steep knee (`x < STEEP_EXACT_CUTOFF`, or near
    /// `c` for `para` type 2).
    SqrtLut {
        table: Arc<Vec<f32>>,
        fallback: SteepFallback,
    },
    /// Exact reference to a small/raw `u8` 1D LUT (`lut8Type` 256-entry table) — zero extra alloc.
    TableU8 {
        data: Arc<Vec<u8>>,
        offset: usize,
        len: usize,
    },
    /// Exact reference to a `u16` 1D LUT (`lut16Type` or `curv` table) — zero extra alloc.
    TableU16 {
        data: Arc<Vec<u16>>,
        offset: usize,
        len: usize,
    },
}

impl CompiledCurve {
    /// Compile a forward (encoded -> linear, or LUT stage) curve under `live`.
    pub(super) fn compile_forward(
        src: CurveSource<'_>,
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Self> {
        match src {
            CurveSource::Cicp(CicpTransfer::Linear) => Ok(Self::Identity),
            CurveSource::Cicp(CicpTransfer::Srgb) => {
                build_srgb_to_linear_lut(live).map(Self::UniformLut)
            }
            CurveSource::Cicp(tc) => {
                let tbl = build_lut(live, |t| tc.to_linear(t) as f32)?;
                Ok(Self::UniformLut(tbl))
            }
            CurveSource::Tone(curve) => {
                if curve.is_identity() {
                    return Ok(Self::Identity);
                }
                match curve {
                    ToneCurve::Parametric(p) if p.is_exact_srgb() => {
                        build_srgb_to_linear_lut(live).map(Self::UniformLut)
                    }
                    ToneCurve::Table(data) => Ok(Self::TableU16 {
                        data: Arc::clone(data),
                        offset: 0,
                        len: data.len(),
                    }),
                    ToneCurve::GammaU8Fixed8(raw) if *raw < 256 && *raw > 0 => {
                        let g = f64::from(*raw) / 256.0;
                        let tbl = build_lut(live, |t| safe_pow(t * t, g) as f32)?;
                        Ok(Self::SqrtLut {
                            table: tbl,
                            fallback: SteepFallback::GammaInv(g),
                        })
                    }
                    ToneCurve::Parametric(ParametricCurve::Type0 { g })
                        if *g > 0.0 && *g < 0.95 =>
                    {
                        let g = *g;
                        let tbl = build_lut(live, |t| safe_pow(t * t, g) as f32)?;
                        Ok(Self::SqrtLut {
                            table: tbl,
                            fallback: SteepFallback::GammaInv(g),
                        })
                    }
                    other => {
                        let tbl = build_lut(live, |t| other.eval(t) as f32)?;
                        Ok(Self::UniformLut(tbl))
                    }
                }
            }
        }
    }

    /// Compile an inverse (linear -> encoded) curve under `live`.
    pub(super) fn compile_inverse(
        src: CurveSource<'_>,
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Self> {
        match src {
            CurveSource::Cicp(CicpTransfer::Linear) => Ok(Self::Identity),
            CurveSource::Cicp(CicpTransfer::Srgb) => {
                build_linear_to_srgb_lut(live).map(Self::FineLut)
            }
            CurveSource::Cicp(tc) => {
                if tc.is_steep_near_zero() {
                    let tbl = build_lut(live, |t| tc.encode_linear(t * t) as f32)?;
                    Ok(Self::SqrtLut {
                        table: tbl,
                        fallback: SteepFallback::CicpFromLinear(tc),
                    })
                } else {
                    let tbl = build_lut(live, |t| tc.encode_linear(t) as f32)?;
                    Ok(Self::UniformLut(tbl))
                }
            }
            CurveSource::Tone(curve) => {
                if curve.is_identity() {
                    return Ok(Self::Identity);
                }
                match curve {
                    ToneCurve::Parametric(p) if p.is_exact_srgb() => {
                        build_linear_to_srgb_lut(live).map(Self::FineLut)
                    }
                    ToneCurve::GammaU8Fixed8(raw) => {
                        let g = f64::from(*raw) / 256.0;
                        if g <= 0.0 {
                            let tbl = build_lut(live, |_| 0.0)?;
                            return Ok(Self::UniformLut(tbl));
                        }
                        let inv_g = 1.0 / g;
                        if g > 1.05 {
                            let tbl = build_lut(live, |t| safe_pow(t * t, inv_g) as f32)?;
                            Ok(Self::SqrtLut {
                                table: tbl,
                                fallback: SteepFallback::GammaInv(inv_g),
                            })
                        } else {
                            let tbl = build_lut(live, |t| safe_pow(t, inv_g) as f32)?;
                            Ok(Self::UniformLut(tbl))
                        }
                    }
                    ToneCurve::Parametric(p) if p.has_analytic_inverse() => {
                        let p = *p;
                        if p.inverse_is_steep() {
                            let tbl = build_lut(live, |t| p.eval_inv_analytic(t * t) as f32)?;
                            Ok(Self::SqrtLut {
                                table: tbl,
                                fallback: SteepFallback::ParametricInv(p),
                            })
                        } else {
                            let tbl = build_lut(live, |t| p.eval_inv_analytic(t) as f32)?;
                            Ok(Self::UniformLut(tbl))
                        }
                    }
                    ToneCurve::Parametric(p) => {
                        // Sample forward curve once and invert monotonically in O(LUT_LEN).
                        let p = *p;
                        let mut samples = live.alloc_vec::<f32>(CURVE_LUT_LEN)?;
                        let inv_seg = 1.0 / (CURVE_LUT_SEGMENTS as f64);
                        for i in 0..CURVE_LUT_LEN {
                            samples.push(p.eval((i as f64) * inv_seg) as f32);
                        }
                        let tbl = invert_samples_sqrt(&samples, live)?;
                        let sample_bytes = (CURVE_LUT_LEN * size_of::<f32>()) as u64;
                        drop(samples);
                        live.release(sample_bytes);
                        Ok(Self::SqrtLut {
                            table: tbl,
                            fallback: SteepFallback::None,
                        })
                    }
                    ToneCurve::Table(data) => {
                        let tbl = invert_u16_table_sqrt(data, live)?;
                        Ok(Self::SqrtLut {
                            table: tbl,
                            fallback: SteepFallback::None,
                        })
                    }
                    ToneCurve::Identity => Ok(Self::Identity),
                }
            }
        }
    }

    /// Evaluate the compiled curve on `x` (sanitized to `[0, 1]`).
    #[inline]
    pub(super) fn eval(&self, x: f32) -> f32 {
        let u = sanitize_unit(x);
        match self {
            Self::Identity => u,
            Self::UniformLut(tbl) => interp_f32_lut(tbl, u),
            Self::FineLut(tbl) => {
                if let Ok(arr) = <&[f32; FINE_LUT_LEN]>::try_from(tbl.as_slice()) {
                    interp_fine_prescaled(arr, u * (FINE_LUT_SEGMENTS as f32))
                } else {
                    u
                }
            }
            Self::SqrtLut { table, fallback } => {
                if u < STEEP_EXACT_CUTOFF {
                    match *fallback {
                        SteepFallback::None => interp_f32_lut(table, u.sqrt()),
                        SteepFallback::CicpFromLinear(tc) => tc.encode_linear(f64::from(u)) as f32,
                        SteepFallback::ParametricInv(p) => p.eval_inv_analytic(f64::from(u)) as f32,
                        SteepFallback::GammaInv(exp) => safe_pow(f64::from(u), exp) as f32,
                    }
                } else if let SteepFallback::ParametricInv(p @ ParametricCurve::Type2 { c, .. }) =
                    *fallback
                    && (u - c as f32).abs() < STEEP_EXACT_CUTOFF
                {
                    p.eval_inv_analytic(f64::from(u)) as f32
                } else {
                    interp_f32_lut(table, u.sqrt())
                }
            }
            Self::TableU8 { data, offset, len } => eval_u8_table(&data[*offset..*offset + *len], u),
            Self::TableU16 { data, offset, len } => {
                eval_u16_table(&data[*offset..*offset + *len], u)
            }
        }
    }

    /// Borrow a fixed-length `CURVE_LUT_LEN` slice for bounds-check-free inner loops.
    #[inline]
    pub(super) fn as_uniform_lut(&self) -> Option<&[f32; CURVE_LUT_LEN]> {
        match self {
            Self::UniformLut(tbl) => tbl.as_slice().try_into().ok(),
            _ => None,
        }
    }

    /// Borrow a fixed-length `FINE_LUT_LEN` slice for bounds-check-free inner loops.
    #[inline]
    pub(super) fn as_fine_lut(&self) -> Option<&[f32; FINE_LUT_LEN]> {
        match self {
            Self::FineLut(tbl) => tbl.as_slice().try_into().ok(),
            _ => None,
        }
    }

    /// Returns `true` when two curves share the exact same underlying `FineLut` allocation.
    #[inline]
    pub(super) fn same_fine_lut(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::FineLut(a), Self::FineLut(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Build a 256-entry `f32` lookup table for fast `u8` input evaluation.
    pub(super) fn fill_u8_lut(&self, out: &mut [f32; 256]) {
        const INV_255: f32 = 1.0 / 255.0;
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.eval((i as f32) * INV_255);
        }
    }
}

/// IEEE-754 `1.5 * 2^23` bias (`0x4b40_0000`, ULP = `1.0` on both sides) for branchless,
/// conversion-free LUT index extraction.
const F32_INT_BIAS: f32 = 12_582_912.0;

/// Bounds-check-free, branchless linear interpolation in a `CURVE_LUT_LEN` (4096-segment) LUT.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn interp_uniform(tbl: &[f32; CURVE_LUT_LEN], v: f32) -> f32 {
    const SEG: f32 = CURVE_LUT_SEGMENTS as f32;
    const MAX_BIASED: f32 = F32_INT_BIAS + (CURVE_LUT_SEGMENTS - 1) as f32;
    let s = clamp_nonneg(v * SEG, SEG);
    let b = ((s - 0.5) + F32_INT_BIAS).min(MAX_BIASED);
    let idx = (b.to_bits() as usize) & (CURVE_LUT_SEGMENTS - 1);
    let frac = s - (b - F32_INT_BIAS);
    let a = tbl[idx];
    a + (tbl[idx + 1] - a) * frac
}

/// Bounds-check-free, branchless linear interpolation in a `FINE_LUT_LEN` (16384-segment) LUT
/// given an input already multiplied by `FINE_LUT_SEGMENTS` (`16384.0`).
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn interp_fine_prescaled(tbl: &[f32; FINE_LUT_LEN], scaled: f32) -> f32 {
    const SEG: f32 = FINE_LUT_SEGMENTS as f32;
    const MAX_BIASED: f32 = F32_INT_BIAS + (FINE_LUT_SEGMENTS - 1) as f32;
    let s = clamp_nonneg(scaled, SEG);
    let b = ((s - 0.5) + F32_INT_BIAS).min(MAX_BIASED);
    let idx = (b.to_bits() as usize) & (FINE_LUT_SEGMENTS - 1);
    let frac = s - (b - F32_INT_BIAS);
    let a = tbl[idx];
    a + (tbl[idx + 1] - a) * frac
}

fn build_srgb_to_linear_lut(live: &mut LiveBudget<'_>) -> ImgResult<Arc<Vec<f32>>> {
    let mut buf = live.alloc_vec::<f32>(CURVE_LUT_LEN)?;
    let inv_seg = 1.0 / (CURVE_LUT_SEGMENTS as f32);
    for i in 0..CURVE_LUT_SEGMENTS {
        buf.push(srgb_to_linear_channel((i as f32) * inv_seg));
    }
    buf.push(1.0);
    Ok(Arc::new(buf))
}

fn build_linear_to_srgb_lut(live: &mut LiveBudget<'_>) -> ImgResult<Arc<Vec<f32>>> {
    let mut buf = live.alloc_vec::<f32>(FINE_LUT_LEN)?;
    let inv_seg = 1.0 / (FINE_LUT_SEGMENTS as f32);
    for i in 0..FINE_LUT_SEGMENTS {
        buf.push(linear_to_srgb_channel((i as f32) * inv_seg));
    }
    buf.push(1.0);
    Ok(Arc::new(buf))
}

#[inline]
fn safe_pow(base: f64, exp: f64) -> f64 {
    if !base.is_finite() || !exp.is_finite() {
        return 0.0;
    }
    if exp == 0.0 {
        return 1.0;
    }
    if base <= 0.0 {
        return 0.0;
    }
    let v = base.powf(exp);
    if v.is_finite() { v } else { 1.0 }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn interp_f32_lut(tbl: &[f32], u: f32) -> f32 {
    if let Ok(arr) = <&[f32; CURVE_LUT_LEN]>::try_from(tbl) {
        return interp_uniform(arr, u);
    }
    let (idx, frac) = split_index_frac(u * (CURVE_LUT_SEGMENTS as f32), CURVE_LUT_SEGMENTS);
    let a = tbl[idx];
    a + (tbl[idx + 1] - a) * frac
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn eval_u8_table(tbl: &[u8], u: f32) -> f32 {
    let n = tbl.len();
    if n == 0 {
        return u;
    }
    if n == 1 {
        return f32::from(tbl[0]) * (1.0 / 255.0);
    }
    let last = n - 1;
    let (idx, frac) = if last < (1 << 22) {
        split_index_frac(u * (last as f32), last)
    } else {
        let s = clamp_nonneg(u * (last as f32), last as f32);
        let i = (s as usize).min(last - 1);
        (i, s - i as f32)
    };
    let a = f32::from(tbl[idx]);
    let b = f32::from(tbl[idx + 1]);
    (a + (b - a) * frac) * (1.0 / 255.0)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn eval_u16_table(tbl: &[u16], u: f32) -> f32 {
    let n = tbl.len();
    if n == 0 {
        return u;
    }
    if n == 1 {
        return f32::from(tbl[0]) * (1.0 / 65535.0);
    }
    let last = n - 1;
    let (idx, frac) = if last < (1 << 22) {
        split_index_frac(u * (last as f32), last)
    } else {
        let s = clamp_nonneg(u * (last as f32), last as f32);
        let i = (s as usize).min(last - 1);
        (i, s - i as f32)
    };
    let a = f32::from(tbl[idx]);
    let b = f32::from(tbl[idx + 1]);
    (a + (b - a) * frac) * (1.0 / 65535.0)
}

fn eval_u16_table_f64(tbl: &[u16], u: f64) -> f64 {
    let n = tbl.len();
    if n == 0 {
        return u;
    }
    if n == 1 {
        return f64::from(tbl[0]) / 65535.0;
    }
    let last = n - 1;
    let scaled = u * (last as f64);
    let idx = (scaled as usize).min(last - 1);
    let frac = scaled - (idx as f64);
    let a = f64::from(tbl[idx]);
    let b = f64::from(tbl[idx + 1]);
    (a + (b - a) * frac) / 65535.0
}

fn build_lut(live: &mut LiveBudget<'_>, mut f: impl FnMut(f64) -> f32) -> ImgResult<Arc<Vec<f32>>> {
    let mut buf = live.alloc_vec::<f32>(CURVE_LUT_LEN)?;
    let inv_seg = 1.0 / (CURVE_LUT_SEGMENTS as f64);
    for i in 0..CURVE_LUT_LEN {
        buf.push(f((i as f64) * inv_seg));
    }
    Ok(Arc::new(buf))
}

/// Invert a `u16` piecewise-linear table into a `sqrt(y)`-indexed `CURVE_LUT_LEN` LUT in
/// `O(N + CURVE_LUT_LEN)` time (handles ascending, descending, flat, and slightly non-monotonic
/// tables without quadratic scans).
fn invert_u16_table_sqrt(data: &[u16], live: &mut LiveBudget<'_>) -> ImgResult<Arc<Vec<f32>>> {
    let n = data.len();
    if n < 2 {
        return build_lut(live, |t| (t * t) as f32);
    }
    let mut samples = live.alloc_vec::<f32>(n)?;
    const INV_65535: f32 = 1.0 / 65535.0;
    for &v in data {
        samples.push(f32::from(v) * INV_65535);
    }
    let tbl = invert_samples_sqrt(&samples, live)?;
    let sample_bytes = (n * size_of::<f32>()) as u64;
    drop(samples);
    live.release(sample_bytes);
    Ok(tbl)
}

/// Invert a sampled `[0, 1]` curve `samples` (`len >= 2`) into a `sqrt(y)`-indexed
/// `CURVE_LUT_LEN` LUT in `O(N + CURVE_LUT_LEN)` time using a single monotonic-envelope sweep.
fn invert_samples_sqrt(samples: &[f32], live: &mut LiveBudget<'_>) -> ImgResult<Arc<Vec<f32>>> {
    let n = samples.len();
    if n < 2 {
        return build_lut(live, |t| (t * t) as f32);
    }
    let last = n - 1;
    let descending = samples[last] < samples[0];
    let at = |k: usize| -> f64 {
        let idx = if descending { last - k } else { k };
        f64::from(sanitize_unit(samples[idx]))
    };

    let mut out = live.alloc_vec::<f32>(CURVE_LUT_LEN)?;
    let inv_seg = 1.0 / (CURVE_LUT_SEGMENTS as f64);
    let inv_last = 1.0 / (last as f64);

    // Two-pointer sweep over the running non-decreasing envelope of `at(0..=last)`.
    let mut k = 0usize;
    let mut y_lo = at(0);
    let mut y_hi = at(1).max(y_lo);

    for i in 0..CURVE_LUT_LEN {
        let t = (i as f64) * inv_seg;
        let y = t * t;
        while k + 1 < last && y > y_hi {
            k += 1;
            y_lo = y_hi;
            y_hi = at(k + 1).max(y_lo);
        }
        let pos = if y <= y_lo {
            (k as f64) * inv_last
        } else if y >= y_hi {
            ((k + 1) as f64) * inv_last
        } else {
            let span = y_hi - y_lo;
            let frac = if span > 0.0 { (y - y_lo) / span } else { 0.0 };
            ((k as f64) + frac) * inv_last
        };
        let x = if descending { 1.0 - pos } else { pos };
        out.push(sanitize_unit_f64(x) as f32);
    }
    Ok(Arc::new(out))
}

// Appended at EOF so `wasm32` line numbers in `minimal`/`web_default` remain
// byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
const CURVE_DESC_WORDS: usize = 12;

#[cfg(not(target_arch = "wasm32"))]
fn encode_steep_fallback(fb: SteepFallback) -> (u32, [f32; 7]) {
    let mut p = [0.0f32; 7];
    match fb {
        SteepFallback::None => (0, p),
        SteepFallback::GammaInv(exp) => {
            p[0] = exp as f32;
            (1, p)
        }
        SteepFallback::ParametricInv(pc) => match pc {
            ParametricCurve::Type0 { g } => {
                p[0] = (1.0 / g) as f32;
                (2, p)
            }
            ParametricCurve::Type1 { g, a, b } => {
                p[0] = (1.0 / g) as f32;
                p[1] = a as f32;
                p[2] = b as f32;
                (3, p)
            }
            ParametricCurve::Type2 { g, a, b, c } => {
                p[0] = (1.0 / g) as f32;
                p[1] = a as f32;
                p[2] = b as f32;
                p[3] = c as f32;
                (4, p)
            }
            ParametricCurve::Type3 { g, a, b, c, d } => {
                p[0] = (1.0 / g) as f32;
                p[1] = a as f32;
                p[2] = b as f32;
                p[3] = c as f32;
                p[4] = d as f32;
                (5, p)
            }
            ParametricCurve::Type4 {
                g,
                a,
                b,
                c,
                d,
                e,
                f,
            } => (
                6,
                [
                    (1.0 / g) as f32,
                    a as f32,
                    b as f32,
                    c as f32,
                    d as f32,
                    e as f32,
                    f as f32,
                ],
            ),
        },
        SteepFallback::CicpFromLinear(tc) => match tc {
            CicpTransfer::Bt470M => {
                p[0] = (1.0 / 2.2f64) as f32;
                (1, p)
            }
            CicpTransfer::Bt470Bg => {
                p[0] = (1.0 / 2.8f64) as f32;
                (1, p)
            }
            CicpTransfer::Smpte2084Pq => (7, p),
            CicpTransfer::Hlg => (8, p),
            CicpTransfer::Smpte428 => (9, p),
            CicpTransfer::Log100 => (10, p),
            CicpTransfer::Log100Sqrt10 => (11, p),
            CicpTransfer::Linear => {
                p[0] = 1.0;
                (1, p)
            }
            CicpTransfer::Srgb => {
                p[0] = (1.0 / 2.4f64) as f32;
                p[1] = (1.0 / 1.055f64) as f32;
                p[2] = (0.055 / 1.055f64) as f32;
                p[3] = (1.0 / 12.92f64) as f32;
                p[4] = 0.04045;
                (5, p)
            }
            CicpTransfer::Smpte240 => {
                // For `u < STEEP_EXACT_CUTOFF (1/256) < 0.0228`, `encode_linear(u) = 4.0 * u`.
                p[3] = 0.25;
                p[4] = 1.0;
                (5, p)
            }
            CicpTransfer::Bt709
            | CicpTransfer::Bt601
            | CicpTransfer::Iec61966_2_4
            | CicpTransfer::Bt1361
            | CicpTransfer::Bt2020_10
            | CicpTransfer::Bt2020_12 => {
                // For `u < STEEP_EXACT_CUTOFF (1/256) < 0.01805`, `encode_linear(u) = 4.5 * u`.
                p[3] = (1.0 / 4.5f64) as f32;
                p[4] = 1.0;
                (5, p)
            }
        },
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn write_curve_desc(
    w: &mut super::softproof::ProgramWriter<'_>,
    kind: u32,
    fb_kind: u32,
    data_off: u32,
    len: u32,
    params: [f32; 7],
) -> ImgResult<u32> {
    let off = w.reserve(CURVE_DESC_WORDS)?;
    w.push(kind);
    w.push(fb_kind);
    w.push(data_off);
    w.push(len);
    for v in params {
        w.push(v.to_bits());
    }
    w.push(0);
    Ok(off)
}

#[cfg(not(target_arch = "wasm32"))]
impl CompiledCurve {
    /// Append this curve to a [`super::softproof::ProgramWriter`], returning its
    /// 12-word descriptor offset (`0` for identity).
    pub(super) fn append_program_curve(
        &self,
        w: &mut super::softproof::ProgramWriter<'_>,
    ) -> ImgResult<u32> {
        match self {
            Self::Identity => Ok(0),
            Self::UniformLut(tbl) | Self::FineLut(tbl) => {
                if tbl.is_empty() {
                    return Ok(0);
                }
                let key = (1u8, Arc::as_ptr(tbl) as usize, 0, tbl.len());
                if let Some(off) = w.lookup(key) {
                    return Ok(off);
                }
                let data_off = w.reserve(tbl.len())?;
                for &v in tbl.iter() {
                    w.push(v.to_bits());
                }
                let off = write_curve_desc(w, 1, 0, data_off, tbl.len() as u32, [0.0; 7])?;
                w.record(key, off);
                Ok(off)
            }
            Self::SqrtLut { table, fallback } => {
                if table.is_empty() {
                    return Ok(0);
                }
                let tbl_key = (2u8, Arc::as_ptr(table) as usize, 0, table.len());
                let data_off = if let Some(d) = w.lookup(tbl_key) {
                    d
                } else {
                    let d = w.reserve(table.len())?;
                    for &v in table.iter() {
                        w.push(v.to_bits());
                    }
                    w.record(tbl_key, d);
                    d
                };
                let (fb_kind, params) = encode_steep_fallback(*fallback);
                write_curve_desc(w, 2, fb_kind, data_off, table.len() as u32, params)
            }
            Self::TableU8 { data, offset, len } => {
                if *len == 0 {
                    return Ok(0);
                }
                let key = (3u8, Arc::as_ptr(data) as usize, *offset, *len);
                if let Some(off) = w.lookup(key) {
                    return Ok(off);
                }
                let slice = &data[*offset..*offset + *len];
                let data_off = w.reserve(slice.len())?;
                for &b in slice {
                    w.push((f32::from(b) * (1.0 / 255.0)).to_bits());
                }
                let off = write_curve_desc(w, 1, 0, data_off, slice.len() as u32, [0.0; 7])?;
                w.record(key, off);
                Ok(off)
            }
            Self::TableU16 { data, offset, len } => {
                if *len == 0 {
                    return Ok(0);
                }
                let key = (4u8, Arc::as_ptr(data) as usize, *offset, *len);
                if let Some(off) = w.lookup(key) {
                    return Ok(off);
                }
                let slice = &data[*offset..*offset + *len];
                let data_off = w.reserve(slice.len())?;
                for &v in slice {
                    w.push((f32::from(v) * (1.0 / 65535.0)).to_bits());
                }
                let off = write_curve_desc(w, 1, 0, data_off, slice.len() as u32, [0.0; 7])?;
                w.record(key, off);
                Ok(off)
            }
        }
    }
}

#[cfg(test)]
mod tests;
