use libimg_core::{ImgError, ImgResult};
use serde::{Deserialize, Serialize};

/// Validated 1D lookup table mapping normalized inputs `[0.0, 1.0]` with linear interpolation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lut1D {
    pub table: Vec<f32>,
}

impl Lut1D {
    /// Construct a validated 1D LUT (`len >= 2`, all entries finite).
    pub fn new(table: Vec<f32>) -> ImgResult<Self> {
        validate_lut1d(&table)?;
        Ok(Self { table })
    }

    /// Evaluate the LUT at `x`, clamping out-of-range/NaN inputs safely.
    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        eval_lut1d_scalar(&self.table, x)
    }

    /// Apply this LUT to RGB channels while preserving alpha.
    #[inline]
    pub fn apply_rgba(&self, px: [f32; 4]) -> [f32; 4] {
        eval_lut1d(&self.table, px)
    }
}

/// Validate that all 4 lanes of a `[f32; 4]` vector are finite.
pub fn check_finite_4(v: [f32; 4], label: &str) -> ImgResult<()> {
    for &x in &v {
        if !x.is_finite() {
            return Err(ImgError::malformed(
                format!("{label} contains non-finite float"),
                None,
            ));
        }
    }
    Ok(())
}

/// Validate gamma exponents (finite and strictly positive).
pub fn validate_gamma(gamma: [f32; 4]) -> ImgResult<()> {
    check_finite_4(gamma, "gamma")?;
    for &g in &gamma {
        if g <= 0.0 {
            return Err(ImgError::malformed(
                "gamma exponent must be strictly positive",
                None,
            ));
        }
    }
    Ok(())
}

/// Validate clamp bounds (`min[c] <= max[c]`, all finite).
pub fn validate_clamp(min: [f32; 4], max: [f32; 4]) -> ImgResult<()> {
    check_finite_4(min, "clamp_min")?;
    check_finite_4(max, "clamp_max")?;
    for c in 0..4 {
        if min[c] > max[c] {
            return Err(ImgError::malformed(
                format!("clamp min[{c}] exceeds max[{c}]"),
                None,
            ));
        }
    }
    Ok(())
}

/// Validate levels parameters (finite, positive gamma, invertible `in_max - in_min`).
pub fn validate_levels(
    in_min: [f32; 4],
    in_max: [f32; 4],
    gamma: [f32; 4],
    out_min: [f32; 4],
    out_max: [f32; 4],
) -> ImgResult<()> {
    check_finite_4(in_min, "levels_in_min")?;
    check_finite_4(in_max, "levels_in_max")?;
    check_finite_4(gamma, "levels_gamma")?;
    check_finite_4(out_min, "levels_out_min")?;
    check_finite_4(out_max, "levels_out_max")?;
    for c in 0..4 {
        let in_diff = in_max[c] - in_min[c];
        if !in_diff.is_finite() || in_diff.abs() <= f32::EPSILON || !(1.0 / in_diff).is_finite() {
            return Err(ImgError::malformed(
                format!("levels in_max[{c}] - in_min[{c}] has invalid or non-finite reciprocal"),
                None,
            ));
        }
        if !(out_max[c] - out_min[c]).is_finite() {
            return Err(ImgError::malformed(
                format!("levels out_max[{c}] - out_min[{c}] overflows f32"),
                None,
            ));
        }
        if gamma[c] <= 0.0 {
            return Err(ImgError::malformed(
                format!("levels gamma[{c}] must be strictly positive"),
                None,
            ));
        }
    }
    Ok(())
}

/// Validate photographic exposure EV stop (`2^ev` must remain finite).
pub fn validate_exposure(ev: f32) -> ImgResult<()> {
    if !ev.is_finite() || !2.0f32.powf(ev).is_finite() {
        return Err(ImgError::malformed(
            "exposure ev must be finite and yield finite gain",
            None,
        ));
    }
    Ok(())
}

/// Validate RGB white-balance scales.
pub fn validate_white_balance(scales: [f32; 3]) -> ImgResult<()> {
    for &s in &scales {
        if !s.is_finite() {
            return Err(ImgError::malformed(
                "white balance scale must be finite",
                None,
            ));
        }
    }
    Ok(())
}

/// Validate a 3x3 color matrix.
pub fn validate_color_matrix_3x3(matrix: &[[f32; 3]; 3]) -> ImgResult<()> {
    for row in matrix {
        for &v in row {
            if !v.is_finite() {
                return Err(ImgError::malformed(
                    "color matrix 3x3 entry must be finite",
                    None,
                ));
            }
        }
    }
    Ok(())
}

/// Validate a 4x4 color matrix.
pub fn validate_color_matrix_4x4(matrix: &[[f32; 4]; 4]) -> ImgResult<()> {
    for row in matrix {
        check_finite_4(*row, "color_matrix_4x4")?;
    }
    Ok(())
}

/// Validate threshold parameters.
pub fn validate_threshold(threshold: [f32; 4], low: [f32; 4], high: [f32; 4]) -> ImgResult<()> {
    check_finite_4(threshold, "threshold")?;
    check_finite_4(low, "threshold_low")?;
    check_finite_4(high, "threshold_high")?;
    Ok(())
}

/// Validate 1D LUT entries (`len >= 2` and all finite).
pub fn validate_lut1d(table: &[f32]) -> ImgResult<()> {
    if table.len() < 2 {
        return Err(ImgError::malformed(
            "Lut1D table must contain at least 2 entries",
            None,
        ));
    }
    for (idx, &v) in table.iter().enumerate() {
        if !v.is_finite() {
            return Err(ImgError::malformed(
                format!("Lut1D entry[{idx}] must be finite"),
                None,
            ));
        }
    }
    Ok(())
}

#[inline]
pub fn eval_add(value: [f32; 4], px: [f32; 4]) -> [f32; 4] {
    [
        px[0] + value[0],
        px[1] + value[1],
        px[2] + value[2],
        px[3] + value[3],
    ]
}

#[inline]
pub fn eval_mul(value: [f32; 4], px: [f32; 4]) -> [f32; 4] {
    [
        px[0] * value[0],
        px[1] * value[1],
        px[2] * value[2],
        px[3] * value[3],
    ]
}

#[inline]
pub fn eval_fma(mul: [f32; 4], add: [f32; 4], px: [f32; 4]) -> [f32; 4] {
    [
        mul[0].mul_add(px[0], add[0]),
        mul[1].mul_add(px[1], add[1]),
        mul[2].mul_add(px[2], add[2]),
        mul[3].mul_add(px[3], add[3]),
    ]
}

/// Clamp `x` to `[min, max]` with the exact semantics of [`f32::clamp`] (preserving `NaN` and
/// signed zero, and panicking when `!(min <= max)`), using a static panic message so callers do
/// not pull `<f32 as Debug>` and `core::num::flt2dec` into size-constrained WASM builds.
#[inline]
pub fn clamp_f32(x: f32, min: f32, max: f32) -> f32 {
    assert!(min <= max, "clamp: min > max, or either was NaN");
    let mut out = x;
    if out < min {
        out = min;
    }
    if out > max {
        out = max;
    }
    out
}

#[inline]
pub fn eval_clamp(min: [f32; 4], max: [f32; 4], px: [f32; 4]) -> [f32; 4] {
    [
        clamp_f32(px[0], min[0], max[0]),
        clamp_f32(px[1], min[1], max[1]),
        clamp_f32(px[2], min[2], max[2]),
        clamp_f32(px[3], min[3], max[3]),
    ]
}

#[inline]
pub fn eval_gamma(gamma: [f32; 4], px: [f32; 4]) -> [f32; 4] {
    [
        px[0].max(0.0).powf(gamma[0]),
        px[1].max(0.0).powf(gamma[1]),
        px[2].max(0.0).powf(gamma[2]),
        px[3].max(0.0).powf(gamma[3]),
    ]
}

#[inline]
pub fn eval_levels_precomputed(
    in_min: [f32; 4],
    inv_in_range: [f32; 4],
    gamma: [f32; 4],
    out_min: [f32; 4],
    out_range: [f32; 4],
    px: [f32; 4],
) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let t = ((px[c] - in_min[c]) * inv_in_range[c]).clamp(0.0, 1.0);
        out[c] = t.powf(gamma[c]).mul_add(out_range[c], out_min[c]);
    }
    out
}

#[inline]
pub fn eval_levels(
    in_min: [f32; 4],
    in_max: [f32; 4],
    gamma: [f32; 4],
    out_min: [f32; 4],
    out_max: [f32; 4],
    px: [f32; 4],
) -> [f32; 4] {
    let inv_in_range = [
        1.0 / (in_max[0] - in_min[0]),
        1.0 / (in_max[1] - in_min[1]),
        1.0 / (in_max[2] - in_min[2]),
        1.0 / (in_max[3] - in_min[3]),
    ];
    let out_range = [
        out_max[0] - out_min[0],
        out_max[1] - out_min[1],
        out_max[2] - out_min[2],
        out_max[3] - out_min[3],
    ];
    eval_levels_precomputed(in_min, inv_in_range, gamma, out_min, out_range, px)
}

#[inline]
pub fn eval_exposure(ev: f32, px: [f32; 4]) -> [f32; 4] {
    let s = 2.0f32.powf(ev);
    [px[0] * s, px[1] * s, px[2] * s, px[3]]
}

#[inline]
pub fn eval_white_balance(scales: [f32; 3], px: [f32; 4]) -> [f32; 4] {
    [
        px[0] * scales[0],
        px[1] * scales[1],
        px[2] * scales[2],
        px[3],
    ]
}

#[inline]
pub fn eval_color_matrix_3x3(matrix: &[[f32; 3]; 3], px: [f32; 4]) -> [f32; 4] {
    [
        matrix[0][0] * px[0] + matrix[0][1] * px[1] + matrix[0][2] * px[2],
        matrix[1][0] * px[0] + matrix[1][1] * px[1] + matrix[1][2] * px[2],
        matrix[2][0] * px[0] + matrix[2][1] * px[1] + matrix[2][2] * px[2],
        px[3],
    ]
}

#[inline]
pub fn eval_color_matrix_4x4(matrix: &[[f32; 4]; 4], px: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for r in 0..4 {
        out[r] = matrix[r][0] * px[0]
            + matrix[r][1] * px[1]
            + matrix[r][2] * px[2]
            + matrix[r][3] * px[3];
    }
    out
}

#[inline]
pub fn eval_invert(px: [f32; 4]) -> [f32; 4] {
    [1.0 - px[0], 1.0 - px[1], 1.0 - px[2], px[3]]
}

#[inline]
pub fn eval_threshold(
    threshold: [f32; 4],
    low: [f32; 4],
    high: [f32; 4],
    preserve_alpha: bool,
    px: [f32; 4],
) -> [f32; 4] {
    [
        if px[0] >= threshold[0] {
            high[0]
        } else {
            low[0]
        },
        if px[1] >= threshold[1] {
            high[1]
        } else {
            low[1]
        },
        if px[2] >= threshold[2] {
            high[2]
        } else {
            low[2]
        },
        if preserve_alpha {
            px[3]
        } else if px[3] >= threshold[3] {
            high[3]
        } else {
            low[3]
        },
    ]
}

/// Evaluate a 1D LUT at scalar `x` with linear interpolation and safe clamping on
/// out-of-range, `-0.0`, `±inf`, and `NaN` inputs.
#[inline]
pub fn eval_lut1d_scalar(table: &[f32], x: f32) -> f32 {
    if table.is_empty() {
        return 0.0;
    }
    if table.len() == 1 || x.is_nan() || x <= 0.0 {
        return table[0];
    }
    if x >= 1.0 {
        return table[table.len() - 1];
    }
    let max_idx = table.len() - 1;
    let scaled = x * (max_idx as f32);
    let lo = (scaled as usize).min(max_idx - 1);
    let hi = lo + 1;
    let frac = (scaled - (lo as f32)).clamp(0.0, 1.0);
    crate::lerp_f32(table[lo], table[hi], frac)
}

#[inline]
pub fn eval_lut1d(table: &[f32], px: [f32; 4]) -> [f32; 4] {
    [
        eval_lut1d_scalar(table, px[0]),
        eval_lut1d_scalar(table, px[1]),
        eval_lut1d_scalar(table, px[2]),
        px[3],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_ops_math_and_validation() {
        let px = [0.25, 0.5, 0.75, 0.8];
        assert_eq!(eval_exposure(1.0, px), [0.5, 1.0, 1.5, 0.8]);
        assert_eq!(
            eval_white_balance([2.0, 1.0, 0.5], px),
            [0.5, 0.5, 0.375, 0.8]
        );
        assert_eq!(eval_invert(px), [0.75, 0.5, 0.25, 0.8]);
        assert_eq!(
            eval_threshold([0.5; 4], [0.0; 4], [1.0; 4], false, px),
            [0.0, 1.0, 1.0, 1.0]
        );
        assert_eq!(
            eval_threshold([0.5; 4], [0.0; 4], [1.0; 4], true, px),
            [0.0, 1.0, 1.0, 0.8]
        );
        assert_eq!(eval_clamp([0.3; 4], [0.7; 4], px), [0.3, 0.5, 0.7, 0.7]);
        let fma = eval_fma([2.0; 4], [0.1; 4], px);
        assert!((fma[0] - 0.6).abs() < 1e-6);

        let lv = eval_levels([0.0; 4], [1.0; 4], [1.0; 4], [0.1; 4], [0.9; 4], [0.5; 4]);
        assert!((lv[0] - 0.5).abs() < 1e-6);

        let m3 = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
        assert_eq!(eval_color_matrix_3x3(&m3, px), [0.5, 0.75, 0.25, 0.8]);

        assert!(validate_gamma([0.0, 1.0, 1.0, 1.0]).is_err());
        assert!(validate_exposure(f32::NAN).is_err());
        assert!(validate_exposure(200.0).is_err());
        assert!(validate_clamp([0.8; 4], [0.2; 4]).is_err());
        assert!(validate_color_matrix_3x3(&[[f32::INFINITY; 3]; 3]).is_err());
        assert!(validate_color_matrix_4x4(&[[f32::NAN; 4]; 4]).is_err());
    }

    #[test]
    fn clamp_f32_matches_std_nan_and_signed_zero() {
        for x in [
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            0.5,
            1.0,
            2.0,
            f32::INFINITY,
            f32::NAN,
            -f32::NAN,
        ] {
            for (lo, hi) in [(-0.0, 0.0), (0.0, 1.0), (-0.5, 0.5), (0.25, 0.25)] {
                let got = clamp_f32(x, lo, hi);
                let exp = x.clamp(lo, hi);
                if exp.is_nan() {
                    assert!(got.is_nan());
                    assert_eq!(got.to_bits(), exp.to_bits());
                } else {
                    assert_eq!(got.to_bits(), exp.to_bits());
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "clamp: min > max, or either was NaN")]
    fn clamp_f32_panics_on_inverted_bounds() {
        let _ = clamp_f32(0.5, 1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "clamp: min > max, or either was NaN")]
    fn clamp_f32_panics_on_nan_bound() {
        let _ = clamp_f32(0.5, f32::NAN, 1.0);
    }

    #[test]
    fn lut1d_clamps_out_of_range_neg_zero_and_nan() {
        let lut = Lut1D::new(vec![0.1, 0.5, 0.9]).unwrap();
        assert!((lut.eval(0.0) - 0.1).abs() < 1e-6);
        assert!((lut.eval(-0.0) - 0.1).abs() < 1e-6);
        assert!((lut.eval(-5.0) - 0.1).abs() < 1e-6);
        assert!((lut.eval(f32::NEG_INFINITY) - 0.1).abs() < 1e-6);
        assert!((lut.eval(f32::NAN) - 0.1).abs() < 1e-6);
        assert!((lut.eval(0.25) - 0.3).abs() < 1e-6);
        assert!((lut.eval(0.5) - 0.5).abs() < 1e-6);
        assert!((lut.eval(1.0) - 0.9).abs() < 1e-6);
        assert!((lut.eval(4.0) - 0.9).abs() < 1e-6);
        assert!((lut.eval(f32::INFINITY) - 0.9).abs() < 1e-6);

        let rgba = lut.apply_rgba([f32::NAN, -0.0, 2.5, 0.42]);
        assert_eq!(rgba, [0.1, 0.1, 0.9, 0.42]);

        assert!(Lut1D::new(vec![0.5]).is_err());
        assert!(Lut1D::new(vec![0.0, f32::NAN]).is_err());
    }
}
