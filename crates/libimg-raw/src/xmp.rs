//! Bidirectional, pure-image mapping between Adobe Camera Raw (`crs:`) XMP
//! sidecar settings ([`CrsSettings`]) and [`DevelopParams`].
//!
//! Because `crs:` sliders reference a proprietary Process Version rendering
//! pipeline, tone and white-balance mappings are explicitly marked approximate
//! in [`CrsMappingReport`]. Fields with no direct counterpart on
//! [`DevelopParams`] (such as crop geometry, `Contrast2012`, `Blacks2012`,
//! `Vibrance`, `Saturation`, and `ToneCurvePV2012`) are reported in
//! [`CrsMappingReport::unmapped_fields`] and remain preserved untouched inside
//! [`libimg_core::XmpDocument`].

use libimg_core::{CrsSettings, ImgError, ImgResult};
use libimg_ops::{
    LocalToneMapParams, LocalToneMapRolloffParams, ToneMapParams, ToneMapRolloffParams,
};
use serde::Serialize;

use crate::dcp::xy_to_camera_neutral;
use crate::demosaic::DevelopParams;
use crate::smartraw::RawToneMap;

/// Minimum supported correlated color temperature in Kelvin.
pub const MIN_CRS_CCT_KELVIN: f64 = 1500.0;
/// Maximum supported correlated color temperature in Kelvin.
pub const MAX_CRS_CCT_KELVIN: f64 = 50_000.0;
/// Maximum absolute `crs:Tint` slider magnitude (`[-150, 150]`).
pub const MAX_CRS_TINT_ABS: f64 = 150.0;
/// CIE 1960 UCS `Duv` scale per `crs:Tint` unit (`tint = -3000 * duv`;
/// positive tint shifts toward magenta, negative toward green).
const TINT_PER_DUV: f64 = 3000.0;
/// `crs:Whites2012` stops divisor: `white_point = default_wp * 2^(-whites / 50)`.
const WHITES_PER_STOP: f32 = 50.0;

/// Audit summary produced when applying [`CrsSettings`] to [`DevelopParams`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct CrsMappingReport {
    /// `crs:` field names applied with a direct 1:1 semantic mapping.
    pub mapped_fields: Vec<&'static str>,
    /// `crs:` field names applied with an approximate, invertible mapping.
    pub approximate_fields: Vec<&'static str>,
    /// Present `crs:` field names with no direct [`DevelopParams`] field
    /// (retained untouched by [`libimg_core::XmpDocument`] passthrough).
    pub unmapped_fields: Vec<&'static str>,
}

/// Krystek (1985) CIE 1960 UCS `(u, v)` Planckian locus approximation,
/// smooth and strictly monotonic across `1500..=50000 K`.
#[inline]
fn planckian_uv(t: f64) -> (f64, f64) {
    let t2 = t * t;
    let u = (0.860_117_757 + 1.541_182_54e-4 * t + 1.286_412_12e-7 * t2)
        / (1.0 + 8.424_202_35e-4 * t + 7.081_451_63e-7 * t2);
    let v = (0.317_398_726 + 4.228_062_45e-5 * t + 4.204_816_91e-8 * t2)
        / (1.0 - 2.897_418_16e-5 * t + 1.614_560_53e-7 * t2);
    (u, v)
}

/// Unit isothermal normal in CIE 1960 UCS pointing toward positive `Duv`
/// (above the Planckian locus, toward green: `nv > 0`).
#[inline]
fn planckian_normal_uv(t: f64) -> (f64, f64) {
    let dt = (t * 1.0e-4).max(0.1);
    let (u0, v0) = planckian_uv((t - dt).max(1000.0));
    let (u1, v1) = planckian_uv(t + dt);
    let du = u1 - u0;
    let dv = v1 - v0;
    let len = du.hypot(dv);
    if len <= 1.0e-15 {
        return (0.0, 1.0);
    }
    // As T rises, du < 0 and dv < 0, so (dv, -du) / len has positive v (green).
    let mut nu = dv / len;
    let mut nv = -du / len;
    if nv < 0.0 {
        nu = -nu;
        nv = -nv;
    }
    (nu, nv)
}

/// Convert correlated color temperature (`1500..=50000 K`) and `crs:Tint`
/// (`-150..=150`, positive = magenta, negative = green) to CIE 1931 `(x, y)`
/// chromaticity using the CIE 1960 UCS Planckian locus (Krystek 1985).
pub fn cct_tint_to_xy(temperature_k: f32, tint: f32) -> ImgResult<[f32; 2]> {
    let t = f64::from(temperature_k);
    let tn = f64::from(tint);
    if !t.is_finite() || !(MIN_CRS_CCT_KELVIN..=MAX_CRS_CCT_KELVIN).contains(&t) {
        return Err(ImgError::malformed(
            "temperature must be finite and in [1500, 50000] K",
            None,
        ));
    }
    if !tn.is_finite() || !(-MAX_CRS_TINT_ABS..=MAX_CRS_TINT_ABS).contains(&tn) {
        return Err(ImgError::malformed(
            "tint must be finite and in [-150, 150]",
            None,
        ));
    }
    let (u0, v0) = planckian_uv(t);
    let (nu, nv) = planckian_normal_uv(t);
    let duv = -tn / TINT_PER_DUV;
    let u = u0 + nu * duv;
    let v = v0 + nv * duv;
    let denom = 2.0 * u - 8.0 * v + 4.0;
    if !denom.is_finite() || denom <= 1.0e-9 {
        return Err(ImgError::malformed(
            "temperature/tint maps outside valid CIE 1931 chromaticity",
            None,
        ));
    }
    let x = 3.0 * u / denom;
    let y = 2.0 * v / denom;
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y <= 0.0 || x + y >= 1.0 {
        return Err(ImgError::malformed(
            "temperature/tint maps outside valid CIE 1931 chromaticity",
            None,
        ));
    }
    Ok([x as f32, y as f32])
}

/// Invert [`cct_tint_to_xy`]: project a CIE 1931 `(x, y)` chromaticity onto the
/// CIE 1960 UCS Planckian locus (Krystek 1985) and return `(temperature_k, tint)`.
pub fn xy_to_cct_tint(xy: [f32; 2]) -> Option<(f32, f32)> {
    let x = f64::from(xy[0]);
    let y = f64::from(xy[1]);
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y <= 0.0 || x + y > 1.0 {
        return None;
    }
    let denom = -2.0 * x + 12.0 * y + 3.0;
    if denom <= 1.0e-9 {
        return None;
    }
    let u = 4.0 * x / denom;
    let v = 6.0 * y / denom;

    // Coarse scan in reciprocal megakelvin (mireds) to bracket the global minimum,
    // followed by golden-section refinement.
    let m_min = 1.0e6 / MAX_CRS_CCT_KELVIN;
    let m_max = 1.0e6 / MIN_CRS_CCT_KELVIN;
    const STEPS: usize = 64;
    let dist2 = |mired: f64| -> f64 {
        let (pu, pv) = planckian_uv(1.0e6 / mired);
        let du = u - pu;
        let dv = v - pv;
        du * du + dv * dv
    };
    let mut best_i = 0usize;
    let mut best_d = f64::INFINITY;
    for i in 0..=STEPS {
        let m = m_min + (m_max - m_min) * (i as f64 / STEPS as f64);
        let d = dist2(m);
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    let step = (m_max - m_min) / STEPS as f64;
    let mut a = (m_min + step * best_i.saturating_sub(1) as f64).max(m_min);
    let mut b = (m_min + step * (best_i + 1).min(STEPS) as f64).min(m_max);
    let inv_phi = 0.618_033_988_749_894_9_f64;
    let mut c = b - inv_phi * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = dist2(c);
    let mut fd = dist2(d);
    for _ in 0..48 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = dist2(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = dist2(d);
        }
    }
    let m_best = 0.5 * (a + b);
    let t = (1.0e6 / m_best).clamp(MIN_CRS_CCT_KELVIN, MAX_CRS_CCT_KELVIN);
    let (pu, pv) = planckian_uv(t);
    let (nu, nv) = planckian_normal_uv(t);
    let duv = (u - pu) * nu + (v - pv) * nv;
    let tint = (-duv * TINT_PER_DUV).clamp(-MAX_CRS_TINT_ABS, MAX_CRS_TINT_ABS);
    Some((t as f32, tint as f32))
}

fn invert_mat3_mul(m: &[[f32; 3]; 3], v: [f32; 3]) -> Option<[f64; 3]> {
    let a = [
        [f64::from(m[0][0]), f64::from(m[0][1]), f64::from(m[0][2])],
        [f64::from(m[1][0]), f64::from(m[1][1]), f64::from(m[1][2])],
        [f64::from(m[2][0]), f64::from(m[2][1]), f64::from(m[2][2])],
    ];
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if !det.is_finite() || det.abs() < 1.0e-9 {
        return None;
    }
    let c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]);
    let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
    let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    let c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]);
    let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let inv = 1.0 / det;
    let b = [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])];
    let out = [
        (c00 * b[0] + c10 * b[1] + c20 * b[2]) * inv,
        (c01 * b[0] + c11 * b[1] + c21 * b[2]) * inv,
        (c02 * b[0] + c12 * b[1] + c22 * b[2]) * inv,
    ];
    out.iter().all(|x| x.is_finite()).then_some(out)
}

fn camera_neutral_to_xy(neutral: [f32; 3], color_matrix_1: &[[f32; 3]; 3]) -> Option<[f32; 2]> {
    if neutral.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return None;
    }
    let xyz = invert_mat3_mul(color_matrix_1, neutral)?;
    if xyz[0] < 0.0 || xyz[1] <= 0.0 || xyz[2] < 0.0 {
        return None;
    }
    let sum = xyz[0] + xyz[1] + xyz[2];
    if !sum.is_finite() || sum <= 1.0e-12 {
        return None;
    }
    Some([(xyz[0] / sum) as f32, (xyz[1] / sum) as f32])
}

/// Apply validated [`CrsSettings`] onto an existing [`DevelopParams`] in place,
/// returning a [`CrsMappingReport`] classifying mapped, approximate, and
/// unmapped fields.
///
/// Note: explicit `temperature` or `tint` values still override
/// `params.as_shot_neutral` even when `white_balance` is `"As Shot"` (as some
/// sidecar writers emit both); `as_shot_neutral` is left untouched only when
/// `white_balance` is `"As Shot"` and neither `temperature` nor `tint` is set.
pub fn apply_crs_to_develop_params(
    crs: &CrsSettings,
    params: &mut DevelopParams,
) -> ImgResult<CrsMappingReport> {
    crs.validate()?;
    let mut report = CrsMappingReport::default();

    // White balance: skip overriding as_shot_neutral when explicitly "As Shot"
    // and neither Temperature nor Tint is supplied.
    let is_as_shot = crs
        .white_balance
        .as_deref()
        .is_some_and(|wb| wb.eq_ignore_ascii_case("As Shot"));
    if crs.temperature.is_some() || crs.tint.is_some() {
        let existing = camera_neutral_to_xy(params.as_shot_neutral, &params.color_matrix_1)
            .and_then(xy_to_cct_tint)
            .unwrap_or((6504.0, 0.0));
        let temp = crs.temperature.unwrap_or(existing.0);
        let tint = crs.tint.unwrap_or(existing.1);
        let xy = cct_tint_to_xy(temp, tint)?;
        if let Some(neutral) = xy_to_camera_neutral(xy, &params.color_matrix_1) {
            params.as_shot_neutral = neutral;
            if crs.temperature.is_some() {
                report.approximate_fields.push("Temperature");
            }
            if crs.tint.is_some() {
                report.approximate_fields.push("Tint");
            }
            if crs.white_balance.is_some() {
                report.approximate_fields.push("WhiteBalance");
            }
        } else {
            if crs.temperature.is_some() {
                report.unmapped_fields.push("Temperature");
            }
            if crs.tint.is_some() {
                report.unmapped_fields.push("Tint");
            }
            if crs.white_balance.is_some() {
                report.unmapped_fields.push("WhiteBalance");
            }
        }
    } else if crs.white_balance.is_some() {
        if is_as_shot {
            report.mapped_fields.push("WhiteBalance");
        } else {
            report.unmapped_fields.push("WhiteBalance");
        }
    }

    // Tone mapping: Exposure2012, Whites2012, Highlights2012, Shadows2012, Clarity2012.
    let has_global = crs.exposure_2012.is_some() || crs.whites_2012.is_some();
    let has_local =
        crs.highlights_2012.is_some() || crs.shadows_2012.is_some() || crs.clarity_2012.is_some();
    if has_global || has_local {
        let default_wp = ToneMapParams::default().white_point;
        let default_rolloff_wp = ToneMapRolloffParams::default().white_point;
        let mut tm = match params.smart_raw.tone_map {
            Some(RawToneMap::Global(g)) if has_local => RawToneMap::Local(LocalToneMapParams {
                global: g,
                ..LocalToneMapParams::default()
            }),
            Some(RawToneMap::Rolloff(r)) if has_local => {
                RawToneMap::LocalRolloff(LocalToneMapRolloffParams {
                    rolloff: r,
                    ..LocalToneMapRolloffParams::default()
                })
            }
            Some(existing) => existing,
            None if has_local => RawToneMap::Local(LocalToneMapParams::default()),
            None => RawToneMap::Global(ToneMapParams::default()),
        };

        if let Some(ev) = crs.exposure_2012 {
            match &mut tm {
                RawToneMap::Global(g) => g.exposure_ev = ev,
                RawToneMap::Local(l) => l.global.exposure_ev = ev,
                RawToneMap::Rolloff(r) => r.exposure_ev = ev,
                RawToneMap::LocalRolloff(l) => l.rolloff.exposure_ev = ev,
            }
            report.approximate_fields.push("Exposure2012");
        }
        if let Some(whites) = crs.whites_2012 {
            let scale = 2.0_f32.powf(-whites / WHITES_PER_STOP);
            match &mut tm {
                RawToneMap::Global(g) => g.white_point = default_wp * scale,
                RawToneMap::Local(l) => l.global.white_point = default_wp * scale,
                RawToneMap::Rolloff(r) => r.white_point = default_rolloff_wp * scale,
                RawToneMap::LocalRolloff(l) => l.rolloff.white_point = default_rolloff_wp * scale,
            }
            report.approximate_fields.push("Whites2012");
        }
        if let Some(hl) = crs.highlights_2012 {
            let v = (hl / 100.0).clamp(-1.0, 1.0);
            match &mut tm {
                RawToneMap::Local(l) => l.highlights = v,
                RawToneMap::LocalRolloff(l) => l.highlights = v,
                RawToneMap::Global(_) | RawToneMap::Rolloff(_) => unreachable!(),
            }
            report.approximate_fields.push("Highlights2012");
        }
        if let Some(sh) = crs.shadows_2012 {
            let v = (sh / 100.0).clamp(-1.0, 1.0);
            match &mut tm {
                RawToneMap::Local(l) => l.shadows = v,
                RawToneMap::LocalRolloff(l) => l.shadows = v,
                RawToneMap::Global(_) | RawToneMap::Rolloff(_) => unreachable!(),
            }
            report.approximate_fields.push("Shadows2012");
        }
        if let Some(cl) = crs.clarity_2012 {
            let v = (1.0 + cl / 100.0).clamp(0.0, 2.0);
            match &mut tm {
                RawToneMap::Local(l) => l.detail = v,
                RawToneMap::LocalRolloff(l) => l.detail = v,
                RawToneMap::Global(_) | RawToneMap::Rolloff(_) => unreachable!(),
            }
            report.approximate_fields.push("Clarity2012");
        }
        tm.validate()?;
        params.smart_raw.tone_map = Some(tm);
    }

    // Denoise and defringe.
    if let Some(v) = crs.luminance_smoothing {
        params.smart_raw.denoise.luma_strength = (v / 100.0).clamp(0.0, 1.0);
        report.approximate_fields.push("LuminanceSmoothing");
    }
    if let Some(v) = crs.luminance_noise_reduction_detail {
        params.smart_raw.denoise.detail_preserve = (v / 100.0).clamp(0.0, 1.0);
        report
            .approximate_fields
            .push("LuminanceNoiseReductionDetail");
    }
    if let Some(v) = crs.color_noise_reduction {
        params.smart_raw.denoise.chroma_strength = (v / 100.0).clamp(0.0, 1.0);
        report.approximate_fields.push("ColorNoiseReduction");
    }
    if let Some(v) = crs.auto_lateral_ca {
        params.smart_raw.defringe.auto_lateral_ca = v;
        report.mapped_fields.push("AutoLateralCA");
    }
    if let Some(v) = crs.defringe_purple_amount {
        params.smart_raw.defringe.strength = (v / 20.0).clamp(0.0, 1.0);
        report.approximate_fields.push("DefringePurpleAmount");
    }

    // Report fields without a direct DevelopParams slot (kept in XmpDocument passthrough).
    let unmapped_checks = [
        (crs.contrast_2012.is_some(), "Contrast2012"),
        (crs.blacks_2012.is_some(), "Blacks2012"),
        (crs.vibrance.is_some(), "Vibrance"),
        (crs.saturation.is_some(), "Saturation"),
        (crs.has_crop.is_some(), "HasCrop"),
        (crs.crop_top.is_some(), "CropTop"),
        (crs.crop_left.is_some(), "CropLeft"),
        (crs.crop_bottom.is_some(), "CropBottom"),
        (crs.crop_right.is_some(), "CropRight"),
        (crs.crop_angle.is_some(), "CropAngle"),
        (!crs.tone_curve_pv2012.is_empty(), "ToneCurvePV2012"),
    ];
    for (present, name) in unmapped_checks {
        if present {
            report.unmapped_fields.push(name);
        }
    }

    Ok(report)
}

/// Construct a [`DevelopParams`] from [`DevelopParams::default()`] with `crs` applied.
pub fn crs_to_develop_params(crs: &CrsSettings) -> ImgResult<(DevelopParams, CrsMappingReport)> {
    let mut params = DevelopParams::default();
    let report = apply_crs_to_develop_params(crs, &mut params)?;
    Ok((params, report))
}

/// Export a [`DevelopParams`] into approximate [`CrsSettings`].
///
/// Only active/non-default `SmartRawOptions` sliders are emitted; white balance
/// (`Temperature`/`Tint`) is populated whenever `color_matrix_1` is invertible
/// and maps `as_shot_neutral` to a valid CIE 1931 chromaticity.
pub fn develop_params_to_crs(params: &DevelopParams) -> ImgResult<CrsSettings> {
    params.validate()?;
    let mut crs = CrsSettings::default();
    let mut any_setting = false;

    if let Some((temp, tint)) = camera_neutral_to_xy(params.as_shot_neutral, &params.color_matrix_1)
        .and_then(xy_to_cct_tint)
    {
        crs.temperature = Some(temp);
        crs.tint = Some(tint);
        crs.white_balance = Some("Custom".to_owned());
        any_setting = true;
    }

    if let Some(tm) = params.smart_raw.tone_map {
        let default_wp = ToneMapParams::default().white_point;
        let default_rolloff_wp = ToneMapRolloffParams::default().white_point;
        let (ev, wp, base_wp, local) = match tm {
            RawToneMap::Global(g) => (g.exposure_ev, g.white_point, default_wp, None),
            RawToneMap::Local(l) => (
                l.global.exposure_ev,
                l.global.white_point,
                default_wp,
                Some((l.highlights, l.shadows, l.detail)),
            ),
            RawToneMap::Rolloff(r) => (r.exposure_ev, r.white_point, default_rolloff_wp, None),
            RawToneMap::LocalRolloff(l) => (
                l.rolloff.exposure_ev,
                l.rolloff.white_point,
                default_rolloff_wp,
                Some((l.highlights, l.shadows, l.detail)),
            ),
        };
        crs.exposure_2012 = Some(ev.clamp(-20.0, 20.0));
        let whites = (-WHITES_PER_STOP * (wp / base_wp).log2()).clamp(-100.0, 100.0);
        crs.whites_2012 = Some(if whites.abs() < 1.0e-5 { 0.0 } else { whites });
        if let Some((hl, sh, detail)) = local {
            crs.highlights_2012 = Some((hl * 100.0).clamp(-100.0, 100.0));
            crs.shadows_2012 = Some((sh * 100.0).clamp(-100.0, 100.0));
            let cl = ((detail - 1.0) * 100.0).clamp(-100.0, 100.0);
            crs.clarity_2012 = Some(if cl.abs() < 1.0e-5 { 0.0 } else { cl });
        }
        any_setting = true;
    }

    let dn = &params.smart_raw.denoise;
    if dn.luma_strength > 0.0 {
        crs.luminance_smoothing = Some((dn.luma_strength * 100.0).clamp(0.0, 100.0));
        any_setting = true;
    }
    if dn.detail_preserve > 0.0 {
        crs.luminance_noise_reduction_detail = Some((dn.detail_preserve * 100.0).clamp(0.0, 100.0));
        any_setting = true;
    }
    if dn.chroma_strength > 0.0 {
        crs.color_noise_reduction = Some((dn.chroma_strength * 100.0).clamp(0.0, 100.0));
        any_setting = true;
    }

    let df = &params.smart_raw.defringe;
    if df.auto_lateral_ca {
        crs.auto_lateral_ca = Some(true);
        any_setting = true;
    }
    if df.strength > 0.0 {
        crs.defringe_purple_amount = Some((df.strength * 20.0).clamp(0.0, 20.0));
        any_setting = true;
    }

    if any_setting {
        crs.has_settings = Some(true);
    }
    crs.validate()?;
    Ok(crs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cct_tint_round_trips_across_range() {
        let mut checked = 0usize;
        for &temp in &[
            1800.0_f32, 2856.0, 4000.0, 5500.0, 6504.0, 10_000.0, 25_000.0,
        ] {
            for &tint in &[-100.0_f32, -25.0, 0.0, 18.0, 100.0] {
                if (temp <= 1800.0 && tint < 0.0) || (temp <= 2856.0 && tint <= -100.0) {
                    // Large positive Duv at low CCT crosses CIE 1931 z = 0 (u + 10v >= 4).
                    assert!(
                        cct_tint_to_xy(temp, tint).is_err(),
                        "expected out-of-gamut for temp={temp} tint={tint}"
                    );
                    continue;
                }
                let xy = cct_tint_to_xy(temp, tint)
                    .unwrap_or_else(|e| panic!("temp={temp} tint={tint}: {e}"));
                checked += 1;
                let (rt, rtn) = xy_to_cct_tint(xy).unwrap();
                let tol_k = (temp * 1.0e-3).max(0.5);
                assert!(
                    (rt - temp).abs() <= tol_k,
                    "temp={temp} tint={tint} -> rt={rt}"
                );
                assert!(
                    (rtn - tint).abs() <= 0.1,
                    "temp={temp} tint={tint} -> rtn={rtn}"
                );
            }
        }
        assert_eq!(checked, 32);
        assert!(cct_tint_to_xy(f32::NAN, 0.0).is_err());
        assert!(cct_tint_to_xy(1000.0, 0.0).is_err());
        assert!(cct_tint_to_xy(5500.0, 200.0).is_err());
    }

    #[test]
    fn crs_develop_params_bidirectional_round_trip() {
        let mut crs = CrsSettings {
            white_balance: Some("Custom".to_owned()),
            temperature: Some(5600.0),
            tint: Some(12.0),
            exposure_2012: Some(1.25),
            highlights_2012: Some(-45.0),
            shadows_2012: Some(35.0),
            whites_2012: Some(-20.0),
            clarity_2012: Some(15.0),
            luminance_smoothing: Some(25.0),
            luminance_noise_reduction_detail: Some(60.0),
            color_noise_reduction: Some(40.0),
            auto_lateral_ca: Some(true),
            defringe_purple_amount: Some(8.0),
            contrast_2012: Some(10.0),
            blacks_2012: Some(-5.0),
            vibrance: Some(20.0),
            has_crop: Some(true),
            crop_top: Some(0.1),
            tone_curve_pv2012: vec![(0, 0), (128, 140), (255, 255)],
            ..CrsSettings::default()
        };
        // Synthetic invertible diagonal-dominant camera matrix (not a real camera matrix).
        let mut params = DevelopParams {
            color_matrix_1: [[0.8, -0.1, -0.05], [-0.2, 1.0, 0.2], [-0.05, 0.15, 0.7]],
            ..DevelopParams::default()
        };
        let report = apply_crs_to_develop_params(&crs, &mut params).unwrap();
        assert!(report.mapped_fields.contains(&"AutoLateralCA"));
        assert!(report.approximate_fields.contains(&"Exposure2012"));
        assert!(report.approximate_fields.contains(&"Temperature"));
        assert!(report.unmapped_fields.contains(&"Contrast2012"));
        assert!(report.unmapped_fields.contains(&"Blacks2012"));
        assert!(report.unmapped_fields.contains(&"Vibrance"));
        assert!(report.unmapped_fields.contains(&"HasCrop"));
        assert!(report.unmapped_fields.contains(&"ToneCurvePV2012"));

        let back = develop_params_to_crs(&params).unwrap();
        assert!((back.temperature.unwrap() - 5600.0).abs() < 1.0);
        assert!((back.tint.unwrap() - 12.0).abs() < 0.05);
        assert!((back.exposure_2012.unwrap() - 1.25).abs() < 1.0e-5);
        assert!((back.highlights_2012.unwrap() - (-45.0)).abs() < 1.0e-4);
        assert!((back.shadows_2012.unwrap() - 35.0).abs() < 1.0e-4);
        assert!((back.whites_2012.unwrap() - (-20.0)).abs() < 1.0e-4);
        assert!((back.clarity_2012.unwrap() - 15.0).abs() < 1.0e-4);
        assert!((back.luminance_smoothing.unwrap() - 25.0).abs() < 1.0e-4);
        assert!((back.luminance_noise_reduction_detail.unwrap() - 60.0).abs() < 1.0e-4);
        assert!((back.color_noise_reduction.unwrap() - 40.0).abs() < 1.0e-4);
        assert_eq!(back.auto_lateral_ca, Some(true));
        assert!((back.defringe_purple_amount.unwrap() - 8.0).abs() < 1.0e-4);
        assert_eq!(back.has_settings, Some(true));

        // Reject invalid CrsSettings.
        crs.exposure_2012 = Some(f32::INFINITY);
        assert!(crs_to_develop_params(&crs).is_err());
    }
}
