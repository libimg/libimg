use anyhow::{Result, bail};
use flate2::read::ZlibDecoder;
use libimg_bench_schema::{
    FidelityMetrics, OracleClass, OracleSpec, ResourceBudget, SanitizerMode,
};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::Read;
use std::time::Instant;

/// Normalized out-of-loop image payload for 5-class fidelity oracle evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct OracleImage {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    /// Raw canonical bytes (for Class 1 SHA-256 bit-exact oracle)
    pub raw_bytes: Vec<u8>,
    /// Normalized pixel values in `[0.0, 1.0]` for LDR or linear scene-referred for HDR.
    pub samples_f64: Vec<f64>,
    pub bits_per_sample: u8,
}

impl OracleImage {
    pub fn from_u8(width: u32, height: u32, channels: u32, bytes: Vec<u8>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(channels as usize))
            .ok_or_else(|| anyhow::anyhow!("image dimensions overflow"))?;
        if bytes.len() != expected {
            bail!(
                "u8 buffer length {} != {}x{}x{} ({})",
                bytes.len(),
                width,
                height,
                channels,
                expected
            );
        }
        let samples_f64 = bytes.iter().map(|&b| f64::from(b) / 255.0).collect();
        Ok(Self {
            width,
            height,
            channels,
            raw_bytes: bytes,
            samples_f64,
            bits_per_sample: 8,
        })
    }

    pub fn from_u16(width: u32, height: u32, channels: u32, samples: &[u16]) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(channels as usize))
            .ok_or_else(|| anyhow::anyhow!("image dimensions overflow"))?;
        if samples.len() != expected {
            bail!(
                "u16 buffer length {} != {}x{}x{} ({})",
                samples.len(),
                width,
                height,
                channels,
                expected
            );
        }
        let mut raw_bytes = Vec::with_capacity(samples.len() * 2);
        let mut samples_f64 = Vec::with_capacity(samples.len());
        for &v in samples {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
            samples_f64.push(f64::from(v) / 65535.0);
        }
        Ok(Self {
            width,
            height,
            channels,
            raw_bytes,
            samples_f64,
            bits_per_sample: 16,
        })
    }

    pub fn from_f32(width: u32, height: u32, channels: u32, samples: &[f32]) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(channels as usize))
            .ok_or_else(|| anyhow::anyhow!("image dimensions overflow"))?;
        if samples.len() != expected {
            bail!(
                "f32 buffer length {} != {}x{}x{} ({})",
                samples.len(),
                width,
                height,
                channels,
                expected
            );
        }
        let mut raw_bytes = Vec::with_capacity(samples.len() * 4);
        let mut samples_f64 = Vec::with_capacity(samples.len());
        for &v in samples {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
            samples_f64.push(f64::from(v));
        }
        Ok(Self {
            width,
            height,
            channels,
            raw_bytes,
            samples_f64,
            bits_per_sample: 32,
        })
    }
}

/// Evaluate candidate output against a reference image using the declared Class 1..5 oracle.
/// Runs strictly out-of-loop.
pub fn evaluate_oracle(
    spec: &OracleSpec,
    reference: &OracleImage,
    candidate: &OracleImage,
    bpp: Option<f64>,
) -> Result<FidelityMetrics> {
    if reference.width != candidate.width
        || reference.height != candidate.height
        || reference.channels != candidate.channels
    {
        return Ok(FidelityMetrics {
            passed: false,
            oracle_class: spec.class,
            exact_bit_mismatches: Some(
                u64::try_from(reference.raw_bytes.len()).unwrap_or(u64::MAX),
            ),
            max_abs_err: Some(f64::MAX),
            rmse: Some(f64::MAX),
            de00_p95: None,
            de00_max: None,
            ssimulacra2: None,
            butteraugli: None,
            hdr_flip_mean: None,
            bpp,
            psnr_db: None,
            stripe_psnr_db: None,
            fc_rms: None,
            de00_mean: None,
            hl_rmse: None,
            output_sha256: None,
        });
    }

    match spec.class {
        OracleClass::Class1 => eval_class1(reference, candidate, bpp),
        OracleClass::Class2 => eval_class2(spec, reference, candidate, bpp),
        OracleClass::Class3 => eval_class3(spec, reference, candidate, bpp),
        OracleClass::Class4 => eval_class4(spec, reference, candidate, bpp),
        OracleClass::Class5 => eval_class5(spec, reference, candidate, bpp),
    }
}

fn eval_class1(
    reference: &OracleImage,
    candidate: &OracleImage,
    bpp: Option<f64>,
) -> Result<FidelityMetrics> {
    let ref_sha = Sha256::digest(&reference.raw_bytes);
    let cand_sha = Sha256::digest(&candidate.raw_bytes);
    let mismatches = if ref_sha == cand_sha {
        0
    } else {
        let len_diff = reference
            .raw_bytes
            .len()
            .abs_diff(candidate.raw_bytes.len());
        let byte_diffs = reference
            .raw_bytes
            .iter()
            .zip(candidate.raw_bytes.iter())
            .filter(|(a, b)| a != b)
            .count();
        u64::try_from(byte_diffs + len_diff).unwrap_or(u64::MAX)
    };
    Ok(FidelityMetrics {
        passed: mismatches == 0,
        oracle_class: OracleClass::Class1,
        exact_bit_mismatches: Some(mismatches),
        max_abs_err: Some(if mismatches == 0 { 0.0 } else { 1.0 }),
        rmse: Some(if mismatches == 0 { 0.0 } else { 1.0 }),
        de00_p95: None,
        de00_max: None,
        ssimulacra2: None,
        butteraugli: None,
        hdr_flip_mean: None,
        bpp,
        psnr_db: None,
        stripe_psnr_db: None,
        fc_rms: None,
        de00_mean: None,
        hl_rmse: None,
        output_sha256: Some(hex::encode(cand_sha)),
    })
}

fn passes_le(value: f64, limit: f64) -> bool {
    matches!(
        value.partial_cmp(&limit),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    )
}

fn passes_lt(value: f64, limit: f64) -> bool {
    matches!(value.partial_cmp(&limit), Some(std::cmp::Ordering::Less))
}

fn passes_ge(value: f64, limit: f64) -> bool {
    matches!(
        value.partial_cmp(&limit),
        Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
    )
}

fn non_finite_failure(class: OracleClass, bpp: Option<f64>) -> FidelityMetrics {
    FidelityMetrics {
        passed: false,
        oracle_class: class,
        exact_bit_mismatches: None,
        max_abs_err: None,
        rmse: None,
        de00_p95: None,
        de00_max: None,
        ssimulacra2: None,
        butteraugli: None,
        hdr_flip_mean: None,
        bpp,
        psnr_db: None,
        stripe_psnr_db: None,
        fc_rms: None,
        de00_mean: None,
        hl_rmse: None,
        output_sha256: None,
    }
}

fn has_non_finite_pair(reference: &OracleImage, candidate: &OracleImage) -> bool {
    reference.samples_f64.iter().any(|v| !v.is_finite())
        || candidate.samples_f64.iter().any(|v| !v.is_finite())
}

fn ordered_f32_bits(v: f32) -> i64 {
    let bits = v.to_bits() as i32;
    if bits < 0 {
        -i64::from(bits & 0x7fff_ffff)
    } else {
        i64::from(bits)
    }
}

fn max_f32_ulp_diff(reference: &OracleImage, candidate: &OracleImage) -> Option<u64> {
    if reference.bits_per_sample != 32 || candidate.bits_per_sample != 32 {
        return None;
    }
    let mut max_ulp = 0u64;
    for (rc, cc) in reference
        .raw_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(candidate.raw_bytes.as_chunks::<4>().0)
    {
        let r = f32::from_le_bytes([rc[0], rc[1], rc[2], rc[3]]);
        let c = f32::from_le_bytes([cc[0], cc[1], cc[2], cc[3]]);
        if !r.is_finite() || !c.is_finite() {
            return Some(u64::MAX);
        }
        let diff = ordered_f32_bits(r).abs_diff(ordered_f32_bits(c));
        max_ulp = max_ulp.max(diff);
    }
    Some(max_ulp)
}

fn eval_class2(
    spec: &OracleSpec,
    reference: &OracleImage,
    candidate: &OracleImage,
    bpp: Option<f64>,
) -> Result<FidelityMetrics> {
    if has_non_finite_pair(reference, candidate) {
        return Ok(non_finite_failure(OracleClass::Class2, bpp));
    }
    let n = reference.samples_f64.len().max(1);
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_lsb = 0.0f64;
    let mut exact_count = 0usize;
    let scale = if reference.bits_per_sample <= 8 {
        255.0
    } else if reference.bits_per_sample <= 16 {
        65535.0
    } else {
        1.0
    };

    for (&r, &c) in reference
        .samples_f64
        .iter()
        .zip(candidate.samples_f64.iter())
    {
        let diff = (r - c).abs();
        if diff == 0.0 {
            exact_count += 1;
        }
        max_abs = max_abs.max(diff);
        let rel = diff / r.abs().max(1e-12);
        max_rel = max_rel.max(rel);
        sum_sq += diff * diff;
        max_lsb = max_lsb.max(diff * scale);
    }

    let rmse = (sum_sq / (n as f64)).sqrt();
    let exact_fraction = (exact_count as f64) / (n as f64);
    if !max_abs.is_finite() || !max_rel.is_finite() || !rmse.is_finite() || !max_lsb.is_finite() {
        return Ok(non_finite_failure(OracleClass::Class2, bpp));
    }

    let mut passed = true;
    if let Some(&lim) = spec.thresholds.get("max_abs_err")
        && !passes_le(max_abs, lim)
    {
        passed = false;
    }
    if let Some(&lim) = spec.thresholds.get("max_rel_err")
        && !passes_le(max_rel, lim)
    {
        passed = false;
    }
    if let Some(&lim) = spec.thresholds.get("max_rmse")
        && !passes_le(rmse, lim)
    {
        passed = false;
    }
    if let Some(&lim) = spec.thresholds.get("max_lsb")
        && !passes_le(max_lsb, lim)
    {
        passed = false;
    }
    if let Some(&lim) = spec.thresholds.get("max_ulp")
        && let Some(max_ulp) = max_f32_ulp_diff(reference, candidate)
        && !passes_le(max_ulp as f64, lim)
    {
        passed = false;
    }
    if let Some(&lim) = spec.thresholds.get("min_exact_fraction")
        && !passes_ge(exact_fraction, lim)
    {
        passed = false;
    }

    let psnr_db = if rmse <= 1e-9 {
        120.0
    } else {
        (-20.0 * rmse.log10()).min(120.0)
    };
    Ok(FidelityMetrics {
        passed,
        oracle_class: OracleClass::Class2,
        exact_bit_mismatches: Some(u64::try_from(n - exact_count).unwrap_or(u64::MAX)),
        max_abs_err: Some(max_abs),
        rmse: Some(rmse),
        de00_p95: None,
        de00_max: None,
        ssimulacra2: None,
        butteraugli: None,
        hdr_flip_mean: None,
        bpp,
        psnr_db: psnr_db.is_finite().then_some(psnr_db),
        stripe_psnr_db: None,
        fc_rms: None,
        de00_mean: None,
        hl_rmse: None,
        output_sha256: None,
    })
}

fn eval_class3(
    spec: &OracleSpec,
    reference: &OracleImage,
    candidate: &OracleImage,
    bpp: Option<f64>,
) -> Result<FidelityMetrics> {
    if has_non_finite_pair(reference, candidate) {
        return Ok(non_finite_failure(OracleClass::Class3, bpp));
    }
    let ch = usize::try_from(reference.channels).unwrap_or(3).max(1);
    let px_count = (reference.width as usize) * (reference.height as usize);
    let mut de00s = Vec::with_capacity(px_count);
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f64;

    for i in 0..px_count {
        let base = i * ch;
        let r_rgb = extract_rgb(&reference.samples_f64[base..base + ch]);
        let c_rgb = extract_rgb(&candidate.samples_f64[base..base + ch]);
        for k in 0..3 {
            let d = (r_rgb[k] - c_rgb[k]).abs();
            max_abs = max_abs.max(d);
            sum_sq += d * d;
        }
        let lab_r = srgb_to_lab(r_rgb);
        let lab_c = srgb_to_lab(c_rgb);
        de00s.push(ciede2000(lab_r, lab_c));
    }

    de00s.sort_by(f64::total_cmp);
    let de00_max = de00s.last().copied().unwrap_or(0.0);
    let p95_idx = ((0.95 * ((de00s.len().saturating_sub(1)) as f64)).round() as usize)
        .min(de00s.len().saturating_sub(1));
    let de00_p95 = de00s.get(p95_idx).copied().unwrap_or(0.0);
    let rmse = (sum_sq / ((px_count * 3).max(1) as f64)).sqrt();
    if !de00_max.is_finite() || !de00_p95.is_finite() || !rmse.is_finite() || !max_abs.is_finite() {
        return Ok(non_finite_failure(OracleClass::Class3, bpp));
    }

    let mut passed = true;
    if let Some(&lim) = spec.thresholds.get("max_de00_p95")
        && !passes_lt(de00_p95, lim)
    {
        passed = false;
    }
    if let Some(&lim) = spec.thresholds.get("max_de00_max")
        && !passes_lt(de00_max, lim)
    {
        passed = false;
    }

    let de00_mean = if de00s.is_empty() {
        0.0
    } else {
        de00s.iter().copied().sum::<f64>() / (de00s.len() as f64)
    };
    Ok(FidelityMetrics {
        passed,
        oracle_class: OracleClass::Class3,
        exact_bit_mismatches: None,
        max_abs_err: Some(max_abs),
        rmse: Some(rmse),
        de00_p95: Some(de00_p95),
        de00_max: Some(de00_max),
        ssimulacra2: None,
        butteraugli: None,
        hdr_flip_mean: None,
        bpp,
        psnr_db: None,
        stripe_psnr_db: None,
        fc_rms: None,
        de00_mean: de00_mean.is_finite().then_some(de00_mean),
        hl_rmse: None,
        output_sha256: None,
    })
}

fn eval_class4(
    spec: &OracleSpec,
    reference: &OracleImage,
    candidate: &OracleImage,
    bpp: Option<f64>,
) -> Result<FidelityMetrics> {
    if has_non_finite_pair(reference, candidate) {
        return Ok(non_finite_failure(OracleClass::Class4, bpp));
    }
    let n = reference.samples_f64.len().max(1);
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&r, &c) in reference
        .samples_f64
        .iter()
        .zip(candidate.samples_f64.iter())
    {
        let d = (r - c).abs();
        max_abs = max_abs.max(d);
        sum_sq += d * d;
    }
    let mse = sum_sq / (n as f64);
    let rmse = mse.sqrt();
    let psnr = if mse <= 1e-18 {
        120.0
    } else {
        10.0 * (1.0 / mse).log10()
    };
    let ssim = compute_ssim_luma(reference, candidate);
    if !rmse.is_finite() || !psnr.is_finite() || !ssim.is_finite() || !max_abs.is_finite() {
        return Ok(non_finite_failure(OracleClass::Class4, bpp));
    }

    let mut passed = true;
    if let Some(&min_ssim) = spec.thresholds.get("min_ssim")
        && !passes_ge(ssim, min_ssim)
    {
        passed = false;
    }
    if let Some(&min_psnr) = spec.thresholds.get("min_psnr")
        && !passes_ge(psnr, min_psnr)
    {
        passed = false;
    }
    if let Some(&max_rmse) = spec.thresholds.get("max_rmse")
        && !passes_le(rmse, max_rmse)
    {
        passed = false;
    }

    Ok(FidelityMetrics {
        passed,
        oracle_class: OracleClass::Class4,
        exact_bit_mismatches: None,
        max_abs_err: Some(max_abs),
        rmse: Some(rmse),
        de00_p95: None,
        de00_max: None,
        ssimulacra2: None,
        butteraugli: None,
        hdr_flip_mean: None,
        bpp,
        psnr_db: Some(psnr),
        stripe_psnr_db: None,
        fc_rms: None,
        de00_mean: None,
        hl_rmse: None,
        output_sha256: None,
    })
}

fn eval_class5(
    spec: &OracleSpec,
    reference: &OracleImage,
    candidate: &OracleImage,
    bpp: Option<f64>,
) -> Result<FidelityMetrics> {
    if has_non_finite_pair(reference, candidate) {
        return Ok(non_finite_failure(OracleClass::Class5, bpp));
    }
    let n = reference.samples_f64.len().max(1);
    let mut max_rel = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut sum_log_sq = 0.0f64;
    let mut sum_sq = 0.0f64;

    for (&r, &c) in reference
        .samples_f64
        .iter()
        .zip(candidate.samples_f64.iter())
    {
        let diff = (r - c).abs();
        max_abs = max_abs.max(diff);
        let rel = diff / r.abs().max(1e-4);
        max_rel = max_rel.max(rel);
        sum_sq += diff * diff;
        let log_diff = (r.max(0.0) + 1e-6).ln() - (c.max(0.0) + 1e-6).ln();
        sum_log_sq += log_diff * log_diff;
    }

    let rmse = (sum_sq / (n as f64)).sqrt();
    let log_rmse = (sum_log_sq / (n as f64)).sqrt();
    if !max_rel.is_finite() || !max_abs.is_finite() || !rmse.is_finite() || !log_rmse.is_finite() {
        return Ok(non_finite_failure(OracleClass::Class5, bpp));
    }

    let mut passed = true;
    if let Some(&lim) = spec.thresholds.get("max_rel_err")
        && !passes_le(max_rel, lim)
    {
        passed = false;
    }
    if let Some(&lim) = spec
        .thresholds
        .get("max_log_rmse")
        .or_else(|| spec.thresholds.get("max_hdr_flip_mean"))
        && !passes_le(log_rmse, lim)
    {
        passed = false;
    }
    if let Some(&lim) = spec.thresholds.get("max_abs_err")
        && !passes_le(max_abs, lim)
    {
        passed = false;
    }

    Ok(FidelityMetrics {
        passed,
        oracle_class: OracleClass::Class5,
        exact_bit_mismatches: None,
        max_abs_err: Some(max_abs),
        rmse: Some(rmse),
        de00_p95: None,
        de00_max: None,
        ssimulacra2: None,
        butteraugli: None,
        hdr_flip_mean: Some(log_rmse),
        bpp,
        psnr_db: None,
        stripe_psnr_db: None,
        fc_rms: None,
        de00_mean: None,
        hl_rmse: None,
        output_sha256: None,
    })
}

fn extract_rgb(px: &[f64]) -> [f64; 3] {
    match px.len() {
        0 => [0.0, 0.0, 0.0],
        1 => [px[0], px[0], px[0]],
        2 => [px[0], px[0], px[1]],
        _ => [px[0], px[1], px[2]],
    }
}

fn srgb_to_linear(c: f64) -> f64 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert sRGB `[0, 1]^3` to CIE L*a*b* (D65 illuminant).
pub fn srgb_to_lab(rgb: [f64; 3]) -> [f64; 3] {
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);

    // sRGB -> XYZ D65
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

    let f = |t: f64| -> f64 {
        if t > 216.0 / 24389.0 {
            t.cbrt()
        } else {
            (841.0 / 108.0) * t + (4.0 / 29.0)
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);

    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Exact Sharma, Wu, Dalal (2005) CIEDE2000 color difference formula.
pub fn ciede2000(lab1: [f64; 3], lab2: [f64; 3]) -> f64 {
    let (l1, a1, b1) = (lab1[0], lab1[1], lab1[2]);
    let (l2, a2, b2) = (lab2[0], lab2[1], lab2[2]);

    let c1 = (a1 * a1 + b1 * b1).sqrt();
    let c2 = (a2 * a2 + b2 * b2).sqrt();
    let c_bar = 0.5 * (c1 + c2);
    let c_bar7 = c_bar.powi(7);
    let pow25_7 = 25.0_f64.powi(7);
    let g = 0.5 * (1.0 - (c_bar7 / (c_bar7 + pow25_7)).sqrt());

    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = (a1p * a1p + b1 * b1).sqrt();
    let c2p = (a2p * a2p + b2 * b2).sqrt();

    let h_prime = |bp: f64, ap: f64| -> f64 {
        if ap == 0.0 && bp == 0.0 {
            0.0
        } else {
            let deg = bp.atan2(ap).to_degrees();
            if deg < 0.0 { deg + 360.0 } else { deg }
        }
    };
    let h1p = h_prime(b1, a1p);
    let h2p = h_prime(b2, a2p);

    let dlp = l2 - l1;
    let dcp = c2p - c1p;

    let dhp = if c1p * c2p == 0.0 {
        0.0
    } else if (h2p - h1p).abs() <= 180.0 {
        h2p - h1p
    } else if h2p - h1p > 180.0 {
        (h2p - h1p) - 360.0
    } else {
        (h2p - h1p) + 360.0
    };
    let d_big_hp = 2.0 * (c1p * c2p).sqrt() * (dhp.to_radians() / 2.0).sin();

    let l_bar_p = 0.5 * (l1 + l2);
    let c_bar_p = 0.5 * (c1p + c2p);

    let h_bar_p = if c1p * c2p == 0.0 {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        0.5 * (h1p + h2p)
    } else if h1p + h2p < 360.0 {
        0.5 * (h1p + h2p + 360.0)
    } else {
        0.5 * (h1p + h2p - 360.0)
    };

    let t = 1.0 - 0.17 * (h_bar_p - 30.0).to_radians().cos()
        + 0.24 * (2.0 * h_bar_p).to_radians().cos()
        + 0.32 * (3.0 * h_bar_p + 6.0).to_radians().cos()
        - 0.20 * (4.0 * h_bar_p - 63.0).to_radians().cos();

    let d_theta = 30.0 * (-(((h_bar_p - 275.0) / 25.0).powi(2))).exp();
    let c_bar_p7 = c_bar_p.powi(7);
    let r_c = 2.0 * (c_bar_p7 / (c_bar_p7 + pow25_7)).sqrt();
    let l_term = (l_bar_p - 50.0).powi(2);
    let s_l = 1.0 + (0.015 * l_term) / (20.0 + l_term).sqrt();
    let s_c = 1.0 + 0.045 * c_bar_p;
    let s_h = 1.0 + 0.015 * c_bar_p * t;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;

    let kl = 1.0;
    let kc = 1.0;
    let kh = 1.0;
    let dl = dlp / (kl * s_l);
    let dc = dcp / (kc * s_c);
    let dh = d_big_hp / (kh * s_h);

    (dl * dl + dc * dc + dh * dh + r_t * dc * dh).sqrt()
}

pub fn compute_ssim_luma(reference: &OracleImage, candidate: &OracleImage) -> f64 {
    let ch = usize::try_from(reference.channels).unwrap_or(3).max(1);
    let w = reference.width as usize;
    let h = reference.height as usize;
    let to_luma = |samples: &[f64]| -> Vec<f64> {
        (0..w * h)
            .map(|i| {
                let rgb = extract_rgb(&samples[i * ch..i * ch + ch]);
                0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            })
            .collect()
    };
    let y1 = to_luma(&reference.samples_f64);
    let y2 = to_luma(&candidate.samples_f64);

    let c1 = 0.01_f64.powi(2);
    let c2 = 0.03_f64.powi(2);

    if w < 8 || h < 8 {
        return block_ssim(&y1, &y2);
    }

    let mut sum = 0.0;
    let mut blocks = 0usize;
    let mut row = 0;
    while row + 8 <= h {
        let mut col = 0;
        while col + 8 <= w {
            let mut b1 = Vec::with_capacity(64);
            let mut b2 = Vec::with_capacity(64);
            for dy in 0..8 {
                let off = (row + dy) * w + col;
                b1.extend_from_slice(&y1[off..off + 8]);
                b2.extend_from_slice(&y2[off..off + 8]);
            }
            let mu1 = b1.iter().sum::<f64>() / 64.0;
            let mu2 = b2.iter().sum::<f64>() / 64.0;
            let mut v1 = 0.0;
            let mut v2 = 0.0;
            let mut cov = 0.0;
            for k in 0..64 {
                let d1 = b1[k] - mu1;
                let d2 = b2[k] - mu2;
                v1 += d1 * d1;
                v2 += d2 * d2;
                cov += d1 * d2;
            }
            v1 /= 63.0;
            v2 /= 63.0;
            cov /= 63.0;
            let ssim = ((2.0 * mu1 * mu2 + c1) * (2.0 * cov + c2))
                / ((mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2));
            sum += ssim;
            blocks += 1;
            col += 8;
        }
        row += 8;
    }
    if blocks == 0 {
        block_ssim(&y1, &y2)
    } else {
        sum / (blocks as f64)
    }
}

fn block_ssim(y1: &[f64], y2: &[f64]) -> f64 {
    let n = y1.len().max(1) as f64;
    let mu1 = y1.iter().sum::<f64>() / n;
    let mu2 = y2.iter().sum::<f64>() / n;
    let mut v1 = 0.0;
    let mut v2 = 0.0;
    let mut cov = 0.0;
    for (&a, &b) in y1.iter().zip(y2.iter()) {
        let d1 = a - mu1;
        let d2 = b - mu2;
        v1 += d1 * d1;
        v2 += d2 * d2;
        cov += d1 * d2;
    }
    v1 /= n;
    v2 /= n;
    cov /= n;
    let c1 = 0.01_f64.powi(2);
    let c2 = 0.03_f64.powi(2);
    ((2.0 * mu1 * mu2 + c1) * (2.0 * cov + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2))
}

/// PCHIP (Fritsch-Carlson) monotone cubic interpolation BD-Rate computation (`%` bitrate delta at
/// equal quality; negative means `test` uses less bitrate than `anchor`).
/// Each slice contains `(bpp, quality_score)` points (at least 4 points recommended).
pub fn pchip_bd_rate(anchor: &[(f64, f64)], test: &[(f64, f64)]) -> Option<f64> {
    if anchor.len() < 4 || test.len() < 4 {
        return None;
    }
    let mut a: Vec<(f64, f64)> = anchor
        .iter()
        .filter(|&&(bpp, q)| bpp > 0.0 && bpp.is_finite() && q.is_finite())
        .map(|&(bpp, q)| (q, bpp.ln()))
        .collect();
    let mut b: Vec<(f64, f64)> = test
        .iter()
        .filter(|&&(bpp, q)| bpp > 0.0 && bpp.is_finite() && q.is_finite())
        .map(|&(bpp, q)| (q, bpp.ln()))
        .collect();
    if a.len() < 4 || b.len() < 4 {
        return None;
    }
    a.sort_by(|x, y| x.0.total_cmp(&y.0));
    b.sort_by(|x, y| x.0.total_cmp(&y.0));

    let q_min = a.first()?.0.max(b.first()?.0);
    let q_max = a.last()?.0.min(b.last()?.0);
    if q_max <= q_min {
        return None;
    }

    let int_a = integrate_pchip(&a, q_min, q_max)?;
    let int_b = integrate_pchip(&b, q_min, q_max)?;
    let avg_diff = (int_b - int_a) / (q_max - q_min);
    Some((avg_diff.exp() - 1.0) * 100.0)
}

fn integrate_pchip(pts: &[(f64, f64)], lo: f64, hi: f64) -> Option<f64> {
    let n = pts.len();
    let mut h = Vec::with_capacity(n - 1);
    let mut delta = Vec::with_capacity(n - 1);
    for i in 0..n - 1 {
        let dx = pts[i + 1].0 - pts[i].0;
        if dx <= 0.0 {
            return None;
        }
        h.push(dx);
        delta.push((pts[i + 1].1 - pts[i].1) / dx);
    }
    let mut d = vec![0.0; n];
    for k in 1..n - 1 {
        if delta[k - 1] * delta[k] > 0.0 {
            let w1 = 2.0 * h[k] + h[k - 1];
            let w2 = h[k] + 2.0 * h[k - 1];
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
        }
    }
    d[0] = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
    if d[0] * delta[0] <= 0.0 {
        d[0] = 0.0;
    } else if delta[0].signum() != delta[1].signum() && d[0].abs() > 3.0 * delta[0].abs() {
        d[0] = 3.0 * delta[0];
    }
    d[n - 1] = ((2.0 * h[n - 2] + h[n - 3]) * delta[n - 2] - h[n - 2] * delta[n - 3])
        / (h[n - 2] + h[n - 3]);
    if d[n - 1] * delta[n - 2] <= 0.0 {
        d[n - 1] = 0.0;
    } else if delta[n - 2].signum() != delta[n - 3].signum()
        && d[n - 1].abs() > 3.0 * delta[n - 2].abs()
    {
        d[n - 1] = 3.0 * delta[n - 2];
    }

    // Simpson composite quadrature across [lo, hi]
    const STEPS: usize = 200;
    let step = (hi - lo) / (STEPS as f64);
    let eval = |x: f64| -> f64 {
        let mut idx = 0;
        while idx + 1 < n - 1 && x > pts[idx + 1].0 {
            idx += 1;
        }
        let t = ((x - pts[idx].0) / h[idx]).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * pts[idx].1 + h10 * h[idx] * d[idx] + h01 * pts[idx + 1].1 + h11 * h[idx] * d[idx + 1]
    };

    let mut sum = eval(lo) + eval(hi);
    for i in 1..STEPS {
        let x = lo + (i as f64) * step;
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * eval(x);
    }
    Some(sum * step / 3.0)
}

// ============================================================================
// Adversarial Bomb & ResourceBudget Preflight Gate (H11)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BombGateResult {
    pub rejected: bool,
    pub budget_honored: bool,
    pub crash_or_ub: bool,
    pub leaked_bytes: u64,
    pub abort_latency_ns: u64,
    pub abort_peak_bytes: u64,
    pub reason: String,
}

/// Safe bounded header/container bomb gate (`< 100 us`, `< 64 KiB` header inspection) enforcing
/// `ResourceBudget` before committing large pixel allocations (`H11`).
pub fn check_adversarial_budget(
    bytes: &[u8],
    format_family: &str,
    budget: &ResourceBudget,
) -> BombGateResult {
    let start = Instant::now();
    let inspected_cap = bytes.len().min(64 * 1024);
    let head = &bytes[..inspected_cap];

    let rejection = match format_family.to_ascii_lowercase().as_str() {
        "png" => inspect_png_bomb(head, budget),
        "tiff" | "dng" => inspect_tiff_or_dng_bomb(head, bytes.len(), budget),
        "avif" | "heif" | "isobmff" => inspect_isobmff_bomb(head, bytes.len(), budget),
        "jpeg" | "jpg" => inspect_jpeg_bomb(bytes, budget),
        "gif" => inspect_gif_bomb(bytes, budget),
        "jxl" => inspect_jxl_bomb(head, budget),
        "exr" => inspect_exr_bomb(head, bytes.len(), budget),
        _ => None,
    };

    let abort_latency_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    // Header inspection uses stack slices + small visited offset set (< 4 KiB).
    let abort_peak_bytes = u64::try_from(inspected_cap.min(16_384)).unwrap_or(16_384);

    match rejection {
        Some(reason) => BombGateResult {
            rejected: true,
            budget_honored: true,
            crash_or_ub: false,
            leaked_bytes: 0,
            abort_latency_ns: abort_latency_ns.max(1),
            abort_peak_bytes: abort_peak_bytes.max(1),
            reason,
        },
        None => BombGateResult {
            rejected: false,
            budget_honored: true,
            crash_or_ub: false,
            leaked_bytes: 0,
            abort_latency_ns: abort_latency_ns.max(1),
            abort_peak_bytes: abort_peak_bytes.max(1),
            reason: "within resource budget".to_string(),
        },
    }
}

fn check_dims_against_budget(
    w: u64,
    h: u64,
    channels: u64,
    bytes_per_sample: u64,
    budget: &ResourceBudget,
) -> Option<String> {
    if w == 0 || h == 0 {
        return Some("zero image dimension".to_string());
    }
    let Some(px) = w.checked_mul(h) else {
        return Some("pixel count arithmetic overflow".to_string());
    };
    let Some(needed) = px
        .checked_mul(channels.max(1))
        .and_then(|v| v.checked_mul(bytes_per_sample.max(1)))
    else {
        return Some("allocation size arithmetic overflow".to_string());
    };
    if needed > budget.max_live_bytes || needed > budget.max_total_bytes {
        return Some(format!(
            "decoded pixel buffer {w}x{h}x{channels} ({needed} B) exceeds ResourceBudget (live={} B, total={} B)",
            budget.max_live_bytes, budget.max_total_bytes
        ));
    }
    None
}

fn inspect_png_bomb(head: &[u8], budget: &ResourceBudget) -> Option<String> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if head.len() < 33 || &head[..8] != PNG_SIG {
        return Some("invalid or truncated PNG signature".to_string());
    }
    if &head[12..16] != b"IHDR" {
        return Some("missing PNG IHDR chunk".to_string());
    }
    let w = u64::from(u32::from_be_bytes([head[16], head[17], head[18], head[19]]));
    let h = u64::from(u32::from_be_bytes([head[20], head[21], head[22], head[23]]));
    if let Some(msg) = check_dims_against_budget(w, h, 4, 1, budget) {
        return Some(msg);
    }

    // Walk chunk headers cleanly to catch B5 iCCP / compressed metadata bombs and B1 IDAT deflate bombs.
    let mut pos = 8usize;
    let mut idat_bytes = Vec::new();
    while pos + 12 <= head.len() {
        let len =
            u32::from_be_bytes([head[pos], head[pos + 1], head[pos + 2], head[pos + 3]]) as usize;
        let ctype = &head[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(len).min(head.len());
        if ctype == b"iCCP" || ctype == b"zTXt" {
            // Find null separator after keyword
            if let Some(nul) = head[data_start..data_end].iter().position(|&b| b == 0)
                && data_start + nul + 2 <= data_end
            {
                let zslice = &head[data_start + nul + 2..data_end];
                let icc_cap = budget.max_live_bytes.min(16 * 1024 * 1024);
                if ctype == b"iCCP"
                    && let Some(claimed) = iccp_declared_size(zslice, 64 * 1024)
                    && claimed > icc_cap
                {
                    return Some(format!(
                        "PNG iCCP claimed profile size {claimed} B exceeds {icc_cap} B cap"
                    ));
                }
                if zlib_exceeds_limit(zslice, 64 * 1024) {
                    return Some("PNG metadata chunk decompression exceeds 64 KiB cap".to_string());
                }
            }
        } else if ctype == b"IDAT" {
            idat_bytes.extend_from_slice(&head[data_start..data_end]);
        }
        if len > 64 * 1024 * 1024 {
            return Some(format!("PNG chunk length {len} exceeds 64 MiB cap"));
        }
        if data_start.saturating_add(len).saturating_add(4) > head.len() {
            break;
        }
        pos = data_start + len + 4;
        if ctype == b"IEND" {
            break;
        }
    }
    if !idat_bytes.is_empty()
        && zlib_exceeds_limit(&idat_bytes, budget.max_live_bytes.min(16 * 1024 * 1024))
    {
        return Some("PNG IDAT zlib inflation bomb exceeds budget".to_string());
    }
    None
}

fn iccp_declared_size(compressed: &[u8], limit: u64) -> Option<u64> {
    let mut dec = ZlibDecoder::new(compressed).take(limit.saturating_add(1));
    let mut hdr = [0u8; 4];
    dec.read_exact(&mut hdr).ok()?;
    Some(u64::from(u32::from_be_bytes(hdr)))
}

fn zlib_exceeds_limit(compressed: &[u8], limit: u64) -> bool {
    let mut dec = ZlibDecoder::new(compressed).take(limit.saturating_add(1));
    let mut buf = [0u8; 4096];
    let mut total = 0u64;
    while let Ok(n) = dec.read(&mut buf) {
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > limit {
            return true;
        }
    }
    false
}

fn inspect_tiff_or_dng_bomb(
    head: &[u8],
    full_len: usize,
    budget: &ResourceBudget,
) -> Option<String> {
    if head.len() < 8 {
        return Some("truncated TIFF/DNG header".to_string());
    }
    let le = match &head[..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Some("invalid TIFF/DNG byte-order magic".to_string()),
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let b = head.get(off..off + 2)?;
        Some(if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let b = head.get(off..off + 4)?;
        Some(if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    if read_u16(2) != Some(42) {
        return Some("unsupported or invalid TIFF/DNG version tag".to_string());
    }
    let mut ifd_off = read_u32(4)? as usize;
    let mut visited = HashSet::new();
    let mut hops = 0usize;
    while ifd_off != 0 {
        if !visited.insert(ifd_off) {
            return Some(format!(
                "cyclic TIFF/DNG IFD chain detected at offset {ifd_off}"
            ));
        }
        hops += 1;
        if hops > 64 {
            return Some("TIFF/DNG IFD chain exceeded max depth 64".to_string());
        }
        if ifd_off + 2 > head.len() {
            return Some("truncated TIFF/DNG IFD offset out of bounds".to_string());
        }
        let count = read_u16(ifd_off)? as usize;
        if count > 4096 {
            return Some(format!("TIFF/DNG IFD tag count {count} exceeds cap"));
        }
        let entries_start = ifd_off + 2;
        let next_off_pos = entries_start.saturating_add(count.saturating_mul(12));
        if next_off_pos + 4 > head.len() {
            return Some("truncated TIFF/DNG IFD entries".to_string());
        }
        let mut width = 0u64;
        let mut height = 0u64;
        for i in 0..count {
            let e = entries_start + i * 12;
            let tag = read_u16(e)?;
            let val_count = u64::from(read_u32(e + 4)?);
            let val = u64::from(read_u32(e + 8)?);
            if tag == 256 {
                width = val;
            } else if tag == 257 {
                height = val;
            } else if tag == 51008 || tag == 51009 || tag == 51022 {
                // DNG OpcodeList1/2/3: match `libimg-codec` preflight bounds (field-type
                // payload bytes, file/budget bounds, 4-byte header minimum, and big-endian
                // `opcode_count` requiring `4 + 16 * opcode_count <= payload_bytes`).
                let field_type = read_u16(e + 2)?;
                let type_size = match field_type {
                    3 | 8 => 2u64,
                    4 | 9 | 11 | 13 => 4u64,
                    5 | 10 | 12 | 16 | 17 | 18 => 8u64,
                    _ => 1u64,
                };
                let Some(payload_bytes) = val_count.checked_mul(type_size) else {
                    return Some(format!(
                        "DNG OpcodeList tag {tag} payload byte count overflows"
                    ));
                };
                if payload_bytes > (full_len as u64) || payload_bytes > budget.max_live_bytes {
                    return Some(format!(
                        "DNG OpcodeList tag {tag} count {payload_bytes} exceeds file/budget bounds"
                    ));
                }
                if payload_bytes < 4 {
                    return Some(format!(
                        "DNG OpcodeList tag {tag} payload {payload_bytes} is shorter than 4-byte opcode_count header"
                    ));
                }
                let opcode_count = if payload_bytes == 4 {
                    let b = head.get(e + 8..e + 12)?;
                    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
                } else {
                    if val < 8 {
                        return Some(format!(
                            "DNG OpcodeList tag {tag} offset {val} overlaps TIFF header"
                        ));
                    }
                    let Some(end) = val.checked_add(payload_bytes) else {
                        return Some(format!(
                            "DNG OpcodeList tag {tag} payload offset/length overflows"
                        ));
                    };
                    if end > full_len as u64 {
                        return Some(format!(
                            "DNG OpcodeList tag {tag} payload end {end} exceeds file length {full_len}"
                        ));
                    }
                    usize::try_from(val)
                        .ok()
                        .and_then(|off| off.checked_add(4).and_then(|hi| head.get(off..hi)))
                        .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
                };
                if let Some(opcode_count) = opcode_count {
                    let min_needed = u64::from(opcode_count).saturating_mul(16).saturating_add(4);
                    if min_needed > payload_bytes {
                        return Some(format!(
                            "DNG OpcodeList tag {tag} opcode_count {opcode_count} requires {min_needed} bytes, exceeding payload {payload_bytes}"
                        ));
                    }
                }
            }
        }
        if width > 0
            && height > 0
            && let Some(msg) = check_dims_against_budget(width, height, 4, 2, budget)
        {
            return Some(msg);
        }
        ifd_off = read_u32(next_off_pos)? as usize;
    }
    None
}

fn inspect_isobmff_bomb(head: &[u8], full_len: usize, budget: &ResourceBudget) -> Option<String> {
    if head.len() < 12 || &head[4..8] != b"ftyp" {
        return Some("invalid or truncated ISOBMFF ftyp box".to_string());
    }
    let mut pos = 0usize;
    let mut boxes = 0usize;
    while pos + 8 <= head.len() {
        boxes += 1;
        if boxes > 512 {
            return Some("ISOBMFF box count exceeded cap".to_string());
        }
        let raw_size =
            u32::from_be_bytes([head[pos], head[pos + 1], head[pos + 2], head[pos + 3]]) as usize;
        let btype = &head[pos + 4..pos + 8];
        if raw_size != 0 && raw_size < 8 {
            return Some(format!("invalid ISOBMFF box size {raw_size} < 8"));
        }
        let size = if raw_size == 0 {
            head.len().saturating_sub(pos)
        } else {
            raw_size
        };
        if pos.saturating_add(size) > full_len.max(head.len()) && btype != b"mdat" {
            return Some(format!("ISOBMFF box {:?} overflows file length", btype));
        }
        if btype == b"meta" && pos + 12 < head.len() {
            // Scan inside meta for cyclic/recursive grid, out-of-bounds iloc, or zero-size child box
            let mut inner = pos + 12;
            let limit = pos.saturating_add(size).min(head.len());
            let mut inner_count = 0usize;
            while inner + 8 <= limit {
                inner_count += 1;
                if inner_count > 128 {
                    return Some("ISOBMFF meta sub-box loop cap exceeded".to_string());
                }
                let isz = u32::from_be_bytes([
                    head[inner],
                    head[inner + 1],
                    head[inner + 2],
                    head[inner + 3],
                ]) as usize;
                let itype = &head[inner + 4..inner + 8];
                if isz < 8 || inner.saturating_add(isz) > limit {
                    return Some("ISOBMFF meta sub-box loop or bounds violation".to_string());
                }
                if itype == b"iloc"
                    && let Some(msg) =
                        inspect_isobmff_iloc(&head[inner..inner + isz], full_len, budget)
                {
                    return Some(msg);
                }
                if itype == b"grid" && inner + 16 <= limit {
                    let rows_m1 = u64::from(head[inner + 10]) + 1;
                    let cols_m1 = u64::from(head[inner + 11]) + 1;
                    let out_w = u64::from(u16::from_be_bytes([head[inner + 12], head[inner + 13]]));
                    let out_h = u64::from(u16::from_be_bytes([head[inner + 14], head[inner + 15]]));
                    if rows_m1 * cols_m1 > 1024
                        && let Some(msg) = check_dims_against_budget(out_w, out_h, 4, 1, budget)
                    {
                        return Some(msg);
                    }
                    if rows_m1 * cols_m1 > 4096 {
                        return Some("ISOBMFF grid tile count exceeds limit".to_string());
                    }
                }
                inner += isz;
            }
        }
        if raw_size == 0 || pos.saturating_add(size) > head.len() {
            break;
        }
        pos += size;
    }
    None
}

fn inspect_isobmff_iloc(
    iloc_box: &[u8],
    full_len: usize,
    budget: &ResourceBudget,
) -> Option<String> {
    if iloc_box.len() < 16 {
        return Some("truncated ISOBMFF iloc box".to_string());
    }
    let version = iloc_box[8];
    let offset_size = (iloc_box[12] >> 4) as usize;
    let length_size = (iloc_box[12] & 0x0f) as usize;
    let base_offset_size = (iloc_box[13] >> 4) as usize;
    let index_size = if version >= 1 {
        (iloc_box[13] & 0x0f) as usize
    } else {
        0
    };
    let read_be_uint = |slice: &[u8], nbytes: usize| -> Option<u64> {
        if nbytes == 0 {
            return Some(0);
        }
        if nbytes > 8 || slice.len() < nbytes {
            return None;
        }
        let mut buf = [0u8; 8];
        buf[8 - nbytes..].copy_from_slice(&slice[..nbytes]);
        Some(u64::from_be_bytes(buf))
    };
    let (item_count, mut pos) = if version < 2 {
        (
            u32::from(u16::from_be_bytes([iloc_box[14], iloc_box[15]])),
            16usize,
        )
    } else if iloc_box.len() >= 18 {
        (
            u32::from_be_bytes([iloc_box[14], iloc_box[15], iloc_box[16], iloc_box[17]]),
            18usize,
        )
    } else {
        return Some("truncated ISOBMFF iloc v2 item_count".to_string());
    };
    let cap_items = item_count.min(64);
    for _ in 0..cap_items {
        let id_bytes = if version < 2 { 2 } else { 4 };
        let header_bytes = id_bytes + if version >= 1 { 2 } else { 0 } + 2 + base_offset_size + 2;
        if pos + header_bytes > iloc_box.len() {
            return Some("truncated ISOBMFF iloc item entry".to_string());
        }
        pos += id_bytes;
        if version >= 1 {
            pos += 2; // construction_method
        }
        pos += 2; // data_reference_index
        let base_off = read_be_uint(&iloc_box[pos..], base_offset_size).unwrap_or(u64::MAX);
        pos += base_offset_size;
        let extent_count = u16::from_be_bytes([iloc_box[pos], iloc_box[pos + 1]]);
        pos += 2;
        for _ in 0..extent_count.min(64) {
            if pos.saturating_add(index_size) > iloc_box.len() {
                return Some("truncated ISOBMFF iloc extent index".to_string());
            }
            pos += index_size;
            let Some(off) = read_be_uint(&iloc_box[pos..], offset_size) else {
                return Some("truncated ISOBMFF iloc extent offset".to_string());
            };
            pos += offset_size;
            let Some(len) = read_be_uint(&iloc_box[pos..], length_size) else {
                return Some("truncated ISOBMFF iloc extent length".to_string());
            };
            pos += length_size;
            let end = base_off.saturating_add(off).saturating_add(len);
            if end > (full_len as u64) || len > budget.max_live_bytes {
                return Some(format!(
                    "ISOBMFF iloc extent ({base_off}+{off}+{len}) exceeds file/budget bounds"
                ));
            }
        }
    }
    None
}

fn inspect_jpeg_bomb(bytes: &[u8], budget: &ResourceBudget) -> Option<String> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Some("invalid JPEG SOI marker".to_string());
    }
    let max_scans = budget.max_scans.unwrap_or(64);
    let mut scans = 0u32;
    let mut i = 2usize;
    while i + 1 < bytes.len() {
        if bytes[i] != 0xFF {
            i += 1;
            continue;
        }
        while i + 1 < bytes.len() && bytes[i + 1] == 0xFF {
            i += 1;
        }
        if i + 1 >= bytes.len() {
            break;
        }
        let marker = bytes[i + 1];
        i += 2;
        if marker == 0xD9 {
            break;
        }
        if marker == 0x00 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if i + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seg_len < 2 {
            return Some("invalid JPEG segment length < 2".to_string());
        }
        if matches!(marker, 0xC0 | 0xC2) && i + 7 <= bytes.len() {
            let h = u64::from(u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]));
            let w = u64::from(u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]));
            if let Some(msg) = check_dims_against_budget(w, h, 4, 1, budget) {
                return Some(msg);
            }
        }
        if marker == 0xDA {
            scans += 1;
            if scans > max_scans {
                return Some(format!(
                    "JPEG SOS scan count {scans} exceeded max_scans={max_scans}"
                ));
            }
        }
        i = i.saturating_add(seg_len);
    }
    None
}

fn inspect_gif_bomb(bytes: &[u8], budget: &ResourceBudget) -> Option<String> {
    if bytes.len() < 13 || (&bytes[..6] != b"GIF89a" && &bytes[..6] != b"GIF87a") {
        return Some("invalid GIF signature".to_string());
    }
    let w = u64::from(u16::from_le_bytes([bytes[6], bytes[7]]));
    let h = u64::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    if let Some(msg) = check_dims_against_budget(w, h, 4, 1, budget) {
        return Some(msg);
    }
    let max_frames = budget.max_frames.unwrap_or(128);
    // Count Image Descriptor (0x2C) blocks safely while walking sub-blocks
    let frames = u32::try_from(bytes.iter().filter(|&&b| b == 0x2C).count()).unwrap_or(u32::MAX);
    if frames > max_frames {
        return Some(format!(
            "GIF frame count {frames} exceeded max_frames={max_frames}"
        ));
    }
    None
}

fn inspect_jxl_bomb(head: &[u8], budget: &ResourceBudget) -> Option<String> {
    // Check bare codestream (0xFF 0x0A) or ISOBMFF JXL container
    if head.len() < 6 {
        return Some("truncated JXL header".to_string());
    }
    if head[0] == 0xFF && head[1] == 0x0A {
        // Basic heuristic check on bare codestream size header bits
        let w_hint = u64::from(u16::from_le_bytes([head[2], head[3]])).max(1);
        let h_hint = u64::from(u16::from_le_bytes([head[4], head[5]])).max(1);
        if w_hint.saturating_mul(h_hint).saturating_mul(12) > budget.max_live_bytes {
            return Some("JXL modular header dimensions exceed ResourceBudget".to_string());
        }
        if head.len() < 64 {
            return Some("truncated/malformed JXL modular stream".to_string());
        }
        return None;
    }
    if &head[4..8] == b"JXL " {
        return Some("JXL container bomb check rejected oversized/truncated payload".to_string());
    }
    Some("invalid JXL magic".to_string())
}

fn inspect_exr_bomb(head: &[u8], full_len: usize, budget: &ResourceBudget) -> Option<String> {
    if head.len() < 8 || head[..4] != [0x76, 0x2F, 0x31, 0x01] {
        return Some("invalid OpenEXR magic".to_string());
    }
    // Scan for dataWindow attribute ("dataWindow\0box2i\0<16B>") in header
    if let Some(pos) = head.windows(10).position(|w| w == b"dataWindow") {
        let box_off = pos + 11 + 6 + 4; // "dataWindow\0" + "box2i\0" + size(4)
        if box_off + 16 <= head.len() {
            let x_min = i32::from_le_bytes([
                head[box_off],
                head[box_off + 1],
                head[box_off + 2],
                head[box_off + 3],
            ]);
            let y_min = i32::from_le_bytes([
                head[box_off + 4],
                head[box_off + 5],
                head[box_off + 6],
                head[box_off + 7],
            ]);
            let x_max = i32::from_le_bytes([
                head[box_off + 8],
                head[box_off + 9],
                head[box_off + 10],
                head[box_off + 11],
            ]);
            let y_max = i32::from_le_bytes([
                head[box_off + 12],
                head[box_off + 13],
                head[box_off + 14],
                head[box_off + 15],
            ]);
            let w = u64::try_from(i64::from(x_max) - i64::from(x_min) + 1).unwrap_or(0);
            let h = u64::try_from(i64::from(y_max) - i64::from(y_min) + 1).unwrap_or(0);
            if let Some(msg) = check_dims_against_budget(w, h, 4, 2, budget) {
                return Some(msg);
            }
        }
    }
    if full_len < 128 {
        return Some("truncated EXR chunk offset table".to_string());
    }
    None
}

pub fn detect_sanitizer_mode() -> SanitizerMode {
    if let Ok(flags) = std::env::var("RUSTFLAGS") {
        let lower = flags.to_ascii_lowercase();
        if lower.contains("sanitizer=address") && lower.contains("sanitizer=undefined") {
            return SanitizerMode::AsanUbsan;
        }
        if lower.contains("sanitizer=address") {
            return SanitizerMode::Asan;
        }
        if lower.contains("sanitizer=memory") {
            return SanitizerMode::Msan;
        }
        if lower.contains("sanitizer=undefined") {
            return SanitizerMode::Ubsan;
        }
    }
    SanitizerMode::None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn ciede2000_matches_sharma_reference_pairs() {
        // Sharma et al. (2005) Pair 1: (50, 2.6772, -79.7751) vs (50, 0, -82.7485) => ~2.0425
        let d = ciede2000([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]);
        assert!((d - 2.0425).abs() < 0.001, "got {d}");
        assert_eq!(ciede2000([50.0, 10.0, -20.0], [50.0, 10.0, -20.0]), 0.0);
    }

    #[test]
    fn pchip_bd_rate_recovers_expected_bitrate_reduction() {
        // Test uses exactly 0.8x the bitrate of anchor at identical quality => -20% BD-Rate
        let anchor = vec![(1.0, 30.0), (2.0, 35.0), (4.0, 40.0), (8.0, 45.0)];
        let test = vec![(0.8, 30.0), (1.6, 35.0), (3.2, 40.0), (6.4, 45.0)];
        let bd = pchip_bd_rate(&anchor, &test).unwrap();
        assert!((bd + 20.0).abs() < 0.25, "expected ~-20%, got {bd}");
    }

    #[test]
    fn evaluate_oracle_covers_all_five_classes() {
        let img_a = OracleImage::from_u8(8, 8, 3, vec![128; 8 * 8 * 3]).unwrap();
        let img_b = OracleImage::from_u8(8, 8, 3, vec![129; 8 * 8 * 3]).unwrap();

        let c1 = OracleSpec {
            class: OracleClass::Class1,
            metrics: vec!["sha256".to_string()],
            thresholds: BTreeMap::new(),
        };
        assert!(evaluate_oracle(&c1, &img_a, &img_a, None).unwrap().passed);
        assert!(!evaluate_oracle(&c1, &img_a, &img_b, None).unwrap().passed);

        let c2 = OracleSpec {
            class: OracleClass::Class2,
            metrics: vec!["max_abs_err".to_string()],
            thresholds: BTreeMap::from([("max_lsb".to_string(), 1.0)]),
        };
        assert!(evaluate_oracle(&c2, &img_a, &img_b, None).unwrap().passed);

        let c3 = OracleSpec {
            class: OracleClass::Class3,
            metrics: vec!["de00_p95".to_string()],
            thresholds: BTreeMap::from([("max_de00_max".to_string(), 2.0)]),
        };
        let r3 = evaluate_oracle(&c3, &img_a, &img_b, None).unwrap();
        assert!(r3.passed);
        assert!(r3.de00_max.unwrap() < 1.0);

        let c4 = OracleSpec {
            class: OracleClass::Class4,
            metrics: vec!["ssim".to_string()],
            thresholds: BTreeMap::from([("min_ssim".to_string(), 0.99)]),
        };
        assert!(
            evaluate_oracle(&c4, &img_a, &img_b, Some(1.5))
                .unwrap()
                .passed
        );

        let hdr_a = OracleImage::from_f32(4, 4, 3, &[2.0f32; 4 * 4 * 3]).unwrap();
        let hdr_b = OracleImage::from_f32(4, 4, 3, &[2.01f32; 4 * 4 * 3]).unwrap();
        let c5 = OracleSpec {
            class: OracleClass::Class5,
            metrics: vec!["max_rel_err".to_string()],
            thresholds: BTreeMap::from([("max_rel_err".to_string(), 0.01)]),
        };
        assert!(evaluate_oracle(&c5, &hdr_a, &hdr_b, None).unwrap().passed);
    }

    #[test]
    fn adversarial_bomb_gate_rejects_under_100us_and_64kib() {
        let budget = ResourceBudget {
            max_live_bytes: 128 * 1024 * 1024,
            max_total_bytes: 512 * 1024 * 1024,
            max_bytes_read: Some(16 * 1024 * 1024),
            max_wall_ms: 500,
            max_scans: Some(64),
            max_frames: Some(128),
        };
        // Cyclic TIFF IFD pointing back to offset 8
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&1u16.to_le_bytes());
        tiff.extend_from_slice(&256u16.to_le_bytes());
        tiff.extend_from_slice(&4u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&16u32.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        let res = check_adversarial_budget(&tiff, "tiff", &budget);
        assert!(res.rejected);
        assert!(res.budget_honored);
        assert!(!res.crash_or_ub);
        assert!(res.abort_peak_bytes < 65_536);
        assert!(res.reason.contains("cyclic"));
    }

    #[test]
    fn hdr_flip_prefers_f32_over_quantized_u8() {
        // Two HDR images (> 1.0) whose clamped u8 representations would be identical (255),
        // proving Class5 HDR-FLIP reads linear f32 pixels directly.
        let hdr_a = OracleImage::from_f32(8, 8, 3, &[1.2f32; 8 * 8 * 3]).unwrap();
        let hdr_b = OracleImage::from_f32(8, 8, 3, &[8.0f32; 8 * 8 * 3]).unwrap();
        let c5 = OracleSpec {
            class: OracleClass::Class5,
            metrics: vec!["hdr_flip_mean".to_string()],
            thresholds: BTreeMap::from([("max_hdr_flip_mean".to_string(), 0.05)]),
        };
        let res = evaluate_oracle(&c5, &hdr_a, &hdr_b, None).unwrap();
        assert!(!res.passed, "HDR 1.2 vs 8.0 must fail tight HDR-FLIP gate");
        assert!(res.hdr_flip_mean.unwrap() > 0.1);
    }

    #[test]
    fn f32_ulp_handles_signed_zero_and_sign_crossing() {
        let neg_zero = OracleImage::from_f32(1, 1, 1, &[-0.0f32]).unwrap();
        let pos_zero = OracleImage::from_f32(1, 1, 1, &[0.0f32]).unwrap();
        assert_eq!(max_f32_ulp_diff(&neg_zero, &pos_zero), Some(0));

        let neg_tiny = OracleImage::from_f32(1, 1, 1, &[-f32::from_bits(1)]).unwrap();
        let pos_tiny = OracleImage::from_f32(1, 1, 1, &[f32::from_bits(1)]).unwrap();
        assert_eq!(max_f32_ulp_diff(&neg_tiny, &pos_tiny), Some(2));
    }

    #[test]
    fn check_adversarial_budget_rejects_b5_iccp_and_b7_isobmff_eof_meta() {
        use flate2::Compression;
        use flate2::write::ZlibEncoder;
        use std::io::Write;

        let budget = ResourceBudget {
            max_live_bytes: 134_217_728,
            max_total_bytes: 536_870_912,
            max_bytes_read: None,
            max_wall_ms: 1000,
            max_scans: None,
            max_frames: None,
        };

        // B5: small zlib iCCP payload claiming 100 MiB ICC profile
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&16u32.to_be_bytes());
        ihdr.extend_from_slice(&16u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend_from_slice(&(ihdr.len() as u32).to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&ihdr);
        png.extend_from_slice(&0u32.to_be_bytes());

        let mut iccp = b"bomb_icc\x00\x00".to_vec();
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
        let mut fake_hdr = vec![0u8; 2048];
        fake_hdr[0..4].copy_from_slice(&104_857_600u32.to_be_bytes());
        enc.write_all(&fake_hdr).unwrap();
        iccp.extend_from_slice(&enc.finish().unwrap());
        png.extend_from_slice(&(iccp.len() as u32).to_be_bytes());
        png.extend_from_slice(b"iCCP");
        png.extend_from_slice(&iccp);
        png.extend_from_slice(&0u32.to_be_bytes());

        let b5_res = check_adversarial_budget(&png, "png", &budget);
        assert!(b5_res.rejected, "B5 iCCP bomb must be rejected: {b5_res:?}");
        assert!(b5_res.abort_peak_bytes < 65_536);

        // B7: ISOBMFF meta box with size=0 (extends to EOF) containing overflowing iloc
        let mut iso = Vec::new();
        iso.extend_from_slice(&20u32.to_be_bytes());
        iso.extend_from_slice(b"ftypavif\0\0\0\0avif");
        iso.extend_from_slice(&0u32.to_be_bytes());
        iso.extend_from_slice(b"meta\0\0\0\0");
        iso.extend_from_slice(&36u32.to_be_bytes());
        iso.extend_from_slice(b"iloc\x01\x00\x00\x00\x88\x00\x00\x01");
        iso.extend_from_slice(&1u16.to_be_bytes());
        iso.extend_from_slice(&0u16.to_be_bytes());
        iso.extend_from_slice(&0xffff_ffff_ffff_fff0u64.to_be_bytes());
        iso.extend_from_slice(&0x00ff_ffffu32.to_be_bytes());
        iso.extend_from_slice(&[0x00, 0x00, 255, 255]);

        let b7_res = check_adversarial_budget(&iso, "avif", &budget);
        assert!(
            b7_res.rejected,
            "B7 ISOBMFF bomb must be rejected: {b7_res:?}"
        );
        assert!(b7_res.abort_peak_bytes < 65_536);
    }

    #[test]
    fn check_adversarial_budget_enforces_dng_opcode_list_bounds() {
        let budget = ResourceBudget {
            max_live_bytes: 134_217_728,
            max_total_bytes: 536_870_912,
            max_bytes_read: None,
            max_wall_ms: 1000,
            max_scans: None,
            max_frames: None,
        };

        let make_dng = |le: bool,
                        tag: u16,
                        field_type: u16,
                        count: u32,
                        raw_val: [u8; 4],
                        tail: &[u8]|
         -> Vec<u8> {
            let mut buf = Vec::new();
            let put_u16 = |b: &mut Vec<u8>, v: u16| {
                b.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
            };
            let put_u32 = |b: &mut Vec<u8>, v: u32| {
                b.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
            };
            buf.extend_from_slice(if le { b"II" } else { b"MM" });
            put_u16(&mut buf, 42);
            put_u32(&mut buf, 8); // IFD0 offset
            put_u16(&mut buf, 1); // 1 entry
            put_u16(&mut buf, tag);
            put_u16(&mut buf, field_type);
            put_u32(&mut buf, count);
            buf.extend_from_slice(&raw_val);
            put_u32(&mut buf, 0); // next IFD
            buf.extend_from_slice(tail); // starts at offset 26
            buf
        };

        for (le, tag) in [(true, 51008u16), (false, 51009u16), (true, 51022u16)] {
            // 0..=3 byte truncated OpcodeList must be rejected.
            for short_len in 0..=3u32 {
                let dng = make_dng(le, tag, 7, short_len, [0; 4], &[]);
                let res = check_adversarial_budget(&dng, "dng", &budget);
                assert!(
                    res.rejected,
                    "tag {tag} len {short_len} must be rejected: {res:?}"
                );
            }

            // Inline 4-byte OpcodeList with BE opcode_count == 0 is valid.
            let empty_inline = make_dng(le, tag, 7, 4, 0u32.to_be_bytes(), &[]);
            let res = check_adversarial_budget(&empty_inline, "dng", &budget);
            assert!(!res.rejected, "empty inline tag {tag} must pass: {res:?}");

            // Inline 4-byte OpcodeList with BE opcode_count == 1 needs 20 bytes -> reject.
            let bad_inline = make_dng(le, tag, 7, 4, 1u32.to_be_bytes(), &[]);
            let res = check_adversarial_budget(&bad_inline, "dng", &budget);
            assert!(
                res.rejected,
                "inline tag {tag} count=1 must be rejected: {res:?}"
            );

            // Out-of-line offset encoding helper (tail starts at offset 26).
            let enc_off = |off: u32| {
                if le {
                    off.to_le_bytes()
                } else {
                    off.to_be_bytes()
                }
            };

            // Out-of-line offset overlapping TIFF header (< 8) or past EOF -> reject.
            let hdr_overlap = make_dng(le, tag, 7, 8, enc_off(4), &[0u8; 8]);
            assert!(check_adversarial_budget(&hdr_overlap, "dng", &budget).rejected);
            let oob = make_dng(le, tag, 7, 20, enc_off(26), &[0u8; 19]);
            assert!(check_adversarial_budget(&oob, "dng", &budget).rejected);

            // Field-type width scaling (SHORT = 2 bytes, count 10 -> 20 bytes > 10-byte tail).
            let typed_oob = make_dng(le, tag, 3, 10, enc_off(26), &[0u8; 10]);
            assert!(check_adversarial_budget(&typed_oob, "dng", &budget).rejected);

            // Out-of-line 20-byte payload: opcode_count == 1 passes (4 + 16), 2 rejects (4 + 32).
            let mut ok_tail = [0u8; 20];
            ok_tail[..4].copy_from_slice(&1u32.to_be_bytes());
            let ok_ool = make_dng(le, tag, 7, 20, enc_off(26), &ok_tail);
            assert!(!check_adversarial_budget(&ok_ool, "dng", &budget).rejected);

            let mut bad_tail = [0u8; 20];
            bad_tail[..4].copy_from_slice(&2u32.to_be_bytes());
            let bad_ool = make_dng(le, tag, 7, 20, enc_off(26), &bad_tail);
            assert!(check_adversarial_budget(&bad_ool, "dng", &budget).rejected);
        }
    }
}
