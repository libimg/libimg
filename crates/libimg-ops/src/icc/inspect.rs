//! Bounded, zero-pixel ICC profile summary inspector (ICC.1 v2/v4).
//!
//! Gated to `not(target_arch = "wasm32")` so `minimal` and `web_default` WASM
//! bundles remain byte-identical (`+0 B`).

use libimg_core::{Cicp, ImgResult, Primaries, ResourceBudget, TransferFn};
use serde::{Deserialize, Serialize};

use super::curve::{ParametricCurve, ToneCurve};
use super::math::{
    CHROM_ADOBE_RGB, CHROM_BT2020, CHROM_DISPLAY_P3, CHROM_PRO_PHOTO_RGB, CHROM_SRGB,
    Chromaticities, adapt_rgb_to_d50, primaries_to_xyz,
};
use super::parse::ParsedProfile;
use super::{ColorProfile, ICC_HEADER_LEN, MAX_ICC_TAGS, ProfileColorSpace};

/// Maximum description length (in UTF-8 bytes) extracted from an ICC `desc` tag.
const MAX_ICC_DESC_BYTES: usize = 1_024;
/// Tolerance for matching D50-adapted `rXYZ`/`gXYZ`/`bXYZ` colorants against
/// standard RGB primaries (accounts for ICC `s15Fixed16` rounding and minor
/// Bradford/white-point rounding across v2/v4 profiles).
const COLORANT_MATCH_TOL: f64 = 0.0025;
/// Tolerance for matching sampled TRC values against canonical transfer curves.
const TRC_MATCH_TOL: f64 = 0.003;

/// Compact, structured summary of an embedded ICC profile and/or CICP descriptor.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IccSummary {
    /// Raw ICC profile byte length (`None` when only CICP signaling is present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub byte_len: Option<usize>,
    /// ICC header version formatted as `"major.minor"` (e.g. `"4.4"`, `"2.1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Profile description from the ICC `desc` tag (v2 `desc` ASCII or v4 `mluc`
    /// UTF-16BE, preferring `en`/`US`), or container profile name fallback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// ICC data color space (`"rgb"`, `"gray"`, or `"cmyk"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_space: Option<String>,
    /// Recognized color primaries (from CICP or D50-adapted matrix colorants).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primaries: Option<Primaries>,
    /// Recognized transfer function (from CICP or sampled TRC).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer: Option<TransferFn>,
    /// Effective ITU-T H.273 CICP descriptor (container CICP or ICC v4.4 `cicp` tag).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cicp: Option<Cicp>,
}

/// Inspect an ICC profile byte slice under `budget` using [`ColorProfile::from_icc`],
/// returning its version, description, data color space, inferred primaries,
/// transfer function, and embedded ICC v4.4 `cicp` tag (if present).
pub fn inspect_icc_profile(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<IccSummary> {
    let profile = ColorProfile::from_icc(bytes, budget)?;
    let inner = &profile.inner;
    let minor = bytes.get(9).map_or(0, |&b| b >> 4);
    let version = Some(format!("{}.{minor}", inner.major_version));
    let color_space = Some(
        match profile.color_space() {
            ProfileColorSpace::Rgb => "rgb",
            ProfileColorSpace::Gray => "gray",
            ProfileColorSpace::Cmyk => "cmyk",
        }
        .to_owned(),
    );
    let description = parse_icc_description(bytes, budget.max_ifd_entries);
    let cicp = inner.cicp;
    let primaries = cicp
        .map(Cicp::to_primaries)
        .filter(|p| *p != Primaries::Unspecified)
        .or_else(|| infer_primaries(inner));
    let transfer = cicp
        .map(Cicp::to_transfer_fn)
        .filter(|t| *t != TransferFn::Unspecified)
        .or_else(|| infer_transfer(inner));

    Ok(IccSummary {
        byte_len: Some(bytes.len()),
        version,
        description,
        color_space,
        primaries,
        transfer,
        cicp,
    })
}

fn infer_primaries(parsed: &ParsedProfile) -> Option<Primaries> {
    if parsed.color_space != ProfileColorSpace::Rgb {
        return None;
    }
    let (r, g, b) = (
        parsed.red_colorant?,
        parsed.green_colorant?,
        parsed.blue_colorant?,
    );
    let candidates: &[(&Chromaticities, Primaries)] = &[
        (&CHROM_SRGB, Primaries::Srgb),
        (&CHROM_DISPLAY_P3, Primaries::DisplayP3),
        (&CHROM_BT2020, Primaries::Rec2020),
        (&CHROM_ADOBE_RGB, Primaries::AdobeRgb),
        (&CHROM_PRO_PHOTO_RGB, Primaries::ProPhotoRgb),
    ];
    for &(chrom, prim) in candidates {
        let Some((native, white)) = primaries_to_xyz(chrom) else {
            continue;
        };
        let Some((m, _)) = adapt_rgb_to_d50(&native, white) else {
            continue;
        };
        let cols = [r, g, b];
        let mut max_err = 0.0f64;
        for row in 0..3 {
            for (col, v) in cols.iter().enumerate() {
                max_err = max_err.max((m[row][col] - v[row]).abs());
            }
        }
        if max_err <= COLORANT_MATCH_TOL {
            return Some(prim);
        }
    }
    None
}

fn infer_transfer(parsed: &ParsedProfile) -> Option<TransferFn> {
    let curves: Vec<&ToneCurve> = match parsed.color_space {
        ProfileColorSpace::Rgb => vec![
            parsed.red_trc.as_deref()?,
            parsed.green_trc.as_deref()?,
            parsed.blue_trc.as_deref()?,
        ],
        ProfileColorSpace::Gray => vec![parsed.gray_trc.as_deref()?],
        ProfileColorSpace::Cmyk => return None,
    };
    const SAMPLES: [f64; 7] = [0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9];
    let matches_fn = |f: fn(f64) -> f64| -> bool {
        curves.iter().all(|c| {
            SAMPLES
                .iter()
                .all(|&x| (c.eval(x) - f(x)).abs() <= TRC_MATCH_TOL)
        })
    };
    fn linear(x: f64) -> f64 {
        x
    }
    fn srgb(x: f64) -> f64 {
        ParametricCurve::SRGB.eval(x)
    }
    fn gamma22(x: f64) -> f64 {
        x.powf(2.2)
    }
    fn gamma24(x: f64) -> f64 {
        x.powf(2.4)
    }
    if matches_fn(linear) {
        Some(TransferFn::Linear)
    } else if matches_fn(srgb) {
        Some(TransferFn::Srgb)
    } else if matches_fn(gamma22) {
        Some(TransferFn::Gamma22)
    } else if matches_fn(gamma24) {
        Some(TransferFn::Gamma24)
    } else {
        None
    }
}

fn parse_icc_description(bytes: &[u8], max_ifd_entries: u32) -> Option<String> {
    if bytes.len() < ICC_HEADER_LEN + 4 {
        return None;
    }
    let tag_count = u32::from_be_bytes([bytes[128], bytes[129], bytes[130], bytes[131]]);
    let cap = MAX_ICC_TAGS.min(max_ifd_entries);
    if tag_count > cap {
        return None;
    }
    let table_end = (ICC_HEADER_LEN + 4).checked_add((tag_count as usize).checked_mul(12)?)?;
    if table_end > bytes.len() {
        return None;
    }
    for i in 0..tag_count as usize {
        let base = ICC_HEADER_LEN + 4 + i * 12;
        if &bytes[base..base + 4] != b"desc" {
            continue;
        }
        let off = u32::from_be_bytes([
            bytes[base + 4],
            bytes[base + 5],
            bytes[base + 6],
            bytes[base + 7],
        ]) as usize;
        let size = u32::from_be_bytes([
            bytes[base + 8],
            bytes[base + 9],
            bytes[base + 10],
            bytes[base + 11],
        ]) as usize;
        let end = off.checked_add(size)?;
        let tag = bytes.get(off..end)?;
        return decode_desc_tag(tag);
    }
    None
}

fn decode_desc_tag(tag: &[u8]) -> Option<String> {
    if tag.len() < 12 {
        return None;
    }
    match &tag[0..4] {
        // ICC v2 `textDescriptionType` (ICC.1:2001 §6.5.17).
        b"desc" => {
            let count = u32::from_be_bytes([tag[8], tag[9], tag[10], tag[11]]) as usize;
            let avail = tag.len() - 12;
            let take = count.min(avail).min(MAX_ICC_DESC_BYTES);
            let raw = &tag[12..12 + take];
            let trimmed = match raw.iter().position(|&b| b == 0) {
                Some(nul) => &raw[..nul],
                None => raw,
            };
            sanitize_desc(&String::from_utf8_lossy(trimmed))
        }
        // ICC v4 `multiLocalizedUnicodeType` (ICC.1:2022 §10.15).
        b"mluc" => {
            if tag.len() < 16 {
                return None;
            }
            let rec_count = u32::from_be_bytes([tag[8], tag[9], tag[10], tag[11]]) as usize;
            let rec_size = u32::from_be_bytes([tag[12], tag[13], tag[14], tag[15]]) as usize;
            if rec_count == 0 || rec_size < 12 {
                return None;
            }
            let max_recs = rec_count.min(256);
            let mut best: Option<(u8, usize, usize)> = None;
            for i in 0..max_recs {
                let rbase = 16usize.checked_add(i.checked_mul(rec_size)?)?;
                let rec = tag.get(rbase..rbase.checked_add(12)?)?;
                let lang = &rec[0..2];
                let country = &rec[2..4];
                let slen = u32::from_be_bytes([rec[4], rec[5], rec[6], rec[7]]) as usize;
                let soff = u32::from_be_bytes([rec[8], rec[9], rec[10], rec[11]]) as usize;
                let rank = if lang == b"en" && country == b"US" {
                    3
                } else if lang == b"en" {
                    2
                } else {
                    1
                };
                if best.is_none_or(|(br, _, _)| rank > br) {
                    best = Some((rank, soff, slen));
                    if rank == 3 {
                        break;
                    }
                }
            }
            let (_, soff, slen) = best?;
            let send = soff.checked_add(slen)?;
            let raw = tag.get(soff..send)?;
            let take = raw.len().min(MAX_ICC_DESC_BYTES * 2) & !1;
            let units: Vec<u16> = raw[..take]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .take_while(|&u| u != 0)
                .collect();
            sanitize_desc(&String::from_utf16_lossy(&units))
        }
        // Fallback `textType` (rare legacy profiles).
        b"text" => {
            let take = (tag.len() - 8).min(MAX_ICC_DESC_BYTES);
            let raw = &tag[8..8 + take];
            let trimmed = match raw.iter().position(|&b| b == 0) {
                Some(nul) => &raw[..nul],
                None => raw,
            };
            sanitize_desc(&String::from_utf8_lossy(trimmed))
        }
        _ => None,
    }
}

fn sanitize_desc(s: &str) -> Option<String> {
    let mut out = String::new();
    for ch in s.trim().chars() {
        if ch.is_control() {
            continue;
        }
        if out.len() + ch.len_utf8() > MAX_ICC_DESC_BYTES {
            break;
        }
        out.push(ch);
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        None
    } else if trimmed.len() == out.len() {
        Some(out)
    } else {
        Some(trimmed.to_owned())
    }
}
