//! OpenEXR `DWAA` (32-line) and `DWAB` (256-line) lossy DCT block decoder
//! (format versions 0, 1, and 2).
//!
//! Supports:
//! - Legacy channel classification rules (v0/v1) and inline per-chunk rules (v2).
//! - `LOSSY_DCT` channels (both 3-channel BT.709 Y'CbCr CSC groups and standalone
//!   channels, `HALF` and `FLOAT`), with `STATIC_HUFFMAN` or `DEFLATE` AC streams
//!   (RLE `0xff00` EOB / `0xffNN` zero-run), zlib + predictor/reorder DC streams,
//!   DC-only fast path, row-pruned 8x8 inverse DCT, and `toLinear` transfer curve.
//! - `RLE` channels (zlib + raw OpenEXR RLE + byte-plane interleaving).
//! - `UNKNOWN` channels (zlib-compressed channel-planar raw bytes).

use libimg_core::{ImgError, ImgResult};

use super::compress::{decompress_zlib_exact, rle_decompress_raw, unpredict_and_reorder};
use super::huf::{HufDecodeScratch, huf_decompress};
use super::{
    BlockClip, ExrChannel, ExrChannelMode, ExrSampleType, LiveBudget, ONE_F32_NE, f16_to_f32,
    f16_to_f32_bits, f32_to_f16_bits, pack_rgba,
};

const DWA_HEADER_FIELDS: usize = 11;
const DWA_HEADER_BYTES: usize = DWA_HEADER_FIELDS * 8;
const DWA_MAX_VERSION: u64 = 2;
const DWA_MAX_SUFFIX_LEN: usize = 128;
const DWA_LUT_LEN: usize = 65_536;
const DWA_LUT_PIXEL_THRESHOLD: usize = 4_096;

const AC_STATIC_HUFFMAN: u64 = 0;
const AC_DEFLATE: u64 = 1;

/// OpenEXR DWA 8x8 IDCT cosine constants (`0.5 * cos(k * 3.14159 / 16)` in `f32`,
/// matching ASWF OpenEXR's `dctInverse8x8` and `dctInverse8x8DcOnly`).
const IDCT_A: f32 = f32::from_bits(0x3eb5_04fb);
const IDCT_B: f32 = f32::from_bits(0x3efb_14bf);
const IDCT_C: f32 = f32::from_bits(0x3eec_8361);
const IDCT_D: f32 = f32::from_bits(0x3ed4_db36);
const IDCT_E: f32 = f32::from_bits(0x3e8e_39e5);
const IDCT_F: f32 = f32::from_bits(0x3e43_ef34);
const IDCT_G: f32 = f32::from_bits(0x3dc7_c60e);
const IDCT_DC_SCALE: f32 = 3.535_536e-01 * 3.535_536e-01;

/// `pow(2.7182818, 2.2)` as `f32` (OpenEXR DWA `toLinear` base above `1.0`).
const DWA_EXP_2_2: f32 = 9.025_013;

/// Mapping from zigzag index `0..64` to row-major 8x8 position `row * 8 + col`.
const ZIGZAG_TO_RASTER: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Transposed (`col * 8 + row`) zigzag map for 4-row-wide scalar Pass-1 IDCT.
#[cfg(not(target_arch = "wasm32"))]
const ZIGZAG_TO_RASTER_T: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let z = ZIGZAG_TO_RASTER[i];
        t[i] = ((z & 7) << 3) | (z >> 3);
        i += 1;
    }
    t
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scheme {
    Unknown,
    LossyDct,
    Rle,
}

#[derive(Clone, Copy)]
struct Rule<'a> {
    suffix: &'a [u8],
    scheme: Scheme,
    sample_type: ExrSampleType,
    csc_idx: i8, // -1 (none), 0 (R), 1 (G), 2 (B)
    case_insensitive: bool,
}

impl Rule<'_> {
    #[inline]
    fn matches(self, suffix: &[u8], sample_type: ExrSampleType) -> bool {
        if self.sample_type != sample_type {
            return false;
        }
        if self.case_insensitive {
            self.suffix.eq_ignore_ascii_case(suffix)
        } else {
            self.suffix == suffix
        }
    }
}

const fn legacy_rule(
    suffix: &'static [u8],
    scheme: Scheme,
    sample_type: ExrSampleType,
    csc_idx: i8,
) -> Rule<'static> {
    Rule {
        suffix,
        scheme,
        sample_type,
        csc_idx,
        case_insensitive: true,
    }
}

const LEGACY_RULES: [Rule<'static>; 25] = [
    legacy_rule(b"r", Scheme::LossyDct, ExrSampleType::Half, 0),
    legacy_rule(b"r", Scheme::LossyDct, ExrSampleType::Float, 0),
    legacy_rule(b"red", Scheme::LossyDct, ExrSampleType::Half, 0),
    legacy_rule(b"red", Scheme::LossyDct, ExrSampleType::Float, 0),
    legacy_rule(b"g", Scheme::LossyDct, ExrSampleType::Half, 1),
    legacy_rule(b"g", Scheme::LossyDct, ExrSampleType::Float, 1),
    legacy_rule(b"grn", Scheme::LossyDct, ExrSampleType::Half, 1),
    legacy_rule(b"grn", Scheme::LossyDct, ExrSampleType::Float, 1),
    legacy_rule(b"green", Scheme::LossyDct, ExrSampleType::Half, 1),
    legacy_rule(b"green", Scheme::LossyDct, ExrSampleType::Float, 1),
    legacy_rule(b"b", Scheme::LossyDct, ExrSampleType::Half, 2),
    legacy_rule(b"b", Scheme::LossyDct, ExrSampleType::Float, 2),
    legacy_rule(b"blu", Scheme::LossyDct, ExrSampleType::Half, 2),
    legacy_rule(b"blu", Scheme::LossyDct, ExrSampleType::Float, 2),
    legacy_rule(b"blue", Scheme::LossyDct, ExrSampleType::Half, 2),
    legacy_rule(b"blue", Scheme::LossyDct, ExrSampleType::Float, 2),
    legacy_rule(b"y", Scheme::LossyDct, ExrSampleType::Half, -1),
    legacy_rule(b"y", Scheme::LossyDct, ExrSampleType::Float, -1),
    legacy_rule(b"by", Scheme::LossyDct, ExrSampleType::Half, -1),
    legacy_rule(b"by", Scheme::LossyDct, ExrSampleType::Float, -1),
    legacy_rule(b"ry", Scheme::LossyDct, ExrSampleType::Half, -1),
    legacy_rule(b"ry", Scheme::LossyDct, ExrSampleType::Float, -1),
    legacy_rule(b"a", Scheme::Rle, ExrSampleType::Uint, -1),
    legacy_rule(b"a", Scheme::Rle, ExrSampleType::Half, -1),
    legacy_rule(b"a", Scheme::Rle, ExrSampleType::Float, -1),
];

/// Reusable, [`LiveBudget`]-accounted scratch buffers for `DWAA`/`DWAB` decoding.
#[derive(Default)]
pub(super) struct DwaScratch {
    ac: Vec<u16>,
    dc: Vec<u8>,
    tmp: Vec<u8>,
    rle_raw: Vec<u8>,
    unknown: Vec<u8>,
    to_linear: Vec<u16>,
    to_linear_f32: Vec<u32>,
    huf: HufDecodeScratch,
    schemes: Vec<Scheme>,
    processed: Vec<bool>,
    csc_sets: Vec<[usize; 3]>,
}

#[derive(Clone, Copy)]
struct PrefixEntry<'a> {
    prefix: &'a [u8],
    idx: [Option<usize>; 3],
}

#[inline]
fn dwa_to_linear_half(x: u16) -> u16 {
    if x == 0 || x == 0x8000 || (x & 0x7c00) == 0x7c00 {
        return 0;
    }
    let sign = x & 0x8000;
    let abs_h = x & 0x7fff;
    // Below 2^-12 (0x0c00), f^2.2 < 2^-26.4 < 2^-25, which rounds to ±0 in f16.
    if abs_h < 0x0c00 {
        return sign;
    }
    // At or above 6.5 (0x4680), e^(2.2 * 5.5) > 65520, which overflows to ±Inf in f16.
    if abs_h >= 0x4680 {
        return sign | 0x7c00;
    }
    let f = f16_to_f32(abs_h);
    let lin = if f <= 1.0 {
        f.powf(2.2)
    } else {
        DWA_EXP_2_2.powf(f - 1.0)
    };
    sign | f32_to_f16_bits(lin)
}

fn fill_to_linear_lut(lut: &mut [u16]) {
    debug_assert_eq!(lut.len(), DWA_LUT_LEN);
    lut[0] = 0;
    lut[0x8000] = 0;
    for i in 1..0x0c00usize {
        lut[i] = 0;
        lut[0x8000 | i] = 0x8000;
    }
    for i in 0x0c00..0x4680usize {
        let v = dwa_to_linear_half(i as u16);
        lut[i] = v;
        lut[0x8000 | i] = 0x8000 | v;
    }
    for i in 0x4680..0x7c00usize {
        lut[i] = 0x7c00;
        lut[0x8000 | i] = 0xfc00;
    }
    for i in 0x7c00..0x8000usize {
        lut[i] = 0;
        lut[0x8000 | i] = 0;
    }
}

#[inline]
fn apply_to_linear(h: u16, lut: Option<&[u16]>, enabled: bool) -> u16 {
    if !enabled {
        return h;
    }
    match lut {
        Some(t) => t[h as usize],
        None => dwa_to_linear_half(h),
    }
}

fn parse_one_rule<'a>(buf: &'a [u8], pos: &mut usize) -> ImgResult<Rule<'a>> {
    let rem = &buf[*pos..];
    if rem.len() <= 3 {
        return Err(ImgError::malformed(
            "truncated OpenEXR DWA channel classifier rule",
            None,
        ));
    }
    let search_end = (rem.len() - 2).min(DWA_MAX_SUFFIX_LEN + 1);
    let Some(nul) = rem[..search_end].iter().position(|&b| b == 0) else {
        return Err(ImgError::malformed(
            "unterminated or overlong OpenEXR DWA classifier suffix",
            None,
        ));
    };
    let suffix = &rem[..nul];
    let value = rem[nul + 1];
    let ty = rem[nul + 2];
    *pos += nul + 3;

    let csc_idx = i8::try_from(value >> 4).unwrap_or(15) - 1;
    if !(-1..3).contains(&csc_idx) {
        return Err(ImgError::malformed(
            "invalid OpenEXR DWA classifier CSC index",
            None,
        ));
    }
    let scheme = match (value >> 2) & 3 {
        0 => Scheme::Unknown,
        1 => Scheme::LossyDct,
        2 => Scheme::Rle,
        _ => {
            return Err(ImgError::malformed(
                "invalid OpenEXR DWA classifier scheme",
                None,
            ));
        }
    };
    let sample_type = match ty {
        0 => ExrSampleType::Uint,
        1 => ExrSampleType::Half,
        2 => ExrSampleType::Float,
        _ => {
            return Err(ImgError::malformed(
                "invalid OpenEXR DWA classifier pixel type",
                None,
            ));
        }
    };
    Ok(Rule {
        suffix,
        scheme,
        sample_type,
        csc_idx,
        case_insensitive: (value & 1) != 0,
    })
}

fn read_v2_rules<'a>(
    data: &'a [u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<(Vec<Rule<'a>>, usize)> {
    if data.len() <= 2 {
        return Err(ImgError::malformed(
            "truncated OpenEXR DWA v2 channel rules header",
            None,
        ));
    }
    let rule_size = usize::from(u16::from_le_bytes([data[0], data[1]]));
    if rule_size < 2 || rule_size > data.len() {
        return Err(ImgError::malformed(
            "invalid OpenEXR DWA v2 channel rules size",
            None,
        ));
    }
    let body = &data[2..rule_size];
    // Each rule is at least 3 bytes (empty suffix NUL + value + type).
    let max_rules = body.len() / 3;
    let mut rules = live.alloc_cap::<Rule<'a>>(max_rules)?;
    let mut pos = 0usize;
    while pos < body.len() {
        rules.push(parse_one_rule(body, &mut pos)?);
    }
    Ok((rules, rule_size))
}

#[inline]
fn split_channel_prefix(name: &[u8]) -> (&[u8], &[u8]) {
    match name.iter().rposition(|&b| b == b'.') {
        Some(dot) => (&name[..=dot], &name[dot + 1..]),
        None => (&[], name),
    }
}

fn classify_channels(
    channels: &[ExrChannel<'_>],
    rules: &[Rule<'_>],
    schemes: &mut [Scheme],
    csc_sets: &mut Vec<[usize; 3]>,
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    schemes.fill(Scheme::Unknown);
    csc_sets.clear();

    let mark = live.mark();
    let mut prefixes = live.alloc_cap::<PrefixEntry<'_>>(channels.len())?;

    for (c, ch) in channels.iter().enumerate() {
        let (prefix, suffix) = split_channel_prefix(ch.name);
        let p_idx = match prefixes.iter().position(|p| p.prefix == prefix) {
            Some(i) => i,
            None => {
                let i = prefixes.len();
                prefixes.push(PrefixEntry {
                    prefix,
                    idx: [None; 3],
                });
                i
            }
        };
        for &rule in rules {
            if rule.matches(suffix, ch.sample_type) {
                schemes[c] = rule.scheme;
                if rule.csc_idx >= 0 {
                    prefixes[p_idx].idx[rule.csc_idx as usize] = Some(c);
                }
            }
        }
    }

    for entry in &prefixes {
        if let [Some(r), Some(g), Some(b)] = entry.idx {
            if r == g || r == b || g == b {
                live.restore(mark);
                return Err(ImgError::malformed(
                    "duplicate channel in OpenEXR DWA CSC triplet",
                    None,
                ));
            }
            if schemes[r] != Scheme::LossyDct
                || schemes[g] != Scheme::LossyDct
                || schemes[b] != Scheme::LossyDct
            {
                live.restore(mark);
                return Err(ImgError::malformed(
                    "non-DCT channel in OpenEXR DWA CSC triplet",
                    None,
                ));
            }
            csc_sets.push([r, g, b]);
        }
    }

    drop(prefixes);
    live.restore(mark);
    Ok(())
}

/// Out-of-line fast path for [`un_rle_ac_into_raw`] when at least 63 AC words
/// remain, keeping all pointers and indices in GPRs instead of spilling inside
/// `decode_csc_rgb_into_rgba`. Returns `(words_consumed, last_nz)`.
#[inline(never)]
fn un_rle_ac_fast_map(win: &[u16; 63], raw: &mut [u16; 64], map: &[u8; 64]) -> (usize, usize) {
    use core::hint::select_unpredictable;
    let mut zi = 1usize;
    let mut k = 0usize;
    let mut last_nz = 0usize;
    // Pure-branchless 2-word loop: avoids unpredictable literal-vs-run branch
    // mispredicts and keeps every live value in GPRs without spilling.
    while zi <= 61 && k + 2 <= 63 {
        let v0 = win[k];
        let v1 = win[k + 1];
        let l0 = v0 < 0xff00;
        let l1 = v1 < 0xff00;
        let s0 = select_unpredictable(l0, 1, 1 + ((v0.wrapping_sub(1) & 0xff) as usize));
        let s1 = select_unpredictable(l1, 1, 1 + ((v1.wrapping_sub(1) & 0xff) as usize));
        let zi1 = zi + s0;
        let zi2 = zi1 + s1;
        if zi2 >= 64 {
            break;
        }
        raw[(map[zi] & 63) as usize] = select_unpredictable(l0, v0, 0);
        raw[(map[zi1 & 63] & 63) as usize] = select_unpredictable(l1, v1, 0);
        last_nz = select_unpredictable(l0, zi, last_nz);
        last_nz = select_unpredictable(l1, zi1, last_nz);
        zi = zi2;
        k += 2;
    }
    for &val in &win[k..] {
        k += 1;
        let is_lit = val < 0xff00;
        let zz = (map[zi & 63] & 63) as usize;
        raw[zz] = select_unpredictable(is_lit, val, 0);
        last_nz = select_unpredictable(is_lit, zi, last_nz);
        zi += select_unpredictable(is_lit, 1, 1 + ((val.wrapping_sub(1) & 0xff) as usize));
        if zi >= 64 {
            break;
        }
    }
    (k, last_nz)
}

#[inline(always)]
fn un_rle_ac_fast(win: &[u16; 63], raw: &mut [u16; 64]) -> (usize, usize) {
    un_rle_ac_fast_map(win, raw, &ZIGZAG_TO_RASTER)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn un_rle_ac_into_raw_t(ac: &[u16], ac_pos: &mut usize, raw: &mut [u16; 64]) -> ImgResult<usize> {
    let pos = *ac_pos;
    if let Some(win) = ac.get(pos..).and_then(|s| s.first_chunk::<63>()) {
        let (k, lnz) = un_rle_ac_fast_map(win, raw, &ZIGZAG_TO_RASTER_T);
        *ac_pos = pos + k;
        return Ok(lnz);
    }
    let mut tmp = [0u16; 64];
    let lnz = un_rle_ac_into_raw(ac, ac_pos, &mut tmp)?;
    for r in 0..8 {
        for c in 0..8 {
            raw[c * 8 + r] = tmp[r * 8 + c];
        }
    }
    Ok(lnz)
}

/// Un-RLE one 8x8 block's AC coefficients as raw binary16 words straight into
/// row-major `raw` (already zeroed), returning the last non-zero zigzag index
/// (`0` = DC-only).
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn un_rle_ac_into_raw(ac: &[u16], ac_pos: &mut usize, raw: &mut [u16; 64]) -> ImgResult<usize> {
    let mut zi = 1usize;
    let mut pos = *ac_pos;
    let mut last_nz = 0usize;
    let ac_len = ac.len();

    // Every iteration advances `zi` by at least 1 (or by 256 on `0xff00` EOB), so
    // at most 63 words can be consumed from `ac`. Pure bitwise masking avoids
    // unpredictable literal-vs-run branches: `raw` is pre-zeroed, so writing
    // `val & lit_mask` (`0` for run/EOB) at `ZIGZAG_TO_RASTER[zi]` is exact.
    if let Some(win) = ac.get(pos..).and_then(|s| s.first_chunk::<63>()) {
        let (k, lnz) = un_rle_ac_fast(win, raw);
        *ac_pos = pos + k;
        return Ok(lnz);
    }

    while zi < 64 {
        if pos >= ac_len {
            return Err(ImgError::malformed(
                "truncated OpenEXR DWA AC coefficient stream",
                None,
            ));
        }
        let val = ac[pos];
        pos += 1;
        if val >= 0xff00 {
            let run = (val & 0xff) as usize;
            if run == 0 {
                break;
            }
            zi += run;
        } else {
            last_nz = zi;
            raw[(ZIGZAG_TO_RASTER[zi] & 63) as usize] = val;
            zi += 1;
        }
    }

    *ac_pos = pos;
    Ok(last_nz)
}

#[inline]
fn idct_8x8(data: &mut [f32; 64], active_rows: usize) {
    // Pass 1: inverse 1D DCT on each non-zero row.
    for row in 0..active_rows {
        let r = &mut data[row * 8..row * 8 + 8];
        let (y0, y1, y2, y3, y4, y5, y6, y7) = (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);

        let t0 = IDCT_A * (y0 + y4);
        let t3 = IDCT_A * (y0 - y4);
        let t1 = IDCT_C * y2 + IDCT_F * y6;
        let t2 = IDCT_F * y2 - IDCT_C * y6;

        let g0 = t0 + t1;
        let g1 = t3 + t2;
        let g2 = t3 - t2;
        let g3 = t0 - t1;

        let b0 = IDCT_B * y1 + IDCT_D * y3 + IDCT_E * y5 + IDCT_G * y7;
        let b1 = IDCT_D * y1 - IDCT_G * y3 - IDCT_B * y5 - IDCT_E * y7;
        let b2 = IDCT_E * y1 - IDCT_B * y3 + IDCT_G * y5 + IDCT_D * y7;
        let b3 = IDCT_G * y1 - IDCT_E * y3 + IDCT_D * y5 - IDCT_B * y7;

        r[0] = g0 + b0;
        r[1] = g1 + b1;
        r[2] = g2 + b2;
        r[3] = g3 + b3;
        r[4] = g3 - b3;
        r[5] = g2 - b2;
        r[6] = g1 - b1;
        r[7] = g0 - b0;
    }

    // Pass 2: inverse 1D DCT across all 8 columns (structured for auto-vectorization).
    let mut r0 = [0.0f32; 8];
    let mut r1 = [0.0f32; 8];
    let mut r2 = [0.0f32; 8];
    let mut r3 = [0.0f32; 8];
    let mut r4 = [0.0f32; 8];
    let mut r5 = [0.0f32; 8];
    let mut r6 = [0.0f32; 8];
    let mut r7 = [0.0f32; 8];
    r0.copy_from_slice(&data[0..8]);
    r1.copy_from_slice(&data[8..16]);
    r2.copy_from_slice(&data[16..24]);
    r3.copy_from_slice(&data[24..32]);
    r4.copy_from_slice(&data[32..40]);
    r5.copy_from_slice(&data[40..48]);
    r6.copy_from_slice(&data[48..56]);
    r7.copy_from_slice(&data[56..64]);

    for col in 0..8 {
        let y0 = r0[col];
        let y1 = r1[col];
        let y2 = r2[col];
        let y3 = r3[col];
        let y4 = r4[col];
        let y5 = r5[col];
        let y6 = r6[col];
        let y7 = r7[col];

        let t0 = IDCT_A * (y0 + y4);
        let t3 = IDCT_A * (y0 - y4);
        let t1 = IDCT_C * y2 + IDCT_F * y6;
        let t2 = IDCT_F * y2 - IDCT_C * y6;

        let g0 = t0 + t1;
        let g1 = t3 + t2;
        let g2 = t3 - t2;
        let g3 = t0 - t1;

        let b0 = IDCT_B * y1 + IDCT_D * y3 + IDCT_E * y5 + IDCT_G * y7;
        let b1 = IDCT_D * y1 - IDCT_G * y3 - IDCT_B * y5 - IDCT_E * y7;
        let b2 = IDCT_E * y1 - IDCT_B * y3 + IDCT_G * y5 + IDCT_D * y7;
        let b3 = IDCT_G * y1 - IDCT_E * y3 + IDCT_D * y5 - IDCT_B * y7;

        r0[col] = g0 + b0;
        r1[col] = g1 + b1;
        r2[col] = g2 + b2;
        r3[col] = g3 + b3;
        r4[col] = g3 - b3;
        r5[col] = g2 - b2;
        r6[col] = g1 - b1;
        r7[col] = g0 - b0;
    }

    data[0..8].copy_from_slice(&r0);
    data[8..16].copy_from_slice(&r1);
    data[16..24].copy_from_slice(&r2);
    data[24..32].copy_from_slice(&r3);
    data[32..40].copy_from_slice(&r4);
    data[40..48].copy_from_slice(&r5);
    data[48..56].copy_from_slice(&r6);
    data[56..64].copy_from_slice(&r7);
}

/// Convert `raw_t[0..N]` binary16 words to `f32` with a single block-wide
/// subnormal/Inf/NaN check and per-lane fallback.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn f16_to_f32_cols<const N: usize>(src: &[u16; N], dst: &mut [f32; N]) {
    // Multiplying `f32::from_bits(sign | (abs << 13))` by `2^112` is exact
    // IEEE-754 for all binary16 zeros, subnormals, and normals (`abs < 0x7c00`);
    // only Inf/NaN (`max_abs >= 0x7c00`) takes the per-lane fallback.
    const EXP_BIAS_SCALE: f32 = f32::from_bits(0x7780_0000);
    let mut max_abs = 0i16;
    for &h in src {
        let abs16 = (h & 0x7fff) as i16;
        if abs16 > max_abs {
            max_abs = abs16;
        }
    }
    for i in 0..N {
        let h = src[i];
        let sign = u32::from(h & 0x8000) << 16;
        let abs = u32::from(h & 0x7fff) << 13;
        dst[i] = f32::from_bits(sign | abs) * EXP_BIAS_SCALE;
    }
    if max_abs >= 0x7c00 {
        for i in 0..N {
            if (src[i] & 0x7fff) >= 0x7c00 {
                dst[i] = f32::from_bits(f16_to_f32_bits(src[i]));
            }
        }
    }
}

/// 4-row-wide Pass-1 DWA IDCT over transposed `b[col * 8 + row]`, preserving
/// exact IEEE-754 operation ordering against [`idct_8x8`], and transposing the
/// two `4×4` output halves into `tl` (cols `0..4`) and `tr` (cols `4..8`).
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_dwa_p1_half_tr<const BASE: usize>(
    b: &[f32; 64],
    tl: &mut [[f32; 4]; 4],
    tr: &mut [[f32; 4]; 4],
) {
    let mut o = [[0.0f32; 4]; 8];
    for i in 0..4 {
        let y0 = b[BASE + i];
        let y1 = b[8 + BASE + i];
        let y2 = b[16 + BASE + i];
        let y3 = b[24 + BASE + i];
        let y4 = b[32 + BASE + i];
        let y5 = b[40 + BASE + i];
        let y6 = b[48 + BASE + i];
        let y7 = b[56 + BASE + i];

        let t0 = IDCT_A * (y0 + y4);
        let t3 = IDCT_A * (y0 - y4);
        let t1 = IDCT_C * y2 + IDCT_F * y6;
        let t2 = IDCT_F * y2 - IDCT_C * y6;

        let g0 = t0 + t1;
        let g1 = t3 + t2;
        let g2 = t3 - t2;
        let g3 = t0 - t1;

        let b0 = IDCT_B * y1 + IDCT_D * y3 + IDCT_E * y5 + IDCT_G * y7;
        let b1 = IDCT_D * y1 - IDCT_G * y3 - IDCT_B * y5 - IDCT_E * y7;
        let b2 = IDCT_E * y1 - IDCT_B * y3 + IDCT_G * y5 + IDCT_D * y7;
        let b3 = IDCT_G * y1 - IDCT_E * y3 + IDCT_D * y5 - IDCT_B * y7;

        o[0][i] = g0 + b0;
        o[1][i] = g1 + b1;
        o[2][i] = g2 + b2;
        o[3][i] = g3 + b3;
        o[4][i] = g3 - b3;
        o[5][i] = g2 - b2;
        o[6][i] = g1 - b1;
        o[7][i] = g0 - b0;
    }
    let op = core::hint::black_box(&o);
    for (p, dst) in [(&op[0..4], tl), (&op[4..8], tr)] {
        for i in 0..4 {
            dst[i] = [p[0][i], p[1][i], p[2][i], p[3][i]];
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_dwa_p1_low4_tr<const BASE: usize>(
    b: &[f32; 32],
    tl: &mut [[f32; 4]; 4],
    tr: &mut [[f32; 4]; 4],
) {
    let mut o = [[0.0f32; 4]; 8];
    for i in 0..4 {
        let y0 = b[BASE + i];
        let y1 = b[8 + BASE + i];
        let y2 = b[16 + BASE + i];
        let y3 = b[24 + BASE + i];

        let t0 = IDCT_A * (y0 + 0.0);
        let t3 = IDCT_A * y0;
        let t1 = IDCT_C * y2 + 0.0;
        let t2 = IDCT_F * y2;

        let g0 = t0 + t1;
        let g1 = t3 + t2;
        let g2 = t3 - t2;
        let g3 = t0 - t1;

        let b0 = (IDCT_B * y1 + IDCT_D * y3) + 0.0;
        let b1 = IDCT_D * y1 - IDCT_G * y3;
        let b2 = (IDCT_E * y1 - IDCT_B * y3) + 0.0;
        let b3 = (IDCT_G * y1 - IDCT_E * y3) + 0.0;

        o[0][i] = g0 + b0;
        o[1][i] = g1 + b1;
        o[2][i] = g2 + b2;
        o[3][i] = g3 + b3;
        o[4][i] = g3 - b3;
        o[5][i] = g2 - b2;
        o[6][i] = g1 - b1;
        o[7][i] = g0 - b0;
    }
    let op = core::hint::black_box(&o);
    for (p, dst) in [(&op[0..4], tl), (&op[4..8], tr)] {
        for i in 0..4 {
            dst[i] = [p[0][i], p[1][i], p[2][i], p[3][i]];
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_dwa_p2_8(
    tl: &[[f32; 4]; 4],
    tr: &[[f32; 4]; 4],
    bl: &[[f32; 4]; 4],
    br: &[[f32; 4]; 4],
    out: &mut [f32; 64],
) {
    let rows = out.as_chunks_mut::<8>().0;
    let [o0, o1, o2, o3, o4, o5, o6, o7] = rows else {
        return;
    };
    for (half, (top, bot)) in [(tl, bl), (tr, br)].into_iter().enumerate() {
        let off = half * 4;
        for i in 0..4 {
            let y0 = top[0][i];
            let y1 = top[1][i];
            let y2 = top[2][i];
            let y3 = top[3][i];
            let y4 = bot[0][i];
            let y5 = bot[1][i];
            let y6 = bot[2][i];
            let y7 = bot[3][i];

            let t0 = IDCT_A * (y0 + y4);
            let t3 = IDCT_A * (y0 - y4);
            let t1 = IDCT_C * y2 + IDCT_F * y6;
            let t2 = IDCT_F * y2 - IDCT_C * y6;

            let g0 = t0 + t1;
            let g1 = t3 + t2;
            let g2 = t3 - t2;
            let g3 = t0 - t1;

            let b0 = IDCT_B * y1 + IDCT_D * y3 + IDCT_E * y5 + IDCT_G * y7;
            let b1 = IDCT_D * y1 - IDCT_G * y3 - IDCT_B * y5 - IDCT_E * y7;
            let b2 = IDCT_E * y1 - IDCT_B * y3 + IDCT_G * y5 + IDCT_D * y7;
            let b3 = IDCT_G * y1 - IDCT_E * y3 + IDCT_D * y5 - IDCT_B * y7;

            o0[off + i] = g0 + b0;
            o1[off + i] = g1 + b1;
            o2[off + i] = g2 + b2;
            o3[off + i] = g3 + b3;
            o4[off + i] = g3 - b3;
            o5[off + i] = g2 - b2;
            o6[off + i] = g1 - b1;
            o7[off + i] = g0 - b0;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn idct_dwa_p2_low4(tl: &[[f32; 4]; 4], tr: &[[f32; 4]; 4], out: &mut [f32; 64]) {
    let rows = out.as_chunks_mut::<8>().0;
    let [o0, o1, o2, o3, o4, o5, o6, o7] = rows else {
        return;
    };
    for (half, top) in [tl, tr].into_iter().enumerate() {
        let off = half * 4;
        for i in 0..4 {
            let y0 = top[0][i];
            let y1 = top[1][i];
            let y2 = top[2][i];
            let y3 = top[3][i];

            let t0 = IDCT_A * (y0 + 0.0);
            let t3 = IDCT_A * y0;
            let t1 = IDCT_C * y2 + 0.0;
            let t2 = IDCT_F * y2;

            let g0 = t0 + t1;
            let g1 = t3 + t2;
            let g2 = t3 - t2;
            let g3 = t0 - t1;

            let b0 = (IDCT_B * y1 + IDCT_D * y3) + 0.0;
            let b1 = IDCT_D * y1 - IDCT_G * y3;
            let b2 = (IDCT_E * y1 - IDCT_B * y3) + 0.0;
            let b3 = (IDCT_G * y1 - IDCT_E * y3) + 0.0;

            o0[off + i] = g0 + b0;
            o1[off + i] = g1 + b1;
            o2[off + i] = g2 + b2;
            o3[off + i] = g3 + b3;
            o4[off + i] = g3 - b3;
            o5[off + i] = g2 - b2;
            o6[off + i] = g1 - b1;
            o7[off + i] = g0 - b0;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn idct_8x8_from_raw_t(
    raw_t: &[u16; 64],
    lnz: usize,
    bt: &mut [f32; 64],
    tiles: &mut [[[f32; 4]; 4]; 4],
    out: &mut [f32; 64],
) {
    let [tl, tr, bl, br] = tiles;
    // Zigzag indices `< 14` touch only cols `0..4`; `< 10` touch only rows `0..4`;
    // `< 39` never touch `(row >= 4 && col >= 4)`.
    if lnz < 10 {
        let bt_lo = &mut bt.as_chunks_mut::<32>().0[0];
        f16_to_f32_cols(&raw_t.as_chunks::<32>().0[0], bt_lo);
        idct_dwa_p1_low4_tr::<0>(bt_lo, tl, tr);
        idct_dwa_p2_low4(tl, tr, out);
    } else if lnz < 14 {
        let bt_lo = &mut bt.as_chunks_mut::<32>().0[0];
        f16_to_f32_cols(&raw_t.as_chunks::<32>().0[0], bt_lo);
        idct_dwa_p1_low4_tr::<0>(bt_lo, tl, tr);
        idct_dwa_p1_low4_tr::<4>(bt_lo, bl, br);
        idct_dwa_p2_8(tl, tr, bl, br, out);
    } else {
        f16_to_f32_cols(raw_t, bt);
        idct_dwa_p1_half_tr::<0>(bt, tl, tr);
        if lnz < 39 {
            idct_dwa_p1_low4_tr::<4>(&bt.as_chunks::<32>().0[0], bl, br);
        } else {
            idct_dwa_p1_half_tr::<4>(bt, bl, br);
        }
        idct_dwa_p2_8(tl, tr, bl, br, out);
    }
}

#[inline]
fn active_rows_for_lnz(last_nz: usize) -> usize {
    if last_nz < 2 {
        1
    } else if last_nz < 3 {
        2
    } else if last_nz < 9 {
        3
    } else if last_nz < 10 {
        4
    } else if last_nz < 20 {
        5
    } else if last_nz < 21 {
        6
    } else if last_nz < 35 {
        7
    } else {
        8
    }
}

#[inline]
fn csc709_inverse(y: f32, cb: f32, cr: f32) -> (f32, f32, f32) {
    (
        y + 1.5747 * cr,
        y - 0.1873 * cb - 0.4682 * cr,
        y + 1.8556 * cb,
    )
}

#[derive(Clone, Copy)]
struct DctTarget {
    ch_row_off: usize,
    is_float: bool,
}

struct DctStreams<'a> {
    ac: &'a [u16],
    ac_pos: usize,
    dc: &'a [u8],
    dc_pos: usize,
    lut: Option<&'a [u16]>,
    use_simd: bool,
}

struct BlockGeom {
    width: usize,
    height: usize,
    row_stride: usize,
}

#[inline]
fn write_dct_block_const(
    dst: &mut [u8],
    row_stride: usize,
    target: DctTarget,
    rect: (usize, usize, usize, usize),
    half_val: u16,
) {
    let (x0, y0, max_x, max_y) = rect;
    if target.is_float {
        let le = f16_to_f32_bits(half_val).to_le_bytes();
        for dy in 0..max_y {
            let off = (y0 + dy) * row_stride + target.ch_row_off + x0 * 4;
            for slot in dst[off..off + max_x * 4].as_chunks_mut::<4>().0 {
                *slot = le;
            }
        }
    } else {
        let le = half_val.to_le_bytes();
        for dy in 0..max_y {
            let off = (y0 + dy) * row_stride + target.ch_row_off + x0 * 2;
            for slot in dst[off..off + max_x * 2].as_chunks_mut::<2>().0 {
                *slot = le;
            }
        }
    }
}

#[inline]
fn f32_block_to_f16(block: &[f32; 64], use_simd: bool) -> [u16; 64] {
    let mut halfs = [0u16; 64];
    #[cfg(feature = "simd")]
    if use_simd {
        libimg_simd::exr_f32_to_f16_bits(block, &mut halfs);
        return halfs;
    }
    #[cfg(not(feature = "simd"))]
    let _ = use_simd;
    // Branchless normal-range (`[2^-14, 2^16)`) pass so scalar builds auto-vectorize;
    // fall back only when at least one lane is zero, subnormal, `>= 2^16`, Inf, or NaN.
    let mut special = 0u32;
    for i in 0..64 {
        let bits = block[i].to_bits();
        let abs = bits & 0x7fff_ffff;
        let rel = abs.wrapping_sub(0x3880_0000);
        // `rel >= 0x0f00_0000` iff `abs < 0x3880_0000` or `abs >= 0x4780_0000`.
        special |= u32::from(rel >= 0x0f00_0000);
        let sign = ((bits >> 16) & 0x8000) as u16;
        let odd = (abs >> 13) & 1;
        let rounded = abs.wrapping_sub(0x37ff_f001).wrapping_add(odd);
        halfs[i] = sign | ((rounded >> 13) as u16);
    }
    if special != 0 {
        for (h, &v) in halfs.iter_mut().zip(block) {
            if (v.to_bits() & 0x7fff_ffff).wrapping_sub(0x3880_0000) >= 0x0f00_0000 {
                *h = f32_to_f16_bits(v);
            }
        }
    }
    halfs
}

#[inline]
fn write_dct_block(
    dst: &mut [u8],
    row_stride: usize,
    target: DctTarget,
    rect: (usize, usize, usize, usize),
    block: &[f32; 64],
    lut: Option<&[u16]>,
    (linearize, use_simd): (bool, bool),
) {
    let (x0, y0, max_x, max_y) = rect;
    if !target.is_float {
        if let (true, Some(t)) = (linearize, lut)
            && let Ok(t) = <&[u16; DWA_LUT_LEN]>::try_from(t)
        {
            if max_x == 8 && max_y == 8 {
                let halfs = f32_block_to_f16(block, use_simd);
                for dy in 0..8 {
                    let off = (y0 + dy) * row_stride + target.ch_row_off + x0 * 2;
                    let row = dst[off..off + 16].as_chunks_mut::<2>().0;
                    let src = &halfs[dy * 8..dy * 8 + 8];
                    for i in 0..8 {
                        row[i] = t[src[i] as usize].to_le_bytes();
                    }
                }
                return;
            }
            for dy in 0..max_y {
                let off = (y0 + dy) * row_stride + target.ch_row_off + x0 * 2;
                let row = dst[off..off + max_x * 2].as_chunks_mut::<2>().0;
                let src = &block[dy * 8..dy * 8 + max_x];
                for (slot, &v) in row.iter_mut().zip(src) {
                    *slot = t[f32_to_f16_bits(v) as usize].to_le_bytes();
                }
            }
        } else {
            for dy in 0..max_y {
                let off = (y0 + dy) * row_stride + target.ch_row_off + x0 * 2;
                let row = dst[off..off + max_x * 2].as_chunks_mut::<2>().0;
                let src = &block[dy * 8..dy * 8 + max_x];
                for (slot, &v) in row.iter_mut().zip(src) {
                    let h = apply_to_linear(f32_to_f16_bits(v), lut, linearize);
                    *slot = h.to_le_bytes();
                }
            }
        }
    } else {
        for dy in 0..max_y {
            let off = (y0 + dy) * row_stride + target.ch_row_off + x0 * 4;
            let row = dst[off..off + max_x * 4].as_chunks_mut::<4>().0;
            let src = &block[dy * 8..dy * 8 + max_x];
            for (slot, &v) in row.iter_mut().zip(src) {
                let h = apply_to_linear(f32_to_f16_bits(v), lut, linearize);
                *slot = f16_to_f32_bits(h).to_le_bytes();
            }
        }
    }
}

fn decode_dct_group<const N: usize>(
    targets: [DctTarget; N],
    geom: &BlockGeom,
    linearize: bool,
    streams: &mut DctStreams<'_>,
    dst: &mut [u8],
) -> ImgResult<()> {
    let blocks_x = geom.width.div_ceil(8);
    let blocks_y = geom.height.div_ceil(8);
    let plane_blocks = blocks_x * blocks_y;
    let needed_dc = plane_blocks * N;
    let total_dc = streams.dc.len() / 2;
    if total_dc - streams.dc_pos < needed_dc {
        return Err(ImgError::malformed(
            "truncated OpenEXR DWA DC coefficient stream",
            None,
        ));
    }
    let dc_base = streams.dc_pos;
    streams.dc_pos += needed_dc;
    let dc_pairs = streams.dc.as_chunks::<2>().0;

    let mut blocks = [[0.0f32; 64]; N];
    for by in 0..blocks_y {
        let y0 = by * 8;
        let max_y = (geom.height - y0).min(8);
        for bx in 0..blocks_x {
            let x0 = bx * 8;
            let max_x = (geom.width - x0).min(8);
            let b_idx = by * blocks_x + bx;
            let mut is_const = true;

            for (comp, block) in blocks.iter_mut().enumerate() {
                let dc_h = u16::from_le_bytes(dc_pairs[dc_base + comp * plane_blocks + b_idx]);
                if streams.ac.get(streams.ac_pos) == Some(&0xff00) {
                    streams.ac_pos += 1;
                    block.fill(f16_to_f32(dc_h) * IDCT_DC_SCALE);
                    continue;
                }
                let mut raw = [0u16; 64];
                let lnz = un_rle_ac_into_raw(streams.ac, &mut streams.ac_pos, &mut raw)?;
                if lnz == 0 {
                    block.fill(f16_to_f32(dc_h) * IDCT_DC_SCALE);
                } else {
                    is_const = false;
                    raw[0] = dc_h;
                    #[cfg(feature = "simd")]
                    if streams.use_simd {
                        libimg_simd::exr_dwa_idct_8x8_f16(&raw, block);
                        continue;
                    }
                    let active = active_rows_for_lnz(lnz);
                    for (r_raw, r_dst) in raw
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .zip(block.as_chunks_mut::<8>().0)
                        .take(active)
                    {
                        let bits = super::f16_to_f32_bits_8(r_raw, false);
                        *r_dst = bits.map(f32::from_bits);
                    }
                    block[active * 8..].fill(0.0);
                    idct_8x8(block, active);
                }
            }

            let rect = (x0, y0, max_x, max_y);
            if is_const {
                if let [b0, b1, b2] = blocks.as_mut_slice() {
                    let (r, g, b) = csc709_inverse(b0[0], b1[0], b2[0]);
                    b0[0] = r;
                    b1[0] = g;
                    b2[0] = b;
                }
                for (comp, block) in blocks.iter().enumerate() {
                    let h = apply_to_linear(f32_to_f16_bits(block[0]), streams.lut, linearize);
                    write_dct_block_const(dst, geom.row_stride, targets[comp], rect, h);
                }
            } else {
                if let [b0, b1, b2] = blocks.as_mut_slice() {
                    for ((c0, c1), c2) in b0.iter_mut().zip(b1.iter_mut()).zip(b2.iter_mut()) {
                        let (r, g, b) = csc709_inverse(*c0, *c1, *c2);
                        *c0 = r;
                        *c1 = g;
                        *c2 = b;
                    }
                }
                for (comp, block) in blocks.iter().enumerate() {
                    write_dct_block(
                        dst,
                        geom.row_stride,
                        targets[comp],
                        rect,
                        block,
                        streams.lut,
                        (linearize, streams.use_simd),
                    );
                }
            }
        }
    }
    Ok(())
}

/// Direct fast path for an unclipped 3-channel RGB CSC `LOSSY_DCT` block, writing
/// interleaved native-endian `RGBA_F32` (alpha `1.0`) straight into `out` without
/// an intermediate little-endian scanline buffer.
fn decode_csc_rgb_into_rgba(
    clip: BlockClip,
    streams: &mut DctStreams<'_>,
    lut_f32: Option<&[u32; DWA_LUT_LEN]>,
    out: &mut [u8],
) -> ImgResult<()> {
    let width = clip.bw;
    let height = clip.bh;
    let blocks_x = width.div_ceil(8);
    let blocks_y = height.div_ceil(8);
    let plane_blocks = blocks_x * blocks_y;
    let needed_dc = plane_blocks * 3;
    let total_dc = streams.dc.len() / 2;
    if total_dc - streams.dc_pos < needed_dc {
        return Err(ImgError::malformed(
            "truncated OpenEXR DWA DC coefficient stream",
            None,
        ));
    }
    let dc_base = streams.dc_pos;
    streams.dc_pos += needed_dc;
    let dc_pairs = streams.dc.as_chunks::<2>().0;
    let dst_stride = clip.disp_w * 16;
    let lut_arr = streams
        .lut
        .and_then(|t| <&[u16; DWA_LUT_LEN]>::try_from(t).ok());

    let mut blocks = [[0.0f32; 64]; 3];
    #[cfg(not(target_arch = "wasm32"))]
    let mut raws = [[0u16; 64]; 3];
    #[cfg(not(target_arch = "wasm32"))]
    let mut bt = [0.0f32; 64];
    #[cfg(not(target_arch = "wasm32"))]
    let mut tiles = [[[0.0f32; 4]; 4]; 4];
    for by in 0..blocks_y {
        let y0 = by * 8;
        let max_y = (height - y0).min(8);
        for bx in 0..blocks_x {
            let x0 = bx * 8;
            let max_x = (width - x0).min(8);
            let b_idx = by * blocks_x + bx;
            let dst_base = (clip.dst_y0 + y0) * dst_stride + (clip.dst_x0 + x0) * 16;

            #[cfg(feature = "simd")]
            if streams.use_simd
                && max_x == 8
                && max_y == 8
                && let Some(lut) = lut_arr
            {
                let mut raw = [[0u16; 64]; 3];
                let mut is_dc = [false; 3];
                for comp in 0..3 {
                    let dc_h = u16::from_le_bytes(dc_pairs[dc_base + comp * plane_blocks + b_idx]);
                    if streams.ac.get(streams.ac_pos) == Some(&0xff00) {
                        streams.ac_pos += 1;
                        is_dc[comp] = true;
                    } else {
                        let lnz =
                            un_rle_ac_into_raw(streams.ac, &mut streams.ac_pos, &mut raw[comp])?;
                        is_dc[comp] = lnz == 0;
                    }
                    raw[comp][0] = dc_h;
                }
                if is_dc == [true, true, true] {
                    let (r, g, b) = csc709_inverse(
                        f16_to_f32(raw[0][0]) * IDCT_DC_SCALE,
                        f16_to_f32(raw[1][0]) * IDCT_DC_SCALE,
                        f16_to_f32(raw[2][0]) * IDCT_DC_SCALE,
                    );
                    let px = pack_rgba(
                        f16_to_f32_bits(lut[f32_to_f16_bits(r) as usize]).to_ne_bytes(),
                        f16_to_f32_bits(lut[f32_to_f16_bits(g) as usize]).to_ne_bytes(),
                        f16_to_f32_bits(lut[f32_to_f16_bits(b) as usize]).to_ne_bytes(),
                        ONE_F32_NE,
                    );
                    for dy in 0..8 {
                        let off = dst_base + dy * dst_stride;
                        out[off..off + 128].as_chunks_mut::<16>().0.fill(px);
                    }
                } else {
                    libimg_simd::exr_dwa_idct_csc_lut_rgba_8x8(
                        &raw,
                        is_dc,
                        lut,
                        &mut out[dst_base..],
                        dst_stride,
                    );
                }
                continue;
            }

            let mut is_const = true;
            #[cfg(not(target_arch = "wasm32"))]
            {
                // Un-RLE all 3 components before `f16 -> f32` so 2-byte scalar
                // stores drain before 16-byte vector loads (no STLF stall).
                let mut lnzs = [0usize; 3];
                let mut dcs = [0u16; 3];
                for comp in 0..3 {
                    let dc_h = u16::from_le_bytes(dc_pairs[dc_base + comp * plane_blocks + b_idx]);
                    dcs[comp] = dc_h;
                    if streams.ac.get(streams.ac_pos) == Some(&0xff00) {
                        streams.ac_pos += 1;
                        continue;
                    }
                    raws[comp] = [0u16; 64];
                    let lnz =
                        un_rle_ac_into_raw_t(streams.ac, &mut streams.ac_pos, &mut raws[comp])?;
                    if lnz != 0 {
                        is_const = false;
                        raws[comp][0] = dc_h;
                        lnzs[comp] = lnz;
                    }
                }
                if is_const {
                    for comp in 0..3 {
                        blocks[comp][0] = f16_to_f32(dcs[comp]) * IDCT_DC_SCALE;
                    }
                } else {
                    for comp in 0..3 {
                        if lnzs[comp] == 0 {
                            blocks[comp].fill(f16_to_f32(dcs[comp]) * IDCT_DC_SCALE);
                        } else {
                            idct_8x8_from_raw_t(
                                &raws[comp],
                                lnzs[comp],
                                &mut bt,
                                &mut tiles,
                                &mut blocks[comp],
                            );
                        }
                    }
                }
            }
            #[cfg(target_arch = "wasm32")]
            for (comp, block) in blocks.iter_mut().enumerate() {
                let dc_h = u16::from_le_bytes(dc_pairs[dc_base + comp * plane_blocks + b_idx]);
                if streams.ac.get(streams.ac_pos) == Some(&0xff00) {
                    streams.ac_pos += 1;
                    block.fill(f16_to_f32(dc_h) * IDCT_DC_SCALE);
                    continue;
                }
                let mut raw = [0u16; 64];
                let lnz = un_rle_ac_into_raw(streams.ac, &mut streams.ac_pos, &mut raw)?;
                if lnz == 0 {
                    block.fill(f16_to_f32(dc_h) * IDCT_DC_SCALE);
                } else {
                    is_const = false;
                    raw[0] = dc_h;
                    let active = active_rows_for_lnz(lnz);
                    for (r_raw, r_dst) in raw
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .zip(block.as_chunks_mut::<8>().0)
                        .take(active)
                    {
                        let bits = super::f16_to_f32_bits_8(r_raw, false);
                        *r_dst = bits.map(f32::from_bits);
                    }
                    block[active * 8..].fill(0.0);
                    idct_8x8(block, active);
                }
            }

            if is_const {
                let (r, g, b) = csc709_inverse(blocks[0][0], blocks[1][0], blocks[2][0]);
                let px = pack_rgba(
                    f16_to_f32_bits(apply_to_linear(f32_to_f16_bits(r), streams.lut, true))
                        .to_ne_bytes(),
                    f16_to_f32_bits(apply_to_linear(f32_to_f16_bits(g), streams.lut, true))
                        .to_ne_bytes(),
                    f16_to_f32_bits(apply_to_linear(f32_to_f16_bits(b), streams.lut, true))
                        .to_ne_bytes(),
                    ONE_F32_NE,
                );
                for dy in 0..max_y {
                    let off = dst_base + dy * dst_stride;
                    out[off..off + max_x * 16].as_chunks_mut::<16>().0.fill(px);
                }
            } else if max_x == 8
                && max_y == 8
                && let Some(lf) = lut_f32
            {
                let [b0, b1, b2] = &mut blocks;
                for ((c0, c1), c2) in b0.iter_mut().zip(b1.iter_mut()).zip(b2.iter_mut()) {
                    let (r, g, b) = csc709_inverse(*c0, *c1, *c2);
                    *c0 = r;
                    *c1 = g;
                    *c2 = b;
                }
                let rh = f32_block_to_f16(&blocks[0], false);
                let gh = f32_block_to_f16(&blocks[1], false);
                let bh = f32_block_to_f16(&blocks[2], false);
                for dy in 0..8 {
                    let s = dy * 8;
                    let off = dst_base + dy * dst_stride;
                    #[cfg(all(not(target_arch = "wasm32"), target_endian = "little"))]
                    {
                        const ONE_HI: u64 = (1.0f32.to_bits() as u64) << 32;
                        let row = out[off..off + 128].as_chunks_mut::<8>().0;
                        for i in 0..8 {
                            let r = u64::from(lf[rh[s + i] as usize]);
                            let g = u64::from(lf[gh[s + i] as usize]);
                            let b = u64::from(lf[bh[s + i] as usize]);
                            row[2 * i] = (r | (g << 32)).to_le_bytes();
                            row[2 * i + 1] = (b | ONE_HI).to_le_bytes();
                        }
                    }
                    #[cfg(not(all(not(target_arch = "wasm32"), target_endian = "little")))]
                    {
                        let row = out[off..off + 128].as_chunks_mut::<4>().0;
                        for i in 0..8 {
                            row[4 * i] = lf[rh[s + i] as usize].to_ne_bytes();
                            row[4 * i + 1] = lf[gh[s + i] as usize].to_ne_bytes();
                            row[4 * i + 2] = lf[bh[s + i] as usize].to_ne_bytes();
                            row[4 * i + 3] = ONE_F32_NE;
                        }
                    }
                }
            } else if max_x == 8
                && max_y == 8
                && let Some(lut) = lut_arr
            {
                let [b0, b1, b2] = &mut blocks;
                for ((c0, c1), c2) in b0.iter_mut().zip(b1.iter_mut()).zip(b2.iter_mut()) {
                    let (r, g, b) = csc709_inverse(*c0, *c1, *c2);
                    *c0 = r;
                    *c1 = g;
                    *c2 = b;
                }
                let rh = f32_block_to_f16(&blocks[0], false);
                let gh = f32_block_to_f16(&blocks[1], false);
                let bh = f32_block_to_f16(&blocks[2], false);
                for dy in 0..8 {
                    let s = dy * 8;
                    let mut rl = [0u16; 8];
                    let mut gl = [0u16; 8];
                    let mut bl = [0u16; 8];
                    for i in 0..8 {
                        rl[i] = lut[rh[s + i] as usize];
                        gl[i] = lut[gh[s + i] as usize];
                        bl[i] = lut[bh[s + i] as usize];
                    }
                    let rf = super::f16_to_f32_bits_8(&rl, false);
                    let gf = super::f16_to_f32_bits_8(&gl, false);
                    let bf = super::f16_to_f32_bits_8(&bl, false);
                    let off = dst_base + dy * dst_stride;
                    let row = out[off..off + 128].as_chunks_mut::<16>().0;
                    for i in 0..8 {
                        row[i] = pack_rgba(
                            rf[i].to_ne_bytes(),
                            gf[i].to_ne_bytes(),
                            bf[i].to_ne_bytes(),
                            ONE_F32_NE,
                        );
                    }
                }
            } else {
                for dy in 0..max_y {
                    let off = dst_base + dy * dst_stride;
                    let row = out[off..off + max_x * 16].as_chunks_mut::<16>().0;
                    let s = dy * 8;
                    for (dx, slot) in row.iter_mut().enumerate() {
                        let (r, g, b) =
                            csc709_inverse(blocks[0][s + dx], blocks[1][s + dx], blocks[2][s + dx]);
                        *slot = pack_rgba(
                            f16_to_f32_bits(apply_to_linear(f32_to_f16_bits(r), streams.lut, true))
                                .to_ne_bytes(),
                            f16_to_f32_bits(apply_to_linear(f32_to_f16_bits(g), streams.lut, true))
                                .to_ne_bytes(),
                            f16_to_f32_bits(apply_to_linear(f32_to_f16_bits(b), streams.lut, true))
                                .to_ne_bytes(),
                            ONE_F32_NE,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Decompress a `DWAA` or `DWAB` block. Returns `Ok(true)` when an unclipped
/// 3-channel RGB CSC block was emitted directly into `out` (native-endian
/// `RGBA_F32`), or `Ok(false)` after populating `block_buf[..clip.expected_len]`
/// with little-endian scanline-interleaved bytes for the caller to blit.
pub(super) fn decompress_dwa(
    src: &[u8],
    channels: &[ExrChannel<'_>],
    mode: ExrChannelMode,
    clip: BlockClip,
    row_stride: usize,
    out: &mut [u8],
    scratch: (&mut DwaScratch, &mut Vec<u8>, &mut LiveBudget<'_>),
) -> ImgResult<bool> {
    let (sc, block_buf, live) = scratch;
    let width = clip.bw;
    let height = clip.bh;
    let expected_len = clip.expected_len;
    debug_assert_eq!(expected_len, height * row_stride);

    if src.len() < DWA_HEADER_BYTES {
        return Err(ImgError::malformed(
            "truncated OpenEXR DWA chunk header",
            Some(src.len() as u64),
        ));
    }
    let mut hdr = [0u64; DWA_HEADER_FIELDS];
    for (slot, chunk) in hdr
        .iter_mut()
        .zip(src[..DWA_HEADER_BYTES].as_chunks::<8>().0)
    {
        *slot = u64::from_le_bytes(*chunk);
    }

    let version = hdr[0];
    let unknown_unc = hdr[1];
    let unknown_comp = hdr[2];
    let ac_comp = hdr[3];
    let dc_comp = hdr[4];
    let rle_comp = hdr[5];
    let rle_unc = hdr[6];
    let rle_raw = hdr[7];
    let ac_count = hdr[8];
    let dc_count = hdr[9];
    let ac_compression = hdr[10];

    if version > DWA_MAX_VERSION {
        return Err(ImgError::unsupported(
            format!("unsupported OpenEXR DWA chunk version {version}"),
            Some(0),
        ));
    }

    // All size/count fields must be non-negative as signed 64-bit integers.
    for &field in &hdr[1..10] {
        if field > i64::MAX as u64 {
            return Err(ImgError::malformed(
                "negative OpenEXR DWA header size field",
                None,
            ));
        }
    }

    let uncomp_len = expected_len as u64;
    if unknown_unc
        .checked_add(rle_raw)
        .is_none_or(|sum| sum > uncomp_len)
    {
        return Err(ImgError::malformed(
            "OpenEXR DWA uncompressed sizes exceed block size",
            None,
        ));
    }

    let total_comp = unknown_comp
        .checked_add(ac_comp)
        .and_then(|s| s.checked_add(dc_comp))
        .and_then(|s| s.checked_add(rle_comp))
        .ok_or_else(|| ImgError::malformed("OpenEXR DWA compressed size overflow", None))?;

    live.ensure_len(&mut sc.schemes, channels.len(), Scheme::Unknown)?;
    live.ensure_len(&mut sc.processed, channels.len(), false)?;
    live.ensure_cap(&mut sc.csc_sets, channels.len())?;

    let after_hdr = &src[DWA_HEADER_BYTES..];
    let rules_len = if version < 2 {
        classify_channels(
            channels,
            &LEGACY_RULES,
            &mut sc.schemes[..channels.len()],
            &mut sc.csc_sets,
            live,
        )?;
        0usize
    } else {
        let mark = live.mark();
        let (rules, rlen) = read_v2_rules(after_hdr, live)?;
        let res = classify_channels(
            channels,
            &rules,
            &mut sc.schemes[..channels.len()],
            &mut sc.csc_sets,
            live,
        );
        drop(rules);
        live.restore(mark);
        res?;
        rlen
    };

    let payload = &after_hdr[rules_len..];
    if total_comp > payload.len() as u64 {
        return Err(ImgError::malformed_bounds(
            "truncated OpenEXR DWA compressed payload",
            Some((DWA_HEADER_BYTES + rules_len) as u64),
            total_comp,
            payload.len() as u64,
        ));
    }

    // Slice compressed sub-streams: UNKNOWN, AC, DC, RLE.
    let u_end = unknown_comp as usize;
    let a_end = u_end + (ac_comp as usize);
    let d_end = a_end + (dc_comp as usize);
    let r_end = d_end + (rle_comp as usize);
    let comp_unknown = &payload[..u_end];
    let comp_ac = &payload[u_end..a_end];
    let comp_dc = &payload[a_end..d_end];
    let comp_rle = &payload[d_end..r_end];

    // Compute exact per-scheme byte/block requirements before allocating.
    let pixels = width * height;
    let mut req_unknown = 0u64;
    let mut req_rle = 0u64;
    let mut num_dct = 0u64;
    let mut needs_linear = !sc.csc_sets.is_empty();
    let schemes = &sc.schemes[..channels.len()];
    for (ch, &scheme) in channels.iter().zip(schemes) {
        let ch_bytes = (pixels as u64) * (ch.sample_type.bytes_per_sample() as u64);
        match scheme {
            Scheme::Unknown => req_unknown += ch_bytes,
            Scheme::Rle => req_rle += ch_bytes,
            Scheme::LossyDct => {
                if ch.sample_type == ExrSampleType::Uint {
                    return Err(ImgError::malformed(
                        "OpenEXR DWA LOSSY_DCT is invalid for UINT channels",
                        None,
                    ));
                }
                num_dct += 1;
                if !ch.p_linear {
                    needs_linear = true;
                }
            }
        }
    }

    if req_unknown > 0 {
        if unknown_unc != req_unknown || unknown_comp == 0 {
            return Err(ImgError::malformed(
                "OpenEXR DWA UNKNOWN stream size mismatch",
                None,
            ));
        }
    } else if unknown_unc != 0 || unknown_comp != 0 {
        return Err(ImgError::malformed(
            "unexpected OpenEXR DWA UNKNOWN stream data",
            None,
        ));
    }

    if req_rle > 0 {
        let max_rle_unc = req_rle
            .checked_mul(2)
            .ok_or_else(|| ImgError::overflow("exr_dwa_rle_max", Some(req_rle), Some(2)))?;
        if rle_raw != req_rle || rle_comp == 0 || rle_unc > max_rle_unc {
            return Err(ImgError::malformed(
                "OpenEXR DWA RLE stream size mismatch",
                None,
            ));
        }
    } else if rle_raw != 0 || rle_comp != 0 || rle_unc != 0 {
        return Err(ImgError::malformed(
            "unexpected OpenEXR DWA RLE stream data",
            None,
        ));
    }

    let blocks_per_chan = (width.div_ceil(8) as u64)
        .checked_mul(height.div_ceil(8) as u64)
        .ok_or_else(|| {
            ImgError::overflow("exr_dwa_blocks", Some(width as u64), Some(height as u64))
        })?;
    let max_dc = blocks_per_chan
        .checked_mul(num_dct)
        .ok_or_else(|| ImgError::overflow("exr_dwa_dc", Some(blocks_per_chan), Some(num_dct)))?;
    let max_ac = max_dc
        .checked_mul(63)
        .ok_or_else(|| ImgError::overflow("exr_dwa_ac", Some(max_dc), Some(63)))?;

    if dc_count > max_dc || ac_count > max_ac {
        return Err(ImgError::malformed(
            "OpenEXR DWA DCT coefficient count exceeds block capacity",
            None,
        ));
    }
    if (dc_comp == 0 && dc_count != 0) || (ac_comp == 0 && ac_count != 0) {
        return Err(ImgError::malformed(
            "OpenEXR DWA missing compressed DCT stream for non-zero count",
            None,
        ));
    }

    let direct_rgb_csc = channels.len() == 3
        && req_unknown == 0
        && req_rle == 0
        && clip.src_x0 == 0
        && clip.src_y0 == 0
        && clip.copy_w == width
        && clip.copy_h == height
        && matches!(
            (sc.csc_sets.as_slice(), mode),
            (&[[ri, gi, bi]], ExrChannelMode::Rgb { r, g, b })
                if channels[ri].byte_offset == r.byte_offset
                    && channels[gi].byte_offset == g.byte_offset
                    && channels[bi].byte_offset == b.byte_offset
        );

    // Reserve the intermediate scanline buffer before optional Huffman /
    // `toLinear` LUTs when not taking the direct RGBA_F32 path so tight budgets
    // never starve.
    if !direct_rgb_csc {
        live.ensure_len(block_buf, expected_len, 0)?;
    }

    // 1. Decompress UNKNOWN stream (zlib).
    let unknown_len = usize::try_from(unknown_unc)
        .map_err(|_| ImgError::overflow("exr_dwa_unknown_usize", Some(unknown_unc), None))?;
    if unknown_len > 0 {
        live.ensure_len(&mut sc.unknown, unknown_len, 0)?;
        decompress_zlib_exact(
            comp_unknown,
            &mut sc.unknown[..unknown_len],
            "OpenEXR DWA UNKNOWN",
        )?;
    }

    // 2. Decompress AC stream (OpenEXR Huffman or zlib).
    let ac_len = usize::try_from(ac_count)
        .map_err(|_| ImgError::overflow("exr_dwa_ac_usize", Some(ac_count), None))?;
    if ac_comp > 0 {
        live.ensure_len(&mut sc.ac, ac_len, 0)?;
        match ac_compression {
            AC_STATIC_HUFFMAN => {
                huf_decompress(comp_ac, &mut sc.ac[..ac_len], &mut sc.huf, live)?;
            }
            AC_DEFLATE => {
                let ac_bytes = ac_len
                    .checked_mul(2)
                    .ok_or_else(|| ImgError::overflow("exr_dwa_ac_bytes", Some(ac_count), None))?;
                live.ensure_len(&mut sc.tmp, ac_bytes, 0)?;
                decompress_zlib_exact(comp_ac, &mut sc.tmp[..ac_bytes], "OpenEXR DWA AC")?;
                for (slot, &pair) in sc.ac[..ac_len]
                    .iter_mut()
                    .zip(sc.tmp[..ac_bytes].as_chunks::<2>().0)
                {
                    *slot = u16::from_le_bytes(pair);
                }
            }
            _ => {
                return Err(ImgError::malformed(
                    format!("invalid OpenEXR DWA AC compression mode {ac_compression}"),
                    None,
                ));
            }
        }
    }

    // 3. Decompress DC stream (zlib + OpenEXR predictor/reorder).
    let dc_bytes_u64 = dc_count
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("exr_dwa_dc_bytes", Some(dc_count), Some(2)))?;
    let dc_bytes = usize::try_from(dc_bytes_u64)
        .map_err(|_| ImgError::overflow("exr_dwa_dc_usize", Some(dc_bytes_u64), None))?;
    if dc_comp > 0 {
        live.ensure_len(&mut sc.dc, dc_bytes, 0)?;
        live.ensure_len(&mut sc.tmp, dc_bytes, 0)?;
        decompress_zlib_exact(comp_dc, &mut sc.tmp[..dc_bytes], "OpenEXR DWA DC")?;
        unpredict_and_reorder(&mut sc.tmp[..dc_bytes], &mut sc.dc[..dc_bytes]);
    }

    // 4. Decompress RLE stream (zlib + raw OpenEXR RLE).
    let rle_raw_len = usize::try_from(rle_raw)
        .map_err(|_| ImgError::overflow("exr_dwa_rle_raw_usize", Some(rle_raw), None))?;
    if rle_raw_len > 0 {
        let rle_unc_len = usize::try_from(rle_unc)
            .map_err(|_| ImgError::overflow("exr_dwa_rle_unc_usize", Some(rle_unc), None))?;
        live.ensure_len(&mut sc.tmp, rle_unc_len, 0)?;
        live.ensure_len(&mut sc.rle_raw, rle_raw_len, 0)?;
        decompress_zlib_exact(comp_rle, &mut sc.tmp[..rle_unc_len], "OpenEXR DWA RLE")?;
        rle_decompress_raw(&sc.tmp[..rle_unc_len], &mut sc.rle_raw[..rle_raw_len])?;
    }

    // Lazily populate the `toLinear` LUT after required buffers are allocated,
    // so a tight budget falls back to inline evaluation cleanly. On the scalar
    // direct-RGBA path (or when hardware AVX2+F16C is unavailable), store
    // `half -> f32` bits directly to skip per-pixel `f16 -> f32` conversion
    // (and avoid allocating the `u16` LUT as well).
    #[cfg(feature = "simd")]
    let use_hw_f16c = live.simd && libimg_simd::has_hw_exr_f16c();
    #[cfg(not(feature = "simd"))]
    let use_hw_f16c = false;
    if direct_rgb_csc
        && !use_hw_f16c
        && sc.to_linear_f32.is_empty()
        && pixels >= DWA_LUT_PIXEL_THRESHOLD
        && live.can_reserve((DWA_LUT_LEN * 4) as u64)
        && live
            .ensure_len(&mut sc.to_linear_f32, DWA_LUT_LEN, 0)
            .is_ok()
    {
        let lf = &mut sc.to_linear_f32;
        lf[0] = 0;
        lf[0x8000] = 0;
        for i in 1..0x0c00usize {
            lf[i] = 0;
            lf[0x8000 | i] = 0x8000_0000;
        }
        for i in 0x0c00..0x4680usize {
            let b = f16_to_f32_bits(dwa_to_linear_half(i as u16));
            lf[i] = b;
            lf[0x8000 | i] = 0x8000_0000 | b;
        }
        for i in 0x4680..0x7c00usize {
            lf[i] = 0x7f80_0000;
            lf[0x8000 | i] = 0xff80_0000;
        }
        for i in 0x7c00..0x8000usize {
            lf[i] = 0;
            lf[0x8000 | i] = 0;
        }
    }
    let lut_f32 = <&[u32; DWA_LUT_LEN]>::try_from(sc.to_linear_f32.as_slice()).ok();
    if needs_linear
        && (use_hw_f16c || !direct_rgb_csc || lut_f32.is_none())
        && sc.to_linear.is_empty()
        && pixels >= DWA_LUT_PIXEL_THRESHOLD
        && live.can_reserve((DWA_LUT_LEN * 2) as u64)
        && live.ensure_len(&mut sc.to_linear, DWA_LUT_LEN, 0).is_ok()
    {
        fill_to_linear_lut(&mut sc.to_linear);
    }
    let lut = if sc.to_linear.len() == DWA_LUT_LEN {
        Some(sc.to_linear.as_slice())
    } else {
        None
    };

    let geom = BlockGeom {
        width,
        height,
        row_stride,
    };
    let mut streams = DctStreams {
        ac: &sc.ac[..ac_len],
        ac_pos: 0,
        dc: &sc.dc[..dc_bytes],
        dc_pos: 0,
        lut,
        use_simd: use_hw_f16c,
    };

    if direct_rgb_csc {
        decode_csc_rgb_into_rgba(clip, &mut streams, lut_f32, out)?;
        return Ok(true);
    }

    let dst = &mut block_buf[..expected_len];
    let processed = &mut sc.processed[..channels.len()];
    processed.fill(false);

    // 5. Decode 3-channel CSC (Y'CbCr -> R'G'B') LOSSY_DCT sets first.
    for &[r, g, b] in &sc.csc_sets {
        let mk = |idx: usize| DctTarget {
            ch_row_off: channels[idx].byte_offset * width,
            is_float: channels[idx].sample_type == ExrSampleType::Float,
        };
        decode_dct_group([mk(r), mk(g), mk(b)], &geom, true, &mut streams, dst)?;
        processed[r] = true;
        processed[g] = true;
        processed[b] = true;
    }

    // 6. Decode remaining channels in header order.
    let mut rle_off = 0usize;
    let mut unk_off = 0usize;
    for (c, ch) in channels.iter().enumerate() {
        let bps = ch.sample_type.bytes_per_sample();
        let ch_bytes = pixels * bps;
        if processed[c] {
            continue;
        }
        let ch_row_off = ch.byte_offset * width;
        match sc.schemes[c] {
            Scheme::LossyDct => {
                let target = DctTarget {
                    ch_row_off,
                    is_float: ch.sample_type == ExrSampleType::Float,
                };
                decode_dct_group([target], &geom, !ch.p_linear, &mut streams, dst)?;
            }
            Scheme::Rle => {
                let src_ch = &sc.rle_raw[rle_off..rle_off + ch_bytes];
                rle_off += ch_bytes;
                if bps == 2 {
                    let (p0, p1) = src_ch.split_at(pixels);
                    for y in 0..height {
                        let s = y * width;
                        let d = y * row_stride + ch_row_off;
                        let out_row = dst[d..d + width * 2].as_chunks_mut::<2>().0;
                        for ((slot, &b0), &b1) in out_row
                            .iter_mut()
                            .zip(&p0[s..s + width])
                            .zip(&p1[s..s + width])
                        {
                            *slot = [b0, b1];
                        }
                    }
                } else {
                    let p0 = &src_ch[..pixels];
                    let p1 = &src_ch[pixels..pixels * 2];
                    let p2 = &src_ch[pixels * 2..pixels * 3];
                    let p3 = &src_ch[pixels * 3..pixels * 4];
                    for y in 0..height {
                        let s = y * width;
                        let d = y * row_stride + ch_row_off;
                        let out_row = dst[d..d + width * 4].as_chunks_mut::<4>().0;
                        for ((((slot, &b0), &b1), &b2), &b3) in out_row
                            .iter_mut()
                            .zip(&p0[s..s + width])
                            .zip(&p1[s..s + width])
                            .zip(&p2[s..s + width])
                            .zip(&p3[s..s + width])
                        {
                            *slot = [b0, b1, b2, b3];
                        }
                    }
                }
            }
            Scheme::Unknown => {
                let src_ch = &sc.unknown[unk_off..unk_off + ch_bytes];
                unk_off += ch_bytes;
                let ch_row_bytes = width * bps;
                for y in 0..height {
                    let s = y * ch_row_bytes;
                    let d = y * row_stride + ch_row_off;
                    dst[d..d + ch_row_bytes].copy_from_slice(&src_ch[s..s + ch_row_bytes]);
                }
            }
        }
    }

    Ok(false)
}
