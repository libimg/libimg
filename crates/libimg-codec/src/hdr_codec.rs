//! Clean-room Radiance HDR (`#?RADIANCE` / `#?RGBE`) decoder and encoder.
//!
//! Supports flat, legacy (old) RLE, and new adaptive RLE scanlines across all 8 Radiance
//! orientations, decoding `32-bit_rle_rgbe` and `32-bit_rle_xyze` (converted via CIE XYZ ->
//! linear sRGB/Rec.709 D65 matrix) into interleaved linear `F32` RGB.

use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};
use libimg_io::SafeCursor;

use crate::preflight::{self, HdrEncoding, parse_hdr_header};
use crate::{ContainerKind, DecodedImage};

/// Convert a 4-byte Radiance RGBE/XYZE tuple into linear `f32` triplets.
///
/// Exponent `0` maps cleanly to `[0.0, 0.0, 0.0]`; `e in 1..=255` computes `c * 2^(e - 136)`
/// directly via IEEE-754 exponent bits (including subnormal `e = 1`), matching `image` 0.25.
#[inline]
fn rgbe_to_f32(r: u8, g: u8, b: u8, e: u8) -> [f32; 3] {
    if e == 0 {
        return [0.0, 0.0, 0.0];
    }
    let exp = f32::from_bits(if e > 1 {
        u32::from(e - 1) << 23
    } else {
        1u32 << 22
    }) * 0.003_906_25;
    [exp * f32::from(r), exp * f32::from(g), exp * f32::from(b)]
}

/// Convert CIE 1931 XYZ to linear sRGB / Rec.709 (D65, IEC 61966-2-1).
#[inline]
fn xyz_to_linear_srgb([x, y, z]: [f32; 3]) -> [f32; 3] {
    [
        3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z,
        -0.969_266 * x + 1.876_010_8 * y + 0.041_556 * z,
        0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z,
    ]
}

/// Encode a linear `f32` RGB triplet into 4-byte Radiance RGBE without overflowing on
/// negative, subnormal, `NaN`, or `Inf` inputs.
#[inline]
fn f32_to_rgbe(r: f32, g: f32, b: f32) -> [u8; 4] {
    let sanitize = |v: f32| -> f32 { if v.is_nan() || v <= 0.0 { 0.0 } else { v } };
    let sr = sanitize(r);
    let sg = sanitize(g);
    let sb = sanitize(b);
    let mx = sr.max(sg).max(sb);
    if mx <= 0.0 {
        return [0, 0, 0, 0];
    }
    if !mx.is_finite() {
        let cap = |v: f32| -> u8 { if v.is_infinite() { 255 } else { 0 } };
        return [cap(sr), cap(sg), cap(sb), 255];
    }
    let exp = (f64::from(mx).log2().floor() as i32) + 1;
    let biased = exp + 128;
    if biased < 1 {
        return [0, 0, 0, 0];
    }
    if biased > 255 {
        // Clamp to maximum representable exponent `e = 255` (scale 2^127).
        let inv = f64::from(2.0_f32.powi(127));
        let q = |v: f32| -> u8 { ((f64::from(v) / inv) * 256.0).trunc().clamp(0.0, 255.0) as u8 };
        return [q(sr), q(sg), q(sb), 255];
    }
    let scale = 2.0_f64.powi(8 - exp);
    let q = |v: f32| -> u8 { (f64::from(v) * scale).trunc().clamp(0.0, 255.0) as u8 };
    [q(sr), q(sg), q(sb), biased as u8]
}

/// Decode a Radiance HDR image into interleaved linear `F32` RGB under [`ResourceBudget`].
pub fn decode_hdr(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_hdr_preflighted(src, budget, &report)
}

pub(crate) fn decode_hdr_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Hdr {
        return Err(ImgError::malformed(
            format!(
                "expected Radiance HDR container, got {:?}",
                report.container
            ),
            Some(0),
        ));
    }
    let hdr = parse_hdr_header(src, true, budget)?
        .ok_or_else(|| ImgError::malformed("truncated Radiance HDR header", Some(0)))?;

    let format = PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false)?;
    let mut spec = ImageSpec::new(hdr.width, hdr.height, format)?;
    spec.color = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Linear,
        alpha: AlphaMode::Opaque,
        cicp: None,
        icc_profile: None,
    };
    budget.check_spec(&spec)?;

    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let (num_scanlines, scan_len) = if hdr.y_major { (h, w) } else { (w, h) };
    let out_bytes = spec.buffer_bytes_u64()?;
    let scratch_bytes = (scan_len as u64)
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("hdr_scratch_bytes", Some(scan_len as u64), Some(4)))?;
    budget.check_alloc_bytes(out_bytes.checked_add(scratch_bytes).ok_or_else(|| {
        ImgError::overflow("hdr_total_live_bytes", Some(out_bytes), Some(scratch_bytes))
    })?)?;

    let mut out = vec![0u8; out_bytes as usize];
    // Planar scratch `[R..., G..., B..., E...]` of length `4 * scan_len`.
    let mut planes = vec![0u8; scratch_bytes as usize];
    let mut cur = SafeCursor::with_base_offset(&src[hdr.data_offset..], hdr.data_offset as u64);
    let is_xyze = hdr.encoding == HdrEncoding::Xyze;
    let standard_order = hdr.y_major && !hdr.flip_x && !hdr.flip_y;

    for line_idx in 0..num_scanlines {
        read_hdr_scanline(&mut cur, scan_len, &mut planes)?;
        let (r_plane, rest) = planes.split_at(scan_len);
        let (g_plane, rest) = rest.split_at(scan_len);
        let (b_plane, e_plane) = rest.split_at(scan_len);

        if standard_order {
            let dst_row = &mut out[line_idx * w * 12..(line_idx + 1) * w * 12];
            for (i, dst) in dst_row.as_chunks_mut::<12>().0.iter_mut().enumerate() {
                let mut rgb = rgbe_to_f32(r_plane[i], g_plane[i], b_plane[i], e_plane[i]);
                if is_xyze {
                    rgb = xyz_to_linear_srgb(rgb);
                }
                dst[0..4].copy_from_slice(&rgb[0].to_ne_bytes());
                dst[4..8].copy_from_slice(&rgb[1].to_ne_bytes());
                dst[8..12].copy_from_slice(&rgb[2].to_ne_bytes());
            }
        } else {
            for i in 0..scan_len {
                let (raw_x, raw_y) = if hdr.y_major {
                    (i, line_idx)
                } else {
                    (line_idx, i)
                };
                let x = if hdr.flip_x { w - 1 - raw_x } else { raw_x };
                let y = if hdr.flip_y { h - 1 - raw_y } else { raw_y };
                let mut rgb = rgbe_to_f32(r_plane[i], g_plane[i], b_plane[i], e_plane[i]);
                if is_xyze {
                    rgb = xyz_to_linear_srgb(rgb);
                }
                let off = (y * w + x) * 12;
                out[off..off + 4].copy_from_slice(&rgb[0].to_ne_bytes());
                out[off + 4..off + 8].copy_from_slice(&rgb[1].to_ne_bytes());
                out[off + 8..off + 12].copy_from_slice(&rgb[2].to_ne_bytes());
            }
        }
    }

    let caps = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: standard_order,
        max_bit_depth: 32,
        min_working_set_bytes: scratch_bytes,
        ..DecodeCapabilities::default()
    };
    DecodedImage::new(spec, caps, out)
}

fn read_hdr_scanline(
    cur: &mut SafeCursor<'_>,
    scan_len: usize,
    planes: &mut [u8],
) -> ImgResult<()> {
    let line_off = cur.stream_offset();
    let first = cur.read_array::<4>()?;

    if (8..=0x7FFF).contains(&scan_len) && first[0] == 2 && first[1] == 2 && (first[2] & 0x80) == 0
    {
        let declared = (usize::from(first[2]) << 8) | usize::from(first[3]);
        if declared != scan_len {
            return Err(ImgError::malformed_bounds(
                "Radiance HDR adaptive RLE scanline width mismatch",
                Some(line_off),
                scan_len as u64,
                declared as u64,
            ));
        }
        for ch in 0..4 {
            let plane = &mut planes[ch * scan_len..(ch + 1) * scan_len];
            let mut pos = 0usize;
            while pos < scan_len {
                let code_off = cur.stream_offset();
                let code = cur.read_u8()?;
                if code > 128 {
                    let run = usize::from(code - 128);
                    if pos + run > scan_len {
                        return Err(ImgError::malformed_bounds(
                            "Radiance HDR adaptive RLE run exceeds scanline",
                            Some(code_off),
                            scan_len as u64,
                            (pos + run) as u64,
                        ));
                    }
                    let val = cur.read_u8()?;
                    plane[pos..pos + run].fill(val);
                    pos += run;
                } else {
                    let run = usize::from(code);
                    if run == 0 {
                        return Err(ImgError::malformed(
                            "Radiance HDR adaptive RLE literal count is zero",
                            Some(code_off),
                        ));
                    }
                    if pos + run > scan_len {
                        return Err(ImgError::malformed_bounds(
                            "Radiance HDR adaptive RLE literal exceeds scanline",
                            Some(code_off),
                            scan_len as u64,
                            (pos + run) as u64,
                        ));
                    }
                    let raw = cur.read_bytes(run)?;
                    plane[pos..pos + run].copy_from_slice(raw);
                    pos += run;
                }
            }
        }
        return Ok(());
    }

    // Flat or legacy (old) RLE scanline.
    let (r_plane, rest) = planes.split_at_mut(scan_len);
    let (g_plane, rest) = rest.split_at_mut(scan_len);
    let (b_plane, e_plane) = rest.split_at_mut(scan_len);

    let mut pos = 0usize;
    let mut rshift = 0u32;
    let mut pending = Some((first, line_off));
    while pos < scan_len {
        let (px, px_off) = match pending.take() {
            Some(p) => p,
            None => {
                let off = cur.stream_offset();
                (cur.read_array::<4>()?, off)
            }
        };
        if px[0] == 1 && px[1] == 1 && px[2] == 1 {
            if pos == 0 {
                return Err(ImgError::malformed(
                    "Radiance HDR legacy RLE repeat at start of scanline",
                    Some(px_off),
                ));
            }
            if rshift >= 24 {
                return Err(ImgError::malformed(
                    "Radiance HDR legacy RLE shift overflow",
                    Some(px_off),
                ));
            }
            let count = usize::from(px[3]).checked_shl(rshift).ok_or_else(|| {
                ImgError::overflow(
                    "hdr_old_rle_count",
                    Some(u64::from(px[3])),
                    Some(u64::from(rshift)),
                )
            })?;
            if pos.checked_add(count).is_none_or(|end| end > scan_len) {
                return Err(ImgError::malformed_bounds(
                    "Radiance HDR legacy RLE repeat exceeds scanline",
                    Some(px_off),
                    scan_len as u64,
                    (pos as u64).saturating_add(count as u64),
                ));
            }
            let prev = pos - 1;
            let (pr, pg, pb, pe) = (r_plane[prev], g_plane[prev], b_plane[prev], e_plane[prev]);
            r_plane[pos..pos + count].fill(pr);
            g_plane[pos..pos + count].fill(pg);
            b_plane[pos..pos + count].fill(pb);
            e_plane[pos..pos + count].fill(pe);
            pos += count;
            rshift += 8;
        } else {
            r_plane[pos] = px[0];
            g_plane[pos] = px[1];
            b_plane[pos] = px[2];
            e_plane[pos] = px[3];
            pos += 1;
            rshift = 0;
        }
    }
    Ok(())
}

/// Encode an interleaved `F32` `Rgb` or `Rgba` image (alpha dropped) as Radiance HDR
/// (`#?RADIANCE`, `FORMAT=32-bit_rle_rgbe`, `-Y H +X W`, adaptive RLE for widths `8..=32767`).
pub fn encode_hdr(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "HDR encoder requires non-zero dimensions",
            None,
        ));
    }
    if spec.format.is_planar || spec.format.sample_type != SampleType::F32 {
        return Err(ImgError::unsupported(
            format!(
                "HDR encoder requires interleaved F32 pixels, got {:?} (planar={})",
                spec.format.sample_type, spec.format.is_planar
            ),
            None,
        ));
    }
    let ch = match spec.format.layout {
        ChannelLayout::Rgb => 3usize,
        ChannelLayout::Rgba => 4usize,
        other => {
            return Err(ImgError::unsupported(
                format!("HDR encoder requires Rgb or Rgba layout, got {other:?}"),
                None,
            ));
        }
    };
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "HDR encoder input byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }

    let w = spec.width as usize;
    let h = spec.height as usize;
    let px_bytes = ch * 4;
    let header = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n");
    let mut out = Vec::with_capacity(header.len() + w.saturating_mul(h).saturating_mul(4));
    out.extend_from_slice(header.as_bytes());

    let use_rle = (8..=0x7FFF).contains(&w);
    let mut planes = if use_rle {
        vec![0u8; w * 4]
    } else {
        Vec::new()
    };

    for y in 0..h {
        let row = &data[y * w * px_bytes..(y + 1) * w * px_bytes];
        if !use_rle {
            for px in row.chunks_exact(px_bytes) {
                let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
                let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
                let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
                out.extend_from_slice(&f32_to_rgbe(r, g, b));
            }
            continue;
        }
        {
            let (rp, rest) = planes.split_at_mut(w);
            let (gp, rest) = rest.split_at_mut(w);
            let (bp, ep) = rest.split_at_mut(w);
            for (x, px) in row.chunks_exact(px_bytes).enumerate() {
                let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
                let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
                let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
                let rgbe = f32_to_rgbe(r, g, b);
                rp[x] = rgbe[0];
                gp[x] = rgbe[1];
                bp[x] = rgbe[2];
                ep[x] = rgbe[3];
            }
        }
        out.extend_from_slice(&[2, 2, (w >> 8) as u8, (w & 0xFF) as u8]);
        for c in 0..4 {
            encode_rle_channel(&planes[c * w..(c + 1) * w], &mut out);
        }
    }
    Ok(out)
}

fn encode_rle_channel(plane: &[u8], out: &mut Vec<u8>) {
    const MIN_RUN: usize = 4;
    let len = plane.len();
    let mut cur = 0usize;
    while cur < len {
        let mut beg_run = cur;
        let mut run_count = 0usize;
        let mut old_run_count = 0usize;
        while beg_run < len {
            beg_run += run_count;
            old_run_count = run_count;
            run_count = 1;
            while beg_run + run_count < len
                && run_count < 127
                && plane[beg_run] == plane[beg_run + run_count]
            {
                run_count += 1;
            }
            if run_count >= MIN_RUN {
                break;
            }
        }
        if old_run_count > 1 && old_run_count == beg_run - cur {
            out.push((128 + old_run_count) as u8);
            out.push(plane[cur]);
            cur = beg_run;
        }
        while cur < beg_run {
            let nonrun = (beg_run - cur).min(128);
            out.push(nonrun as u8);
            out.extend_from_slice(&plane[cur..cur + nonrun]);
            cur += nonrun;
        }
        if run_count >= MIN_RUN {
            out.push((128 + run_count) as u8);
            out.push(plane[beg_run]);
            cur += run_count;
        }
    }
}
