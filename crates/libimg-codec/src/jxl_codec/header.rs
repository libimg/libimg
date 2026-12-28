//! ISO/IEC 18181-2 container demuxing/muxing and ISO/IEC 18181-1 codestream
//! headers (`SizeHeader`, `ImageMetadata`, `ColourEncoding`, `FrameHeader`, `TOC`,
//! and `LfChannelDequantization`).

use std::borrow::Cow;
use std::sync::Arc;

use libimg_core::{
    AlphaMode, Cicp, ColorInfo, ImgError, ImgResult, Orientation, Primaries, ResourceBudget,
    TransferFn,
};

use super::bits::{BitReader, try_alloc_cap, try_alloc_filled};
use super::entropy::read_permutation;

/// Two-byte bare JPEG XL codestream signature (ISO/IEC 18181-1 §A.1).
pub const JXL_CODESTREAM_MAGIC: [u8; 2] = [0xFF, 0x0A];

/// Twelve-byte ISO BMFF JPEG XL container signature box (ISO/IEC 18181-2 §A.2.1).
pub const JXL_CONTAINER_MAGIC: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];

/// Maximum extra channels accepted before rejecting as unsupported/malformed.
const MAX_EXTRA_CHANNELS: usize = 64;

/// Maximum TOC entries accepted (guards against pathological group counts).
const MAX_TOC_ENTRIES: usize = 65_536;

/// Demuxed JPEG XL container payload.
pub(super) struct JxlContainer<'a> {
    pub(super) codestream: Cow<'a, [u8]>,
    pub(super) exif: Option<Arc<[u8]>>,
    pub(super) icc: Option<Arc<[u8]>>,
}

/// Extract the codestream (and optional `Exif` / `colr` ICC metadata) from either
/// a bare `0xFF 0x0A` codestream or an ISO/IEC 18181-2 `JXL ` container.
pub(super) fn parse_container<'a>(
    src: &'a [u8],
    budget: &ResourceBudget,
) -> ImgResult<JxlContainer<'a>> {
    budget.check_bytes_read(src.len() as u64)?;
    if src.starts_with(&JXL_CODESTREAM_MAGIC) {
        return Ok(JxlContainer {
            codestream: Cow::Borrowed(src),
            exif: None,
            icc: None,
        });
    }
    if !src.starts_with(&JXL_CONTAINER_MAGIC) {
        return Err(ImgError::malformed("invalid JPEG XL signature", Some(0)));
    }

    let mut pos = JXL_CONTAINER_MAGIC.len();
    let mut saw_ftyp = false;
    let mut jxlc: Option<&'a [u8]> = None;
    let mut jxlp_parts: Vec<&'a [u8]> = Vec::new();
    let mut jxlp_total = 0usize;
    let mut jxlp_next_idx = 0u32;
    let mut jxlp_done = false;
    let mut exif: Option<Arc<[u8]>> = None;
    let mut icc: Option<Arc<[u8]>> = None;
    let mut meta_bytes = 0u64;

    while pos < src.len() {
        let box_off = pos as u64;
        if src.len() - pos < 8 {
            return Err(ImgError::malformed(
                "truncated JXL container box header",
                Some(box_off),
            ));
        }
        let size32 = u32::from_be_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
        let btype = [src[pos + 4], src[pos + 5], src[pos + 6], src[pos + 7]];
        let (hdr_len, box_end) = if size32 == 0 {
            (8usize, src.len())
        } else if size32 == 1 {
            if src.len() - pos < 16 {
                return Err(ImgError::malformed(
                    "truncated JXL extended box size",
                    Some(box_off),
                ));
            }
            let size64 = u64::from_be_bytes([
                src[pos + 8],
                src[pos + 9],
                src[pos + 10],
                src[pos + 11],
                src[pos + 12],
                src[pos + 13],
                src[pos + 14],
                src[pos + 15],
            ]);
            if size64 < 16 || size64 > (src.len() - pos) as u64 {
                return Err(ImgError::malformed(
                    "invalid JXL extended box size",
                    Some(box_off),
                ));
            }
            (16usize, pos + size64 as usize)
        } else {
            let sz = size32 as usize;
            if sz < 8 || sz > src.len() - pos {
                return Err(ImgError::malformed(
                    "invalid JXL container box size",
                    Some(box_off),
                ));
            }
            (8usize, pos + sz)
        };

        let payload = &src[pos + hdr_len..box_end];
        budget.check_chunk_bytes(payload.len() as u64)?;
        pos = box_end;

        if !saw_ftyp {
            if &btype != b"ftyp" || payload.len() < 8 || &payload[..4] != b"jxl " {
                return Err(ImgError::malformed(
                    "JXL container missing ftyp 'jxl ' box",
                    Some(box_off),
                ));
            }
            saw_ftyp = true;
            continue;
        }

        match &btype {
            b"jxlc" => {
                if jxlc.is_some() || !jxlp_parts.is_empty() {
                    return Err(ImgError::malformed(
                        "duplicate or conflicting jxlc box in JXL container",
                        Some(box_off),
                    ));
                }
                jxlc = Some(payload);
            }
            b"jxlp" => {
                if jxlc.is_some() || jxlp_done {
                    return Err(ImgError::malformed(
                        "unexpected jxlp box in JXL container",
                        Some(box_off),
                    ));
                }
                if payload.len() < 4 {
                    return Err(ImgError::malformed(
                        "truncated jxlp box index",
                        Some(box_off),
                    ));
                }
                let raw_idx = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                let is_last = (raw_idx & 0x8000_0000) != 0;
                let idx = raw_idx & 0x7FFF_FFFF;
                if idx != jxlp_next_idx {
                    return Err(ImgError::malformed(
                        "out-of-order jxlp partial codestream index",
                        Some(box_off),
                    ));
                }
                let part = &payload[4..];
                jxlp_total = jxlp_total
                    .checked_add(part.len())
                    .ok_or_else(|| ImgError::overflow("jxlp_total", None, None))?;
                budget.check_alloc_bytes(jxlp_total as u64)?;
                jxlp_parts.push(part);
                jxlp_next_idx += 1;
                if is_last {
                    jxlp_done = true;
                }
            }
            b"Exif" => {
                if payload.len() < 4 {
                    return Err(ImgError::malformed("truncated JXL Exif box", Some(box_off)));
                }
                let tiff_off =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                let body = &payload[4..];
                if tiff_off > body.len() {
                    return Err(ImgError::malformed(
                        "JXL Exif box TIFF header offset out of bounds",
                        Some(box_off),
                    ));
                }
                let tiff = &body[tiff_off..];
                meta_bytes = meta_bytes.saturating_add(tiff.len() as u64);
                budget.check_metadata_bytes(meta_bytes)?;
                if exif.is_none() && !tiff.is_empty() {
                    exif = Some(Arc::from(tiff));
                }
            }
            b"xml " | b"jumb" => {
                meta_bytes = meta_bytes.saturating_add(payload.len() as u64);
                budget.check_metadata_bytes(meta_bytes)?;
            }
            b"colr" => {
                // Optional ICC profile box (`prof` / `rICC`) if present in container.
                if payload.len() >= 4 && (&payload[..4] == b"prof" || &payload[..4] == b"rICC") {
                    let prof = &payload[4..];
                    meta_bytes = meta_bytes.saturating_add(prof.len() as u64);
                    budget.check_metadata_bytes(meta_bytes)?;
                    if icc.is_none() && !prof.is_empty() {
                        icc = Some(Arc::from(prof));
                    }
                }
            }
            b"jxll" => {
                if payload.is_empty() {
                    return Err(ImgError::malformed("empty jxll box", Some(box_off)));
                }
            }
            b"brob" => {
                if payload.len() < 4 {
                    return Err(ImgError::malformed("truncated brob box", Some(box_off)));
                }
                meta_bytes = meta_bytes.saturating_add(payload.len() as u64);
                budget.check_metadata_bytes(meta_bytes)?;
            }
            _ => {}
        }
    }

    let codestream = if let Some(cs) = jxlc {
        Cow::Borrowed(cs)
    } else if !jxlp_parts.is_empty() {
        if !jxlp_done {
            return Err(ImgError::malformed(
                "incomplete jxlp sequence missing final-part flag",
                Some(src.len() as u64),
            ));
        }
        let mut buf = try_alloc_cap(jxlp_total, budget)?;
        for part in jxlp_parts {
            buf.extend_from_slice(part);
        }
        Cow::Owned(buf)
    } else {
        return Err(ImgError::malformed(
            "JXL container contains no jxlc or jxlp codestream box",
            Some(0),
        ));
    };

    if !codestream.starts_with(&JXL_CODESTREAM_MAGIC) {
        return Err(ImgError::malformed(
            "JXL container codestream missing 0xFF 0x0A signature",
            Some(0),
        ));
    }

    Ok(JxlContainer {
        codestream,
        exif,
        icc,
    })
}

/// Wrap a bare JPEG XL codestream and optional raw TIFF `Exif` payload in an
/// ISO/IEC 18181-2 container.
pub(super) fn wrap_container(codestream: &[u8], exif: Option<&[u8]>) -> Vec<u8> {
    let exif_len = exif.map_or(0, |e| 12 + e.len());
    let mut out = Vec::with_capacity(12 + 20 + 8 + codestream.len() + exif_len);
    out.extend_from_slice(&JXL_CONTAINER_MAGIC);
    // ftyp box: size=20, 'ftyp', major='jxl ', minor=0, compat='jxl '
    out.extend_from_slice(&20u32.to_be_bytes());
    out.extend_from_slice(b"ftypjxl \x00\x00\x00\x00jxl ");
    write_box(&mut out, b"jxlc", &[], codestream);
    if let Some(e) = exif {
        write_box(&mut out, b"Exif", &[0, 0, 0, 0], e);
    }
    out
}

fn write_box(out: &mut Vec<u8>, btype: &[u8; 4], prefix: &[u8], payload: &[u8]) {
    let total = 8u64 + prefix.len() as u64 + payload.len() as u64;
    if total <= u64::from(u32::MAX) {
        out.extend_from_slice(&(total as u32).to_be_bytes());
        out.extend_from_slice(btype);
    } else {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(btype);
        out.extend_from_slice(&(total + 8).to_be_bytes());
    }
    out.extend_from_slice(prefix);
    out.extend_from_slice(payload);
}

/// Extra channel descriptor (ISO/IEC 18181-1 §B.3.4).
#[derive(Debug, Clone, Copy)]
pub(super) struct ExtraChannelInfo {
    pub(super) is_alpha: bool,
    pub(super) alpha_associated: bool,
    pub(super) bits_per_sample: u32,
    pub(super) dim_shift: u32,
}

/// Parsed ISO/IEC 18181-1 codestream header.
#[derive(Debug, Clone)]
pub(super) struct CodestreamHeader {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) orientation: Orientation,
    pub(super) bits_per_sample: u32,
    pub(super) xyb_encoded: bool,
    pub(super) is_gray: bool,
    pub(super) have_preview: bool,
    pub(super) have_animation: bool,
    pub(super) color: ColorInfo,
    pub(super) extra_channels: Vec<ExtraChannelInfo>,
}

fn read_size_header(br: &mut BitReader<'_>, budget: &ResourceBudget) -> ImgResult<(u32, u32)> {
    let div8 = br.read_bool()?;
    let dist = [(1, 9), (1, 13), (1, 18), (1, 30)];
    let height = if div8 {
        (br.read_bits(5)? + 1) * 8
    } else {
        br.read_u32(dist)?
    };
    let ratio = br.read_bits(3)?;
    let width_u64 = match ratio {
        0 => u64::from(if div8 {
            (br.read_bits(5)? + 1) * 8
        } else {
            br.read_u32(dist)?
        }),
        1 => u64::from(height),
        2 => u64::from(height) * 12 / 10,
        3 => u64::from(height) * 4 / 3,
        4 => u64::from(height) * 3 / 2,
        5 => u64::from(height) * 16 / 9,
        6 => u64::from(height) * 5 / 4,
        7 => u64::from(height) * 2,
        _ => unreachable!(),
    };
    let width = u32::try_from(width_u64)
        .map_err(|_| ImgError::overflow("jxl_width", Some(width_u64), None))?;
    if width == 0 || height == 0 {
        return Err(ImgError::malformed("zero JXL image dimension", Some(0)));
    }
    budget.check_dimensions(width, height)?;
    Ok((width, height))
}

fn read_bit_depth(br: &mut BitReader<'_>) -> ImgResult<(u32, u32)> {
    let float_sample = br.read_bool()?;
    if float_sample {
        let bps = br.read_u32([(32, 0), (16, 0), (24, 0), (1, 6)])?;
        let exp = 1 + br.read_bits(4)?;
        Ok((bps, exp))
    } else {
        let bps = br.read_u32([(8, 0), (10, 0), (12, 0), (1, 6)])?;
        Ok((bps, 0))
    }
}

fn skip_extensions(br: &mut BitReader<'_>) -> ImgResult<()> {
    let mask = br.read_u64()?;
    if mask == 0 {
        return Ok(());
    }
    let count = mask.count_ones();
    let mut total = 0u64;
    for _ in 0..count {
        let sz = br.read_u64()?;
        total = total
            .checked_add(sz)
            .ok_or_else(|| ImgError::overflow("jxl_extension_bits", None, None))?;
    }
    br.skip_bits(total)
}

fn read_custom_xy(br: &mut BitReader<'_>) -> ImgResult<()> {
    let dist = [(0, 19), (524_288, 19), (1_048_576, 20), (2_097_152, 21)];
    let _x = br.read_u32(dist)?;
    let _y = br.read_u32(dist)?;
    Ok(())
}

fn read_colour_encoding(br: &mut BitReader<'_>) -> ImgResult<(bool, bool, ColorInfo)> {
    if br.read_bool()? {
        return Ok((false, false, ColorInfo::srgb()));
    }
    let want_icc = br.read_bool()?;
    let colour_space = br.read_enum()?; // 0=RGB, 1=Grey, 2=XYB, 3=Unknown
    if colour_space > 3 {
        return Err(ImgError::malformed(
            "invalid JXL ColourSpace enum",
            Some(br.byte_offset() as u64),
        ));
    }
    let is_gray = colour_space == 1;
    if want_icc {
        let color = ColorInfo {
            primaries: Primaries::Unspecified,
            transfer: TransferFn::Unspecified,
            alpha: AlphaMode::Straight,
            cicp: None,
            icc_profile: None,
        };
        return Ok((true, is_gray, color));
    }

    let mut white_point = 1u32; // D65
    let mut prim_enum = 1u32; // sRGB
    if colour_space != 2 {
        white_point = br.read_enum()?;
        if white_point == 2 {
            read_custom_xy(br)?;
        }
        if colour_space != 1 {
            prim_enum = br.read_enum()?;
            if prim_enum == 2 {
                read_custom_xy(br)?;
                read_custom_xy(br)?;
                read_custom_xy(br)?;
            }
        }
    }

    let have_gamma = br.read_bool()?;
    let (transfer, tf_cicp) = if have_gamma {
        let gamma = br.read_bits(24)?;
        if gamma == 0 {
            return Err(ImgError::malformed(
                "zero JXL gamma",
                Some(br.byte_offset() as u64),
            ));
        }
        // ISO/IEC 18181-1 stores 1e7 / gamma (e.g. 4545455 ≈ 1/2.2, 10000000 = linear).
        let tf = if gamma == 10_000_000 {
            TransferFn::Linear
        } else if (4_540_000..=4_550_000).contains(&gamma) {
            TransferFn::Gamma22
        } else if (4_160_000..=4_175_000).contains(&gamma) {
            TransferFn::Gamma24
        } else {
            TransferFn::Unspecified
        };
        (tf, 2u8)
    } else {
        let tf_e = br.read_enum()?;
        match tf_e {
            1 => (TransferFn::Custom(1), 1),
            2 => (TransferFn::Unspecified, 2),
            8 => (TransferFn::Linear, 8),
            13 => (TransferFn::Srgb, 13),
            16 => (TransferFn::Pq, 16),
            17 => (TransferFn::Custom(17), 17),
            18 => (TransferFn::Hlg, 18),
            _ => {
                return Err(ImgError::malformed(
                    "invalid JXL TransferFunction enum",
                    Some(br.byte_offset() as u64),
                ));
            }
        }
    };

    let _rendering_intent = br.read_enum()?;

    let (primaries, pr_cicp) = if colour_space == 2 {
        (Primaries::Unspecified, 2u8)
    } else {
        match (prim_enum, white_point) {
            (1, 1) => (Primaries::Srgb, 1),
            (9, 1) => (Primaries::Rec2020, 9),
            (11, 1) => (Primaries::DisplayP3, 12),
            (11, 11) => (Primaries::Custom(11), 11),
            (1, _) => (Primaries::Srgb, 2),
            (9, _) => (Primaries::Rec2020, 2),
            (11, _) => (Primaries::DisplayP3, 2),
            _ => (Primaries::Unspecified, 2),
        }
    };

    let cicp = if pr_cicp != 2 || tf_cicp != 2 {
        Some(Cicp {
            color_primaries: pr_cicp,
            transfer_characteristics: tf_cicp,
            matrix_coefficients: 0,
            full_range: true,
        })
    } else {
        None
    };

    Ok((
        false,
        is_gray,
        ColorInfo {
            primaries,
            transfer,
            alpha: AlphaMode::Straight,
            cicp,
            icc_profile: None,
        },
    ))
}

fn read_extra_channel(br: &mut BitReader<'_>) -> ImgResult<ExtraChannelInfo> {
    if br.read_bool()? {
        return Ok(ExtraChannelInfo {
            is_alpha: true,
            alpha_associated: false,
            bits_per_sample: 8,
            dim_shift: 0,
        });
    }
    let ec_type = br.read_enum()?;
    let (bps, exp) = read_bit_depth(br)?;
    if exp != 0 {
        return Err(ImgError::unsupported(
            "floating-point JXL extra channels are not supported",
            Some(br.byte_offset() as u64),
        ));
    }
    let dim_shift = br.read_u32([(0, 0), (3, 0), (4, 0), (1, 3)])?;
    let name_len = br.read_u32([(0, 0), (0, 4), (16, 5), (48, 10)])?;
    br.skip_bits(u64::from(name_len) * 8)?;
    let mut alpha_associated = false;
    if ec_type == 0 {
        alpha_associated = br.read_bool()?;
    } else if ec_type == 2 {
        // SpotColor: 4 F16 values.
        for _ in 0..4 {
            let _ = br.read_f16_bits()?;
        }
    } else if ec_type == 4 {
        // CFA channel index.
        let _ = br.read_u32([(1, 0), (0, 2), (3, 4), (19, 8)])?;
    }
    Ok(ExtraChannelInfo {
        is_alpha: ec_type == 0,
        alpha_associated,
        bits_per_sample: bps,
        dim_shift,
    })
}

fn skip_transform_data(br: &mut BitReader<'_>, xyb_encoded: bool) -> ImgResult<()> {
    if br.read_bool()? {
        return Ok(());
    }
    if xyb_encoded && !br.read_bool()? {
        // OpsinInverseMatrix: 9 + 3 + 3 + 1 = 16 F16 values.
        for _ in 0..16 {
            let _ = br.read_f16_bits()?;
        }
    }
    let cw_mask = br.read_bits(3)?;
    if (cw_mask & 1) != 0 {
        for _ in 0..15 {
            let _ = br.read_f16_bits()?;
        }
    }
    if (cw_mask & 2) != 0 {
        for _ in 0..55 {
            let _ = br.read_f16_bits()?;
        }
    }
    if (cw_mask & 4) != 0 {
        for _ in 0..210 {
            let _ = br.read_f16_bits()?;
        }
    }
    Ok(())
}

/// Enforce the metadata budget cap on an embedded ISO/IEC 18181-1 §B.3.7 ICC
/// profile stream (`want_icc`) and fail closed cleanly with `UnsupportedFeature`.
fn read_embedded_icc(br: &mut BitReader<'_>, budget: &ResourceBudget) -> ImgResult<Arc<[u8]>> {
    let enc_size = br.read_u64()?;
    budget.check_metadata_bytes(enc_size)?;
    Err(ImgError::unsupported(
        "embedded JXL entropy-coded ICC profile (want_icc) is not supported by the native decoder; configure libimg-plugin-jxl if needed",
        Some(br.byte_offset() as u64),
    ))
}

/// Parse the ISO/IEC 18181-1 codestream header, leaving `br` byte-aligned at the first frame.
pub(super) fn read_codestream_header(
    br: &mut BitReader<'_>,
    budget: &ResourceBudget,
) -> ImgResult<CodestreamHeader> {
    let sig = br.read_bits(16)?;
    if sig != 0x0AFF {
        return Err(ImgError::malformed(
            "invalid JXL codestream signature",
            Some(0),
        ));
    }
    let (width, height) = read_size_header(br, budget)?;

    let mut orientation = Orientation::Normal;
    let mut have_preview = false;
    let mut have_animation = false;
    let mut bits_per_sample = 8u32;
    let mut xyb_encoded = true;
    let mut want_icc = false;
    let mut is_gray = false;
    let mut color = ColorInfo::srgb();
    let mut extra_channels = Vec::new();

    if !br.read_bool()? {
        let extra_fields = br.read_bool()?;
        if extra_fields {
            let ori = br.read_bits(3)? as u16 + 1;
            orientation = Orientation::from_exif(ori).unwrap_or(Orientation::Normal);
            if br.read_bool()? {
                // intrinsic_size (not budget-checked against output raster, only parsed)
                let div8 = br.read_bool()?;
                let dist = [(1, 9), (1, 13), (1, 18), (1, 30)];
                let _ = if div8 {
                    br.read_bits(5)?
                } else {
                    br.read_u32(dist)?
                };
                if br.read_bits(3)? == 0 {
                    let _ = if div8 {
                        br.read_bits(5)?
                    } else {
                        br.read_u32(dist)?
                    };
                }
            }
            have_preview = br.read_bool()?;
            if have_preview {
                let div8 = br.read_bool()?;
                let pdist = [(16, 0), (32, 0), (1, 5), (33, 9)];
                let _ = if div8 {
                    br.read_u32(pdist)?
                } else {
                    br.read_u32([(1, 6), (65, 8), (321, 10), (1345, 12)])?
                };
                if br.read_bits(3)? == 0 {
                    let _ = if div8 {
                        br.read_u32(pdist)?
                    } else {
                        br.read_u32([(1, 6), (65, 8), (321, 10), (1345, 12)])?
                    };
                }
            }
            have_animation = br.read_bool()?;
            if have_animation {
                let _tps_num = br.read_u32([(100, 0), (1000, 0), (1, 10), (1, 30)])?;
                let _tps_den = br.read_u32([(1, 0), (1001, 0), (1, 8), (1, 10)])?;
                let _num_loops = br.read_u32([(0, 0), (0, 3), (0, 16), (0, 32)])?;
                let _have_timecodes = br.read_bool()?;
            }
        }

        let (bps, exp) = read_bit_depth(br)?;
        if exp != 0 {
            return Err(ImgError::unsupported(
                "floating-point JXL codestreams are not supported",
                Some(br.byte_offset() as u64),
            ));
        }
        bits_per_sample = bps;
        let _modular_16bit_buffers = br.read_bool()?;

        let num_extra = br.read_u32([(0, 0), (1, 0), (2, 4), (1, 12)])? as usize;
        if num_extra > MAX_EXTRA_CHANNELS {
            return Err(ImgError::unsupported(
                format!("JXL codestream has {num_extra} extra channels (max {MAX_EXTRA_CHANNELS})"),
                Some(br.byte_offset() as u64),
            ));
        }
        extra_channels.reserve(num_extra);
        for _ in 0..num_extra {
            extra_channels.push(read_extra_channel(br)?);
        }

        xyb_encoded = br.read_bool()?;
        let (wi, ig, ci) = read_colour_encoding(br)?;
        want_icc = wi;
        is_gray = ig;
        color = ci;

        // ToneMapping (ISO/IEC 18181-1 §B.3.6), present when extra_fields is set.
        if extra_fields && !br.read_bool()? {
            let _intensity_target = br.read_f16_bits()?;
            let _min_nits = br.read_f16_bits()?;
            let _relative_to_max_display = br.read_bool()?;
            let _linear_below = br.read_f16_bits()?;
        }
        skip_extensions(br)?;
    }

    skip_transform_data(br, xyb_encoded)?;

    if want_icc {
        color.icc_profile = Some(read_embedded_icc(br, budget)?);
    }

    br.zero_pad_to_byte()?;

    Ok(CodestreamHeader {
        width,
        height,
        orientation,
        bits_per_sample,
        xyb_encoded,
        is_gray,
        have_preview,
        have_animation,
        color,
        extra_channels,
    })
}

/// Parsed ISO/IEC 18181-1 §F.2 `FrameHeader` (for Modular still frames).
#[derive(Debug, Clone)]
pub(super) struct FrameHeader {
    pub(super) group_dim: u32,
    pub(super) lf_group_dim: u32,
    pub(super) num_groups_x: u32,
    pub(super) num_groups_y: u32,
    pub(super) num_groups: usize,
    pub(super) num_lf_groups_x: u32,
    pub(super) num_lf_groups: usize,
    pub(super) num_passes: usize,
    pub(super) max_shift: Vec<u32>,
    pub(super) min_shift: Vec<u32>,
}

fn read_blending_info(
    br: &mut BitReader<'_>,
    num_extra: usize,
    full_frame: bool,
) -> ImgResult<u32> {
    let mode = br.read_u32([(0, 0), (1, 0), (2, 0), (3, 2)])?;
    if num_extra > 0 && (mode == 3 || mode == 4) {
        let _alpha_ch = br.read_u32([(0, 0), (1, 0), (2, 0), (3, 3)])?;
    }
    if num_extra > 0 && (mode == 3 || mode == 4 || mode == 2) {
        let _clamp = br.read_bool()?;
    }
    if mode != 0 || !full_frame {
        let _source = br.read_bits(2)?;
    }
    Ok(mode)
}

/// Parse a `FrameHeader` and reject unsupported frame encodings (e.g. VarDCT)
/// cleanly with `ImgError::UnsupportedFeature`.
pub(super) fn read_frame_header(
    br: &mut BitReader<'_>,
    hdr: &CodestreamHeader,
    budget: &ResourceBudget,
) -> ImgResult<FrameHeader> {
    if hdr.have_animation {
        return Err(ImgError::unsupported(
            "animated JXL codestreams are not supported",
            Some(br.byte_offset() as u64),
        ));
    }
    if hdr.have_preview {
        return Err(ImgError::unsupported(
            "JXL codestreams with embedded preview frames are not supported",
            Some(br.byte_offset() as u64),
        ));
    }
    if br.read_bool()? {
        // all_default implies encoding = VarDCT (0).
        return Err(ImgError::unsupported(
            "JXL VarDCT frames are not supported by the native Modular decoder; configure libimg-plugin-jxl for VarDCT",
            Some(br.byte_offset() as u64),
        ));
    }
    let frame_type = br.read_bits(2)?;
    if frame_type != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported JXL frame_type {frame_type} (only RegularFrame supported)"),
            Some(br.byte_offset() as u64),
        ));
    }
    let encoding = br.read_bits(1)?;
    if encoding == 0 {
        return Err(ImgError::unsupported(
            "JXL VarDCT frames are not supported by the native Modular decoder; configure libimg-plugin-jxl for VarDCT",
            Some(br.byte_offset() as u64),
        ));
    }
    let flags = br.read_u64()?;
    if flags != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported JXL frame flags 0x{flags:x} (noise/patches/splines/lf_frame)"),
            Some(br.byte_offset() as u64),
        ));
    }
    if hdr.xyb_encoded {
        return Err(ImgError::unsupported(
            "XYB-encoded JXL Modular frames are not supported",
            Some(br.byte_offset() as u64),
        ));
    }
    let do_ycbcr = br.read_bool()?;
    if do_ycbcr {
        return Err(ImgError::unsupported(
            "YCbCr JXL Modular frames are not supported",
            Some(br.byte_offset() as u64),
        ));
    }
    let upsampling = br.read_u32([(1, 0), (2, 0), (4, 0), (8, 0)])?;
    let mut ec_upsampling = Vec::with_capacity(hdr.extra_channels.len());
    for _ in 0..hdr.extra_channels.len() {
        ec_upsampling.push(br.read_u32([(1, 0), (2, 0), (4, 0), (8, 0)])?);
    }
    if upsampling != 1 || ec_upsampling.iter().any(|&u| u != 1) {
        return Err(ImgError::unsupported(
            "upsampled JXL Modular frames are not supported",
            Some(br.byte_offset() as u64),
        ));
    }

    let group_size_shift = br.read_bits(2)?;
    let num_passes = br.read_u32([(1, 0), (2, 0), (3, 0), (4, 3)])? as usize;
    budget.check_scans(num_passes as u32)?;
    let mut shift = vec![0u32; num_passes];
    let mut downsample = Vec::new();
    let mut last_pass = Vec::new();
    if num_passes != 1 {
        let num_ds = br.read_u32([(0, 0), (1, 0), (2, 0), (3, 1)])? as usize;
        if num_ds >= num_passes {
            return Err(ImgError::malformed(
                "invalid JXL Passes.num_ds",
                Some(br.byte_offset() as u64),
            ));
        }
        for s in &mut shift[..num_passes - 1] {
            *s = br.read_bits(2)?;
        }
        for _ in 0..num_ds {
            downsample.push(br.read_u32([(1, 0), (2, 0), (4, 0), (8, 0)])?);
        }
        for _ in 0..num_ds {
            last_pass.push(br.read_u32([(0, 0), (1, 0), (2, 0), (0, 3)])?);
        }
    }
    // ISO/IEC 18181-1 §F.4.3 / §I.4 pass shift ranges for Modular PassGroups.
    let mut max_shift = vec![0u32; num_passes];
    let mut min_shift = vec![0u32; num_passes];
    let mut prev_max = 2u32;
    for p in 0..num_passes {
        max_shift[p] = prev_max;
        min_shift[p] = shift[p];
        if shift[p] > prev_max + 1 {
            return Err(ImgError::malformed(
                "invalid JXL pass shift order",
                Some(br.byte_offset() as u64),
            ));
        }
        prev_max = shift[p].saturating_sub(1);
    }
    let _ = (downsample, last_pass);

    let have_crop = br.read_bool()?;
    if have_crop {
        return Err(ImgError::unsupported(
            "cropped JXL frames are not supported",
            Some(br.byte_offset() as u64),
        ));
    }
    let _blend = read_blending_info(br, hdr.extra_channels.len(), true)?;
    for _ in 0..hdr.extra_channels.len() {
        let _ = read_blending_info(br, hdr.extra_channels.len(), true)?;
    }
    let is_last = br.read_bool()?;
    if !is_last {
        return Err(ImgError::unsupported(
            "multi-frame composited JXL codestreams are not supported",
            Some(br.byte_offset() as u64),
        ));
    }
    let name_len = br.read_u32([(0, 0), (0, 4), (16, 5), (48, 10)])?;
    br.skip_bits(u64::from(name_len) * 8)?;

    // RestorationFilter (ISO/IEC 18181-1 §F.2.5)
    let (gab, epf_iters) = if br.read_bool()? {
        (true, 2u32)
    } else {
        let gab = br.read_bool()?;
        if gab && br.read_bool()? {
            for _ in 0..6 {
                let _ = br.read_f16_bits()?;
            }
        }
        let epf_iters = br.read_bits(2)?;
        if epf_iters > 0 {
            if !br.read_bool()? {
                for _ in 0..8 {
                    let _ = br.read_f16_bits()?;
                }
            }
            if br.read_bool()? {
                for _ in 0..7 {
                    let _ = br.read_f16_bits()?;
                }
            }
            if br.read_bool()? {
                let _ = br.read_f16_bits()?;
                let _ = br.read_f16_bits()?;
                let _ = br.read_f16_bits()?;
                let _ = br.read_f16_bits()?;
                let _ = br.read_bits(16)?;
            }
            // Modular frame: epf_sigma_for_modular
            let _ = br.read_f16_bits()?;
        }
        skip_extensions(br)?;
        (gab, epf_iters)
    };
    if gab || epf_iters != 0 {
        return Err(ImgError::unsupported(
            "JXL Modular frames with Gaborish or EPF restoration filters are not supported",
            Some(br.byte_offset() as u64),
        ));
    }

    skip_extensions(br)?;

    let group_dim = 128u32 << group_size_shift;
    let lf_group_dim = group_dim * 8;
    let num_groups_x = hdr.width.div_ceil(group_dim);
    let num_groups_y = hdr.height.div_ceil(group_dim);
    let num_groups = (num_groups_x as usize)
        .checked_mul(num_groups_y as usize)
        .ok_or_else(|| ImgError::overflow("jxl_num_groups", None, None))?;
    let num_lf_groups_x = hdr.width.div_ceil(lf_group_dim);
    let num_lf_groups_y = hdr.height.div_ceil(lf_group_dim);
    let num_lf_groups = (num_lf_groups_x as usize)
        .checked_mul(num_lf_groups_y as usize)
        .ok_or_else(|| ImgError::overflow("jxl_num_lf_groups", None, None))?;

    Ok(FrameHeader {
        group_dim,
        lf_group_dim,
        num_groups_x,
        num_groups_y,
        num_groups,
        num_lf_groups_x,
        num_lf_groups,
        num_passes,
        max_shift,
        min_shift,
    })
}

/// Parse the ISO/IEC 18181-1 §F.3 frame TOC and return byte slices indexed in
/// canonical section order (`[single]` when `num_groups == 1 && num_passes == 1`,
/// otherwise `LFGlobal`, `LFGroup[0..N]`, `HFGlobal`, `PassGroup[p * G + g]`).
pub(super) fn read_toc<'a>(
    br: &mut BitReader<'a>,
    fh: &FrameHeader,
    budget: &ResourceBudget,
) -> ImgResult<Vec<&'a [u8]>> {
    let num_toc = if fh.num_groups == 1 && fh.num_passes == 1 {
        1usize
    } else {
        1usize
            .checked_add(fh.num_lf_groups)
            .and_then(|v| v.checked_add(1))
            .and_then(|v| v.checked_add(fh.num_groups.checked_mul(fh.num_passes)?))
            .ok_or_else(|| ImgError::overflow("jxl_num_toc", None, None))?
    };
    if num_toc > MAX_TOC_ENTRIES {
        return Err(ImgError::unsupported(
            format!("JXL frame has {num_toc} TOC entries (max {MAX_TOC_ENTRIES})"),
            Some(br.byte_offset() as u64),
        ));
    }

    let perm = if num_toc > 1 && br.read_bool()? {
        Some(read_permutation(br, num_toc, 0, budget)?)
    } else {
        None
    };
    br.zero_pad_to_byte()?;

    let dist = [(0, 10), (1024, 14), (17_408, 22), (4_211_712, 30)];
    let mut lengths = try_alloc_filled(num_toc, 0usize, budget)?;
    for slot in &mut lengths {
        *slot = br.read_u32(dist)? as usize;
    }
    br.zero_pad_to_byte()?;

    let body = br.remaining_aligned_bytes();
    let mut sections: Vec<&'a [u8]> = try_alloc_filled(num_toc, &[][..], budget)?;
    let mut off = 0usize;
    for (i, &len) in lengths.iter().enumerate() {
        let end = off
            .checked_add(len)
            .ok_or_else(|| ImgError::overflow("jxl_toc_offset", None, None))?;
        if end > body.len() {
            return Err(ImgError::malformed(
                "truncated JXL frame section referenced by TOC",
                Some((br.byte_offset() + off) as u64),
            ));
        }
        let dst = match &perm {
            Some(p) => p[i],
            None => i,
        };
        sections[dst] = &body[off..end];
        off = end;
    }
    Ok(sections)
}

/// Skip `LfChannelDequantization` at the start of `LFGlobal` (ISO/IEC 18181-1 §F.4.1).
pub(super) fn skip_lf_dequant(br: &mut BitReader<'_>) -> ImgResult<()> {
    if !br.read_bool()? {
        let _ = br.read_f16_bits()?;
        let _ = br.read_f16_bits()?;
        let _ = br.read_f16_bits()?;
    }
    Ok(())
}
