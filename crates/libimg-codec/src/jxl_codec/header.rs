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
use super::icc::read_icc;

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

/// Parsed ISO/IEC 18181-2 `jhgm` (version 0) HDR gain-map box payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct JhgmBox<'a> {
    pub(crate) iso_21496: &'a [u8],
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) color_encoding: &'a [u8],
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) alt_icc: &'a [u8],
    pub(crate) codestream: &'a [u8],
}

/// Parse and validate a JPEG XL `jhgm` (version 0) HDR gain-map box payload.
///
/// Layout (big-endian):
/// `version: u8 (0) | metadata_len: u16 | iso_21496_metadata |
///  color_encoding_len: u8 | color_encoding | alt_icc_len: u32 | alt_icc |
///  gain_map_codestream (0xFF 0x0A ...)`.
pub(crate) fn parse_jhgm_box<'a>(
    payload: &'a [u8],
    box_off: u64,
    prior_meta_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<(JhgmBox<'a>, u64)> {
    if payload.is_empty() {
        return Err(ImgError::malformed("empty JXL jhgm box", Some(box_off)));
    }
    let version = payload[0];
    if version != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported JXL jhgm box version {version}"),
            Some(box_off),
        ));
    }
    if payload.len() < 3 {
        return Err(ImgError::malformed_bounds(
            "truncated JXL jhgm metadata length",
            Some(box_off),
            3,
            payload.len() as u64,
        ));
    }
    let meta_len = usize::from(u16::from_be_bytes([payload[1], payload[2]]));
    let mut pos = 3usize;
    let meta_end = pos
        .checked_add(meta_len)
        .ok_or_else(|| ImgError::overflow("jhgm_meta_end", None, None))?;
    if meta_end > payload.len() {
        return Err(ImgError::malformed_bounds(
            "truncated JXL jhgm ISO 21496-1 metadata",
            Some(box_off),
            meta_end as u64,
            payload.len() as u64,
        ));
    }
    let iso_21496 = &payload[pos..meta_end];
    pos = meta_end;

    if pos >= payload.len() {
        return Err(ImgError::malformed(
            "truncated JXL jhgm color encoding length",
            Some(box_off),
        ));
    }
    let ce_len = usize::from(payload[pos]);
    pos += 1;
    let ce_end = pos
        .checked_add(ce_len)
        .ok_or_else(|| ImgError::overflow("jhgm_ce_end", None, None))?;
    if ce_end > payload.len() {
        return Err(ImgError::malformed_bounds(
            "truncated JXL jhgm color encoding",
            Some(box_off),
            ce_end as u64,
            payload.len() as u64,
        ));
    }
    let color_encoding = &payload[pos..ce_end];
    pos = ce_end;

    if payload.len() - pos < 4 {
        return Err(ImgError::malformed(
            "truncated JXL jhgm alternate ICC length",
            Some(box_off),
        ));
    }
    let icc_len_u32 = u32::from_be_bytes([
        payload[pos],
        payload[pos + 1],
        payload[pos + 2],
        payload[pos + 3],
    ]);
    pos += 4;
    let icc_len = usize::try_from(icc_len_u32)
        .map_err(|_| ImgError::overflow("jhgm_icc_len", Some(u64::from(icc_len_u32)), None))?;
    if icc_len > payload.len() - pos {
        return Err(ImgError::malformed_bounds(
            "truncated JXL jhgm alternate ICC payload",
            Some(box_off),
            (pos as u64).saturating_add(u64::from(icc_len_u32)),
            payload.len() as u64,
        ));
    }
    let alt_icc = &payload[pos..pos + icc_len];
    pos += icc_len;

    let jhgm_meta = (meta_len as u64)
        .checked_add(ce_len as u64)
        .and_then(|v| v.checked_add(u64::from(icc_len_u32)))
        .ok_or_else(|| ImgError::overflow("jhgm_meta_bytes", None, None))?;
    let total_meta = prior_meta_bytes
        .checked_add(jhgm_meta)
        .ok_or_else(|| ImgError::overflow("jhgm_total_meta_bytes", None, None))?;
    budget.check_metadata_bytes(total_meta)?;

    let _ = crate::gainmap::parse_iso_21496_1(iso_21496)?;

    let codestream = &payload[pos..];
    if codestream.len() < 4 || !codestream.starts_with(&JXL_CODESTREAM_MAGIC) {
        return Err(ImgError::malformed(
            "JXL jhgm box gain-map payload is not a bare 0xFF 0x0A JXL codestream",
            Some(box_off),
        ));
    }
    budget.check_chunk_bytes(codestream.len() as u64)?;
    #[cfg(target_arch = "wasm32")]
    let _ = (color_encoding, alt_icc);
    Ok((
        JhgmBox {
            iso_21496,
            #[cfg(not(target_arch = "wasm32"))]
            color_encoding,
            #[cfg(not(target_arch = "wasm32"))]
            alt_icc,
            codestream,
        },
        total_meta,
    ))
}

/// Serialize a JPEG XL `jhgm` (version 0) box payload (without the 8-byte box header).
pub(crate) fn encode_jhgm_box(
    iso_21496: &[u8],
    color_encoding: &[u8],
    alt_icc: &[u8],
    codestream: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let _ = crate::gainmap::parse_iso_21496_1(iso_21496)?;
    let meta_len = u16::try_from(iso_21496.len()).map_err(|_| {
        ImgError::malformed_bounds(
            "ISO 21496-1 metadata exceeds JXL jhgm u16 length",
            None,
            u64::from(u16::MAX),
            iso_21496.len() as u64,
        )
    })?;
    let ce_len = u8::try_from(color_encoding.len()).map_err(|_| {
        ImgError::malformed_bounds(
            "color encoding exceeds JXL jhgm u8 length",
            None,
            u64::from(u8::MAX),
            color_encoding.len() as u64,
        )
    })?;
    let icc_len = u32::try_from(alt_icc.len()).map_err(|_| {
        ImgError::malformed_bounds(
            "alternate ICC exceeds JXL jhgm u32 length",
            None,
            u64::from(u32::MAX),
            alt_icc.len() as u64,
        )
    })?;
    if codestream.len() < 4 || !codestream.starts_with(&JXL_CODESTREAM_MAGIC) {
        return Err(ImgError::malformed(
            "JXL jhgm gain-map payload must be a bare 0xFF 0x0A JXL codestream",
            None,
        ));
    }
    let meta_total = (iso_21496.len() as u64)
        .checked_add(color_encoding.len() as u64)
        .and_then(|v| v.checked_add(alt_icc.len() as u64))
        .ok_or_else(|| ImgError::overflow("jhgm_enc_meta", None, None))?;
    budget.check_metadata_bytes(meta_total)?;
    let total = 8usize
        .checked_add(iso_21496.len())
        .and_then(|v| v.checked_add(color_encoding.len()))
        .and_then(|v| v.checked_add(alt_icc.len()))
        .and_then(|v| v.checked_add(codestream.len()))
        .ok_or_else(|| ImgError::overflow("jhgm_enc_total", None, None))?;
    budget.check_chunk_bytes(total as u64)?;
    let mut out = try_alloc_cap(total, budget)?;
    out.push(0u8); // jhgm_version = 0
    out.extend_from_slice(&meta_len.to_be_bytes());
    out.extend_from_slice(iso_21496);
    out.push(ce_len);
    out.extend_from_slice(color_encoding);
    out.extend_from_slice(&icc_len.to_be_bytes());
    out.extend_from_slice(alt_icc);
    out.extend_from_slice(codestream);
    Ok(out)
}

/// Demuxed JPEG XL container payload.
pub(super) struct JxlContainer<'a> {
    pub(super) codestream: Cow<'a, [u8]>,
    pub(super) exif: Option<Arc<[u8]>>,
    pub(super) icc: Option<Arc<[u8]>>,
    pub(super) jhgm: Option<JhgmBox<'a>>,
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
            jhgm: None,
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
    let mut jhgm: Option<JhgmBox<'a>> = None;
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
            b"jhgm" => {
                if jhgm.is_some() {
                    return Err(ImgError::malformed(
                        "duplicate jhgm box in JXL container",
                        Some(box_off),
                    ));
                }
                let (parsed, next_meta) = parse_jhgm_box(payload, box_off, meta_bytes, budget)?;
                meta_bytes = next_meta;
                jhgm = Some(parsed);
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
        jhgm,
    })
}

/// Scan top-level boxes of a JXL container to detect and budget-validate a `jhgm`
/// HDR gain-map box, setting `report.has_gain_map = true` when present.
pub(crate) fn annotate_jxl_preflight_jhgm(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
    mut report: crate::preflight::PreflightReport,
) -> ImgResult<crate::preflight::PreflightReport> {
    if !src.starts_with(&JXL_CONTAINER_MAGIC) {
        return Ok(report);
    }
    let mut pos = JXL_CONTAINER_MAGIC.len();
    let mut saw_jhgm = false;
    while pos < src.len() {
        let box_off = pos as u64;
        if src.len() - pos < 8 {
            break;
        }
        let size32 = u32::from_be_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
        let btype = [src[pos + 4], src[pos + 5], src[pos + 6], src[pos + 7]];
        let (hdr_len, box_end_opt) = if size32 == 0 {
            (8usize, is_complete.then_some(src.len()))
        } else if size32 == 1 {
            if src.len() - pos < 16 {
                break;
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
            if size64 < 16 {
                return Err(ImgError::malformed(
                    "invalid JXL extended box size",
                    Some(box_off),
                ));
            }
            let end = (size64 <= (src.len() - pos) as u64).then(|| pos + size64 as usize);
            (16usize, end)
        } else {
            let sz = size32 as usize;
            if sz < 8 {
                return Err(ImgError::malformed(
                    "invalid JXL container box size",
                    Some(box_off),
                ));
            }
            let end = (sz <= src.len() - pos).then(|| pos + sz);
            (8usize, end)
        };
        if &btype == b"jhgm" {
            if saw_jhgm {
                return Err(ImgError::malformed(
                    "duplicate jhgm box in JXL container",
                    Some(box_off),
                ));
            }
            saw_jhgm = true;
            report.has_gain_map = true;
            if let Some(box_end) = box_end_opt {
                let payload = &src[pos + hdr_len..box_end];
                budget.check_chunk_bytes(payload.len() as u64)?;
                let (parsed, next_meta) =
                    parse_jhgm_box(payload, box_off, report.metadata_bytes, budget)?;
                let _ = crate::preflight::preflight_jxl(parsed.codestream, true, budget)?;
                report.metadata_bytes = next_meta;
            } else if is_complete {
                return Err(ImgError::malformed("truncated JXL jhgm box", Some(box_off)));
            }
        }
        let Some(box_end) = box_end_opt else {
            break;
        };
        pos = box_end;
    }
    Ok(report)
}

/// Wrap a bare JPEG XL codestream and optional raw TIFF `Exif` / `jhgm` payloads
/// in an ISO/IEC 18181-2 container under `budget`.
pub(super) fn wrap_container(
    codestream: &[u8],
    exif: Option<&[u8]>,
    jhgm: Option<&[u8]>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let box_overhead = |n: usize| -> usize {
        if 8u64 + n as u64 <= u64::from(u32::MAX) {
            8
        } else {
            16
        }
    };
    let exif_len = exif.map_or(0usize, |e| box_overhead(4 + e.len()) + 4 + e.len());
    let jhgm_len = jhgm.map_or(0usize, |j| box_overhead(j.len()) + j.len());
    let total = 32usize
        .checked_add(box_overhead(codestream.len()))
        .and_then(|v| v.checked_add(codestream.len()))
        .and_then(|v| v.checked_add(exif_len))
        .and_then(|v| v.checked_add(jhgm_len))
        .ok_or_else(|| ImgError::overflow("jxl_wrap_container", None, None))?;
    let peak = (total as u64)
        .checked_add(codestream.len() as u64)
        .and_then(|v| v.checked_add(jhgm.map_or(0, <[u8]>::len) as u64))
        .ok_or_else(|| ImgError::overflow("jxl_wrap_container_peak", None, None))?;
    budget.check_alloc_bytes(peak)?;
    let mut out = try_alloc_cap(total, budget)?;
    out.extend_from_slice(&JXL_CONTAINER_MAGIC);
    // ftyp box: size=20, 'ftyp', major='jxl ', minor=0, compat='jxl '
    out.extend_from_slice(&20u32.to_be_bytes());
    out.extend_from_slice(b"ftypjxl \x00\x00\x00\x00jxl ");
    write_box(&mut out, b"jxlc", &[], codestream);
    if let Some(e) = exif {
        write_box(&mut out, b"Exif", &[0, 0, 0, 0], e);
    }
    if let Some(j) = jhgm {
        write_box(&mut out, b"jhgm", &[], j);
    }
    Ok(out)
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

/// ISO/IEC 18181-1 §B.4 `OpsinInverseMatrix` (XYB → linear sRGB and quant biases).
#[derive(Debug, Clone, Copy)]
pub(super) struct OpsinInverseMatrix {
    pub(super) inv_mat: [[f32; 3]; 3],
    pub(super) opsin_biases: [f32; 3],
    pub(super) quant_biases: [f32; 3],
    pub(super) quant_bias_numerator: f32,
}

impl Default for OpsinInverseMatrix {
    fn default() -> Self {
        Self {
            inv_mat: [
                [11.031_567, -9.866_944, -0.164_623],
                [-3.254_147_3, 4.418_770_3, -0.164_623],
                [-3.658_851_4, 2.712_923, 1.945_928_2],
            ],
            opsin_biases: [-0.003_793_073_4; 3],
            quant_biases: [1.0 - 0.054_650_073, 1.0 - 0.070_054_5, 1.0 - 0.049_935_102],
            quant_bias_numerator: 0.145,
        }
    }
}

/// ISO/IEC 18181-1 §F.2.5 `RestorationFilter` (Gaborish and EPF parameters).
#[derive(Debug, Clone, Copy)]
pub(super) struct RestorationFilter {
    pub(super) gab: bool,
    pub(super) gab_weights: [(f32, f32); 3],
    pub(super) epf_iters: u32,
    pub(super) epf_sharp_lut: [f32; 8],
    pub(super) epf_channel_scale: [f32; 3],
    pub(super) epf_pass1_zeroflush: f32,
    pub(super) epf_pass2_zeroflush: f32,
    pub(super) epf_quant_mul: f32,
    pub(super) epf_pass0_sigma_scale: f32,
    pub(super) epf_pass2_sigma_scale: f32,
    pub(super) epf_border_sad_mul: f32,
}

impl Default for RestorationFilter {
    fn default() -> Self {
        Self {
            gab: true,
            gab_weights: [(0.115_169_525, 0.061_248_593); 3],
            epf_iters: 2,
            epf_sharp_lut: [
                0.0,
                1.0 / 7.0,
                2.0 / 7.0,
                3.0 / 7.0,
                4.0 / 7.0,
                5.0 / 7.0,
                6.0 / 7.0,
                1.0,
            ],
            epf_channel_scale: [40.0, 5.0, 3.5],
            epf_pass1_zeroflush: 0.45,
            epf_pass2_zeroflush: 0.6,
            epf_quant_mul: 0.46,
            epf_pass0_sigma_scale: 0.9,
            epf_pass2_sigma_scale: 6.5,
            epf_border_sad_mul: 2.0 / 3.0,
        }
    }
}

/// Parsed ISO/IEC 18181-1 codestream header.
#[derive(Debug, Clone)]
pub(super) struct CodestreamHeader {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) orientation: Orientation,
    pub(super) bits_per_sample: u32,
    pub(super) xyb_encoded: bool,
    pub(super) want_icc: bool,
    pub(super) is_gray: bool,
    pub(super) have_preview: bool,
    pub(super) have_animation: bool,
    pub(super) color: ColorInfo,
    /// ISO/IEC 18181-1 §B.3.6 `ToneMapping::intensity_target` in nits (default `255.0`).
    pub(super) intensity_target: f32,
    /// Exact encoding gamma exponent (`gamma_u24 * 1e-7`, e.g. `1/1.8`) when `have_gamma` is set.
    pub(super) gamma_exp: Option<f32>,
    /// Whether `xyb_encoded` conversion to the declared output color encoding is supported.
    pub(super) xyb_target_supported: bool,
    pub(super) extra_channels: Vec<ExtraChannelInfo>,
    pub(super) opsin: OpsinInverseMatrix,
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

struct ParsedColourEncoding {
    want_icc: bool,
    is_gray: bool,
    color: ColorInfo,
    gamma_exp: Option<f32>,
    xyb_target_supported: bool,
}

fn read_colour_encoding(br: &mut BitReader<'_>) -> ImgResult<ParsedColourEncoding> {
    if br.read_bool()? {
        return Ok(ParsedColourEncoding {
            want_icc: false,
            is_gray: false,
            color: ColorInfo::srgb(),
            gamma_exp: None,
            xyb_target_supported: true,
        });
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
        return Ok(ParsedColourEncoding {
            want_icc: true,
            is_gray,
            color,
            gamma_exp: None,
            // XYB + want_icc converts to canonical sRGB (ColorInfo::srgb(), icc_profile: None).
            xyb_target_supported: true,
        });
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
    let mut gamma_exp = None;
    let mut tf_known = true;
    let (transfer, tf_cicp) = if have_gamma {
        let gamma = br.read_bits(24)?;
        if gamma == 0 {
            return Err(ImgError::malformed(
                "zero JXL gamma",
                Some(br.byte_offset() as u64),
            ));
        }
        // ISO/IEC 18181-1 stores 1e7 / gamma (e.g. 4545455 ≈ 1/2.2, 10000000 = linear).
        gamma_exp = Some((gamma as f32) * 1e-7);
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
            2 => {
                tf_known = false;
                (TransferFn::Unspecified, 2)
            }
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

    let xyb_target_supported = colour_space <= 1
        && white_point == 1
        && (is_gray || matches!(prim_enum, 1 | 9 | 11))
        && tf_known;

    Ok(ParsedColourEncoding {
        want_icc: false,
        is_gray,
        color: ColorInfo {
            primaries,
            transfer,
            alpha: AlphaMode::Straight,
            cicp,
            icc_profile: None,
        },
        gamma_exp,
        xyb_target_supported,
    })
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

fn read_transform_data(br: &mut BitReader<'_>, xyb_encoded: bool) -> ImgResult<OpsinInverseMatrix> {
    let mut opsin = OpsinInverseMatrix::default();
    if br.read_bool()? {
        return Ok(opsin);
    }
    if xyb_encoded && !br.read_bool()? {
        for row in &mut opsin.inv_mat {
            for slot in row {
                *slot = br.read_f16()?;
            }
        }
        for slot in &mut opsin.opsin_biases {
            *slot = br.read_f16()?;
        }
        for slot in &mut opsin.quant_biases {
            *slot = br.read_f16()?;
        }
        opsin.quant_bias_numerator = br.read_f16()?;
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
    Ok(opsin)
}

/// Parse the ISO/IEC 18181-1 codestream header, leaving `br` byte-aligned at the first frame.
pub(super) fn read_codestream_header(
    br: &mut BitReader<'_>,
    compressed_bytes: u64,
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
    let mut intensity_target = 255.0f32;
    let mut gamma_exp = None;
    let mut xyb_target_supported = true;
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
        let ce = read_colour_encoding(br)?;
        want_icc = ce.want_icc;
        is_gray = ce.is_gray;
        color = ce.color;
        gamma_exp = ce.gamma_exp;
        xyb_target_supported = ce.xyb_target_supported;

        // ToneMapping (ISO/IEC 18181-1 §B.3.6), present when extra_fields is set.
        if extra_fields && !br.read_bool()? {
            let it = br.read_f16()?;
            if it <= 0.0 {
                return Err(ImgError::malformed(
                    "non-positive JXL ToneMapping intensity_target",
                    Some(br.byte_offset() as u64),
                ));
            }
            intensity_target = it;
            let _min_nits = br.read_f16_bits()?;
            let _relative_to_max_display = br.read_bool()?;
            let _linear_below = br.read_f16_bits()?;
        }
        skip_extensions(br)?;
    }

    let opsin = read_transform_data(br, xyb_encoded)?;

    if want_icc {
        let icc = read_icc(br, compressed_bytes, budget)?;
        if xyb_encoded {
            // Decoded XYB + want_icc pixels are converted to sRGB (not into the
            // arbitrary embedded ICC profile), so keep `color` matching the buffer.
            color = ColorInfo::srgb();
        } else {
            color.icc_profile = Some(icc);
        }
    }

    br.zero_pad_to_byte()?;

    Ok(CodestreamHeader {
        width,
        height,
        orientation,
        bits_per_sample,
        xyb_encoded,
        want_icc,
        is_gray,
        have_preview,
        have_animation,
        color,
        intensity_target,
        gamma_exp,
        xyb_target_supported,
        extra_channels,
        opsin,
    })
}

/// ISO/IEC 18181-1 §F.2 `FrameHeader` flag: skip adaptive LF smoothing.
pub(super) const FLAG_SKIP_ADAPTIVE_LF_SMOOTHING: u64 = 1 << 7;

/// Parsed ISO/IEC 18181-1 §F.2 `FrameHeader` (for Modular and VarDCT still frames).
#[derive(Debug, Clone)]
pub(super) struct FrameHeader {
    pub(super) is_vardct: bool,
    pub(super) flags: u64,
    pub(super) x_qm_scale: u32,
    pub(super) b_qm_scale: u32,
    pub(super) restoration: RestorationFilter,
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

fn finish_frame_header(
    hdr: &CodestreamHeader,
    is_vardct: bool,
    flags: u64,
    qm_scale: (u32, u32),
    restoration: RestorationFilter,
    group_size_shift: u32,
    passes: (usize, Vec<u32>, Vec<u32>),
) -> ImgResult<FrameHeader> {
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
        is_vardct,
        flags,
        x_qm_scale: qm_scale.0,
        b_qm_scale: qm_scale.1,
        restoration,
        group_dim,
        lf_group_dim,
        num_groups_x,
        num_groups_y,
        num_groups,
        num_lf_groups_x,
        num_lf_groups,
        num_passes: passes.0,
        max_shift: passes.1,
        min_shift: passes.2,
    })
}

fn read_restoration_filter(
    br: &mut BitReader<'_>,
    is_vardct: bool,
) -> ImgResult<RestorationFilter> {
    let mut rf = RestorationFilter::default();
    if br.read_bool()? {
        return Ok(rf);
    }
    rf.gab = br.read_bool()?;
    if rf.gab && br.read_bool()? {
        for slot in &mut rf.gab_weights {
            slot.0 = br.read_f16()?;
            slot.1 = br.read_f16()?;
        }
    }
    rf.epf_iters = br.read_bits(2)?;
    if rf.epf_iters > 0 {
        if br.read_bool()? {
            for slot in &mut rf.epf_sharp_lut {
                *slot = br.read_f16()?;
            }
        }
        if br.read_bool()? {
            for slot in &mut rf.epf_channel_scale {
                *slot = br.read_f16()?;
            }
            rf.epf_pass1_zeroflush = br.read_f16()?;
            rf.epf_pass2_zeroflush = br.read_f16()?;
        }
        if br.read_bool()? {
            rf.epf_quant_mul = br.read_f16()?;
            rf.epf_pass0_sigma_scale = br.read_f16()?;
            rf.epf_pass2_sigma_scale = br.read_f16()?;
            rf.epf_border_sad_mul = br.read_f16()?;
        }
        if !is_vardct {
            // Modular frame: epf_sigma_for_modular
            let _ = br.read_f16_bits()?;
        }
    }
    skip_extensions(br)?;
    Ok(rf)
}

/// Parse a `FrameHeader` for a single RegularFrame (Modular or VarDCT).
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
        // ISO/IEC 18181-1 §F.2: all_default implies RegularFrame, VarDCT,
        // flags=0, upsampling=1, group_size_shift=1 (256x256), x_qm=3, b_qm=2,
        // num_passes=1, is_last=true, default RestorationFilter (gab=true, epf=2).
        budget.check_scans(1)?;
        let qm = if hdr.xyb_encoded { (3, 2) } else { (2, 2) };
        return finish_frame_header(
            hdr,
            true,
            0,
            qm,
            RestorationFilter::default(),
            1,
            (1, vec![2], vec![0]),
        );
    }
    let frame_type = br.read_bits(2)?;
    if frame_type != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported JXL frame_type {frame_type} (only RegularFrame supported)"),
            Some(br.byte_offset() as u64),
        ));
    }
    let is_vardct = br.read_bits(1)? == 0;
    let flags = br.read_u64()?;
    let allowed_flags = if is_vardct {
        FLAG_SKIP_ADAPTIVE_LF_SMOOTHING
    } else {
        0
    };
    if (flags & !allowed_flags) != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported JXL frame flags 0x{flags:x} (noise/patches/splines/lf_frame)"),
            Some(br.byte_offset() as u64),
        ));
    }
    if !hdr.xyb_encoded {
        let do_ycbcr = br.read_bool()?;
        if do_ycbcr {
            return Err(ImgError::unsupported(
                "YCbCr JXL frames are not supported",
                Some(br.byte_offset() as u64),
            ));
        }
    }
    let upsampling = br.read_u32([(1, 0), (2, 0), (4, 0), (8, 0)])?;
    let mut ec_upsampling = Vec::with_capacity(hdr.extra_channels.len());
    for _ in 0..hdr.extra_channels.len() {
        ec_upsampling.push(br.read_u32([(1, 0), (2, 0), (4, 0), (8, 0)])?);
    }
    if upsampling != 1 || ec_upsampling.iter().any(|&u| u != 1) {
        return Err(ImgError::unsupported(
            "upsampled JXL frames are not supported",
            Some(br.byte_offset() as u64),
        ));
    }

    let group_size_shift = if is_vardct { 1 } else { br.read_bits(2)? };
    let (x_qm_scale, b_qm_scale) = if is_vardct && hdr.xyb_encoded {
        (br.read_bits(3)?, br.read_bits(3)?)
    } else {
        (2, 2)
    };
    let num_passes = br.read_u32([(1, 0), (2, 0), (3, 0), (4, 3)])? as usize;
    budget.check_scans(num_passes as u32)?;
    let mut shift = vec![0u32; num_passes];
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
            let _ = br.read_u32([(1, 0), (2, 0), (4, 0), (8, 0)])?;
        }
        for _ in 0..num_ds {
            let _ = br.read_u32([(0, 0), (1, 0), (2, 0), (0, 3)])?;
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

    let restoration = read_restoration_filter(br, is_vardct)?;
    if !is_vardct && (restoration.gab || restoration.epf_iters != 0) {
        return Err(ImgError::unsupported(
            "JXL Modular frames with Gaborish or EPF restoration filters are not supported",
            Some(br.byte_offset() as u64),
        ));
    }

    skip_extensions(br)?;

    finish_frame_header(
        hdr,
        is_vardct,
        flags,
        (x_qm_scale, b_qm_scale),
        restoration,
        group_size_shift,
        (num_passes, max_shift, min_shift),
    )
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
    let mut raw: Vec<&'a [u8]> = try_alloc_filled(num_toc, &[][..], budget)?;
    let mut off = 0usize;
    for (slot, &len) in raw.iter_mut().zip(lengths.iter()) {
        let end = off
            .checked_add(len)
            .ok_or_else(|| ImgError::overflow("jxl_toc_offset", None, None))?;
        if end > body.len() {
            return Err(ImgError::malformed(
                "truncated JXL frame section referenced by TOC",
                Some((br.byte_offset() + off) as u64),
            ));
        }
        *slot = &body[off..end];
        off = end;
    }
    let Some(p) = perm else {
        return Ok(raw);
    };
    let mut sections: Vec<&'a [u8]> = try_alloc_filled(num_toc, &[][..], budget)?;
    for (i, &src_idx) in p.iter().enumerate() {
        sections[i] = raw[src_idx];
    }
    Ok(sections)
}

/// Parse ISO/IEC 18181-1 §F.4.1 `LfChannelDequantization` (returns `[m_x, m_y, m_b]`).
pub(super) fn read_lf_dequant(br: &mut BitReader<'_>) -> ImgResult<[f32; 3]> {
    if br.read_bool()? {
        return Ok([1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0]);
    }
    Ok([
        br.read_f16()? * (1.0 / 128.0),
        br.read_f16()? * (1.0 / 128.0),
        br.read_f16()? * (1.0 / 128.0),
    ])
}
