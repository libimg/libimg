use std::borrow::Cow;
use std::sync::Arc;

use libimg_core::{
    AlphaMode, BudgetKind, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    Orientation, PixelFormat, ResourceBudget, SeekTier,
};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;
use zune_jpeg::errors::DecodeErrors;

use crate::exif::{JPEG_EXIF_PREFIX, copy_exif_bounded, prepare_exif_for_encode};
use crate::gainmap::{
    GainMap, GainMapImageFormat, ISO_21496_1_URN, JPEG_ICC_PREFIX, JPEG_MPF_PREFIX,
    JPEG_XMP_PREFIX, MPF_APP2_SEGMENT_LEN, build_mpf_app2_segment, extract_jpeg_gain_map,
    parse_iso_21496_1, scan_jpeg_metadata, xmp_indicates_gain_map,
};
use crate::{ContainerKind, DecodedImage, preflight};

/// Maximum JPEG marker segment payload length (excluding the 2-byte marker and 2-byte length).
const JPEG_MAX_SEGMENT_PAYLOAD: usize = 65_533;
/// Maximum ICC profile data bytes per JPEG APP2 `ICC_PROFILE` chunk
/// (`65533 - 12 ("ICC_PROFILE\0") - 2 (seq_no, count)`).
pub const JPEG_ICC_MAX_CHUNK_BYTES: usize = JPEG_MAX_SEGMENT_PAYLOAD - 14;
/// Maximum total ICC profile size representable across 255 JPEG APP2 chunks.
pub const JPEG_ICC_MAX_TOTAL_BYTES: usize = JPEG_ICC_MAX_CHUNK_BYTES * 255;

/// Metadata bundle accepted by [`embed_jpeg_metadata`] for lossless JPEG APP1/APP2/MPF remuxing.
#[derive(Debug, Clone, Copy, Default)]
pub struct JpegMetadata<'a> {
    /// Optional raw ICC profile to write as one or more APP2 `ICC_PROFILE` chunks (replaces any
    /// existing APP2 `ICC_PROFILE` chunks).
    pub icc_profile: Option<&'a [u8]>,
    /// Optional raw TIFF-header EXIF payload (with or without leading `Exif\0\0`) to write as
    /// APP1 `Exif\0\0` (replaces any existing APP1 `Exif\0\0` segment).
    pub exif: Option<&'a [u8]>,
    /// Optional EXIF display orientation (`1..=8`). Updates `0x0112` inside `exif` (or the
    /// existing JPEG EXIF when `exif` is `None`), or synthesizes a minimal 26-byte EXIF segment
    /// when non-identity.
    pub orientation: Option<Orientation>,
    /// Optional unmodified JPEG [`GainMap`] to attach via APP2 ISO 21496-1 / APP1 XMP `hdrgm` +
    /// APP2 `MPF\0` + trailing secondary JPEG bitstream.
    pub gain_map: Option<&'a GainMap>,
}

/// Decode a JPEG image using `zune-jpeg 0.5` gated by [`preflight::check_container_preflight`]
/// (`B2`, `B3`, `B5`, `B10`) and exact [`ResourceBudget`] memory verification before pixel alloc.
pub fn decode_jpeg(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    let meta_scan = scan_jpeg_metadata(src, budget)?;
    let primary_src = &src[..meta_scan.eoi_end];

    let options = DecoderOptions::new_safe()
        .set_max_width(budget.max_width as usize)
        .set_max_height(budget.max_height as usize)
        .jpeg_set_max_scans(budget.max_scans as usize);

    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(primary_src), options);
    decoder
        .decode_headers()
        .map_err(|e| map_jpeg_error(e, budget))?;

    let info = decoder.info().ok_or_else(|| {
        ImgError::malformed("JPEG headers unavailable after decode_headers", None)
    })?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    budget.check_dimensions(width, height)?;

    let input_cs = decoder.input_colorspace().unwrap_or(ColorSpace::YCbCr);
    let (out_cs, pixel_format) = match input_cs {
        ColorSpace::Luma => (ColorSpace::Luma, PixelFormat::GRAY8),
        _ => (ColorSpace::RGB, PixelFormat::RGB8),
    };

    let updated_opts = decoder.options().jpeg_set_out_colorspace(out_cs);
    decoder.set_options(updated_opts);

    let mut spec = ImageSpec::new(width, height, pixel_format)?;
    let mut color = ColorInfo::srgb();
    color.alpha = AlphaMode::Opaque;
    let mut meta_bytes = 0u64;
    if let Some(icc) = decoder.icc_profile() {
        budget.check_metadata_bytes(icc.len() as u64)?;
        meta_bytes = icc.len() as u64;
        color.icc_profile = Some(Arc::from(icc));
    }
    spec.color = color;
    if let Some(raw_exif) = meta_scan.exif {
        let (orientation, exif_arc) = copy_exif_bounded(raw_exif, meta_bytes, budget)?;
        if let Some(ref e) = exif_arc {
            meta_bytes = meta_bytes.saturating_add(e.len() as u64);
        }
        spec.orientation = orientation;
        spec.exif = exif_arc;
    }
    budget.check_spec(&spec)?;

    let out_bytes = decoder.output_buffer_size().ok_or_else(|| {
        ImgError::overflow(
            "jpeg_output_buffer_size",
            Some(u64::from(width)),
            Some(u64::from(height)),
        )
    })?;
    budget.check_alloc_bytes(out_bytes as u64)?;

    // Ensure combined preflight estimate (including progressive JCOEF exposure) stays inside budget.
    if report.estimated_live_bytes > budget.max_live_bytes {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            report.estimated_live_bytes,
        ));
    }

    let mut out = vec![0u8; out_bytes];
    decoder
        .decode_into(&mut out)
        .map_err(|e| map_jpeg_error(e, budget))?;

    let expected = spec.buffer_bytes()?;
    if out.len() != expected {
        return Err(ImgError::malformed_bounds(
            "decoded JPEG byte length mismatch",
            None,
            expected as u64,
            out.len() as u64,
        ));
    }

    let gain_map = extract_jpeg_gain_map(src, &meta_scan, meta_bytes, out.len() as u64, budget)?;
    spec.has_gain_map = gain_map.is_some();

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierBMinusRestartScan,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: 8,
        shrink_scales: 4, // 1/1, 1/2, 1/4, 1/8 native IDCT scaling
        min_working_set_bytes: spec.row_bytes()? as u64,
        ..DecodeCapabilities::default()
    };

    Ok(DecodedImage {
        spec,
        capabilities,
        data: out,
        gain_map,
    })
}

/// Losslessly embed (or replace) an ICC profile in an existing JPEG bitstream as one or more
/// ICC.1 Annex B.4 APP2 `ICC_PROFILE` marker segments (up to 255 chunks of
/// [`JPEG_ICC_MAX_CHUNK_BYTES`] bytes each), enforcing `budget` before allocation.
pub fn embed_jpeg_icc(jpeg: &[u8], icc: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    embed_jpeg_metadata(
        jpeg,
        &JpegMetadata {
            icc_profile: Some(icc),
            ..JpegMetadata::default()
        },
        budget,
    )
}

/// Losslessly remux metadata (multi-chunk APP2 `ICC_PROFILE`, APP1 `Exif\0\0`, and/or an
/// unmodified ISO 21496-1 / UltraHDR [`GainMap`] with APP2 `MPF\0` + trailing secondary JPEG)
/// into an existing JPEG bitstream without re-encoding pixels.
///
/// `encode_format(_, CodecFormat::Jpeg)` intentionally remains decode-only. Any existing
/// trailing bytes past the primary `EOI` (and any stale `MPF\0` segment) are stripped unless
/// `metadata.gain_map` is supplied, so emitted MPF offsets are always exact.
pub fn embed_jpeg_metadata(
    jpeg: &[u8],
    metadata: &JpegMetadata<'_>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    let report = preflight::check_container_preflight(jpeg, budget)?;
    if report.container != ContainerKind::Jpeg {
        return Err(ImgError::malformed(
            format!("expected JPEG container, got {:?}", report.container),
            Some(0),
        ));
    }
    let scan = scan_jpeg_metadata(jpeg, budget)?;
    let primary = &jpeg[..scan.eoi_end];

    let mut new_meta_bytes = 0u64;
    let icc_chunks = if let Some(icc) = metadata.icc_profile {
        if icc.is_empty() {
            return Err(ImgError::malformed(
                "JPEG ICC profile must be non-empty",
                None,
            ));
        }
        if icc.len() > JPEG_ICC_MAX_TOTAL_BYTES {
            return Err(ImgError::malformed_bounds(
                "ICC profile exceeds JPEG 255-chunk APP2 limit",
                None,
                JPEG_ICC_MAX_TOTAL_BYTES as u64,
                icc.len() as u64,
            ));
        }
        let chunks = icc.len().div_ceil(JPEG_ICC_MAX_CHUNK_BYTES);
        new_meta_bytes = new_meta_bytes
            .checked_add((icc.len() + chunks * 14) as u64)
            .ok_or_else(|| ImgError::overflow("jpeg_embed_icc_bytes", None, None))?;
        budget.check_metadata_bytes(new_meta_bytes)?;
        chunks
    } else {
        0
    };

    let replace_exif = metadata.exif.is_some() || metadata.orientation.is_some();
    let prepared_exif = if replace_exif {
        let base_exif = metadata.exif.or(scan.exif);
        if let Some(raw) = base_exif {
            budget.check_metadata_bytes(raw.len() as u64)?;
        }
        let exif_opt = prepare_exif_for_encode(base_exif, metadata.orientation)?;
        if let Some(ref e) = exif_opt {
            let max_exif = JPEG_MAX_SEGMENT_PAYLOAD - JPEG_EXIF_PREFIX.len();
            if e.len() > max_exif {
                return Err(ImgError::malformed_bounds(
                    "EXIF payload exceeds single JPEG APP1 segment limit",
                    None,
                    max_exif as u64,
                    e.len() as u64,
                ));
            }
            new_meta_bytes = new_meta_bytes
                .checked_add((e.len() + JPEG_EXIF_PREFIX.len()) as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_embed_exif_bytes", None, None))?;
        }
        exif_opt
    } else {
        None
    };

    let mut primary_iso: Option<&[u8]> = None;
    let mut primary_xmp: Option<&[u8]> = None;
    let mut secondary_jpeg: Option<Cow<'_, [u8]>> = None;
    if let Some(gm) = metadata.gain_map {
        if gm.image_format != GainMapImageFormat::Jpeg {
            return Err(ImgError::unsupported(
                format!(
                    "cannot embed {:?} gain-map bitstream into a JPEG container",
                    gm.image_format
                ),
                None,
            ));
        }
        let sec_raw = gm.image_data.as_ref();
        budget.check_chunk_bytes(sec_raw.len() as u64)?;
        let sec_report = preflight::check_container_preflight(sec_raw, budget)?;
        if sec_report.container != ContainerKind::Jpeg {
            return Err(ImgError::malformed(
                "gain-map image_data is not a valid JPEG bitstream",
                None,
            ));
        }
        let sec_scan = scan_jpeg_metadata(sec_raw, budget)?;

        if let Some(ref iso) = gm.iso_21496 {
            let _ = parse_iso_21496_1(iso)?;
            let to_write = if sec_scan.iso_21496.is_some() {
                &iso[..4] // ISO 21496-1 primary 4-byte version header
            } else {
                iso.as_ref()
            };
            let max_iso = JPEG_MAX_SEGMENT_PAYLOAD - ISO_21496_1_URN.len();
            if to_write.len() > max_iso {
                return Err(ImgError::malformed_bounds(
                    "ISO 21496-1 payload exceeds JPEG APP2 segment limit",
                    None,
                    max_iso as u64,
                    to_write.len() as u64,
                ));
            }
            new_meta_bytes = new_meta_bytes
                .checked_add((to_write.len() + ISO_21496_1_URN.len()) as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_embed_iso_bytes", None, None))?;
            primary_iso = Some(to_write);
        }

        if let Some(ref pxmp) = gm.primary_xmp {
            let max_xmp = JPEG_MAX_SEGMENT_PAYLOAD - JPEG_XMP_PREFIX.len();
            if pxmp.len() > max_xmp {
                return Err(ImgError::malformed_bounds(
                    "primary XMP payload exceeds JPEG APP1 segment limit",
                    None,
                    max_xmp as u64,
                    pxmp.len() as u64,
                ));
            }
            new_meta_bytes = new_meta_bytes
                .checked_add((pxmp.len() + JPEG_XMP_PREFIX.len()) as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_embed_xmp_bytes", None, None))?;
            primary_xmp = Some(pxmp.as_ref());
        }

        let sec_cow = if let Some(ref xmp) = gm.xmp
            && sec_scan.gain_map_xmp.is_none()
        {
            let max_xmp = JPEG_MAX_SEGMENT_PAYLOAD - JPEG_XMP_PREFIX.len();
            if xmp.len() > max_xmp {
                return Err(ImgError::malformed_bounds(
                    "gain-map XMP payload exceeds JPEG APP1 segment limit",
                    None,
                    max_xmp as u64,
                    xmp.len() as u64,
                ));
            }
            let seg_len = 2 + JPEG_XMP_PREFIX.len() + xmp.len();
            let total = (sec_raw.len() as u64)
                .checked_add((2 + seg_len) as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_sec_xmp_len", None, None))?;
            budget.check_metadata_bytes((JPEG_XMP_PREFIX.len() + xmp.len()) as u64)?;
            budget.check_alloc_bytes(total)?;
            let mut buf = Vec::with_capacity(total as usize);
            buf.extend_from_slice(&sec_raw[..2]); // SOI
            buf.extend_from_slice(&[0xFF, 0xE1]);
            buf.extend_from_slice(&(seg_len as u16).to_be_bytes());
            buf.extend_from_slice(JPEG_XMP_PREFIX);
            buf.extend_from_slice(xmp);
            buf.extend_from_slice(&sec_raw[2..]);
            Cow::Owned(buf)
        } else {
            Cow::Borrowed(sec_raw)
        };
        new_meta_bytes = new_meta_bytes
            .checked_add((MPF_APP2_SEGMENT_LEN - 4) as u64)
            .ok_or_else(|| ImgError::overflow("jpeg_embed_mpf_bytes", None, None))?;
        secondary_jpeg = Some(sec_cow);
    }

    budget.check_metadata_bytes(new_meta_bytes)?;

    // Partition pre-SOS primary segments into leading APP0 (preserved right after SOI) and
    // remaining kept segments, plus the verbatim tail from the first SOS through EOI.
    let replace_icc = metadata.icc_profile.is_some();
    let replace_gm = metadata.gain_map.is_some();
    let mut leading_app0: Vec<&[u8]> = Vec::new();
    let mut kept_segments: Vec<&[u8]> = Vec::new();
    let mut pos = 2usize;
    let mut seen_non_app0 = false;
    let tail_start = loop {
        if pos >= primary.len() {
            break pos;
        }
        let seg_start = pos;
        while pos < primary.len() && primary[pos] == 0xFF {
            pos += 1;
        }
        let marker = primary[pos];
        pos += 1;
        if marker == 0xDA || marker == 0xD9 {
            break seg_start;
        }
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            kept_segments.push(&primary[seg_start..pos]);
            continue;
        }
        let seg_len = usize::from(u16::from_be_bytes([primary[pos], primary[pos + 1]]));
        let payload = &primary[pos + 2..pos + seg_len];
        let seg_end = pos + seg_len;
        pos = seg_end;

        let drop_seg = match marker {
            0xE1 => {
                (replace_exif && payload.starts_with(JPEG_EXIF_PREFIX))
                    || (replace_gm
                        && payload
                            .strip_prefix(JPEG_XMP_PREFIX)
                            .is_some_and(xmp_indicates_gain_map))
            }
            0xE2 => {
                (replace_icc && payload.starts_with(JPEG_ICC_PREFIX))
                    || payload.starts_with(JPEG_MPF_PREFIX)
                    || (replace_gm && payload.starts_with(ISO_21496_1_URN))
            }
            _ => false,
        };
        if drop_seg {
            continue;
        }
        if marker == 0xE0 && !seen_non_app0 {
            leading_app0.push(&primary[seg_start..seg_end]);
        } else {
            seen_non_app0 = true;
            kept_segments.push(&primary[seg_start..seg_end]);
        }
    };
    let tail = &primary[tail_start..];

    let app0_len: usize = leading_app0.iter().map(|s| s.len()).sum();
    let kept_len: usize = kept_segments.iter().map(|s| s.len()).sum();
    let exif_seg_len = prepared_exif
        .as_ref()
        .map_or(0, |e| 4 + JPEG_EXIF_PREFIX.len() + e.len());
    let pxmp_seg_len = primary_xmp.map_or(0, |x| 4 + JPEG_XMP_PREFIX.len() + x.len());
    let icc_seg_len = metadata
        .icc_profile
        .map_or(0, |icc| icc.len() + icc_chunks * 18);
    let iso_seg_len = primary_iso.map_or(0, |i| 4 + ISO_21496_1_URN.len() + i.len());
    let mpf_seg_len = if secondary_jpeg.is_some() {
        MPF_APP2_SEGMENT_LEN
    } else {
        0
    };

    let mpf_seg_offset = 2u64
        .checked_add(app0_len as u64)
        .and_then(|v| v.checked_add(exif_seg_len as u64))
        .and_then(|v| v.checked_add(pxmp_seg_len as u64))
        .and_then(|v| v.checked_add(icc_seg_len as u64))
        .and_then(|v| v.checked_add(iso_seg_len as u64))
        .ok_or_else(|| ImgError::overflow("jpeg_embed_mpf_offset", None, None))?;
    let primary_out_len = mpf_seg_offset
        .checked_add(mpf_seg_len as u64)
        .and_then(|v| v.checked_add(kept_len as u64))
        .and_then(|v| v.checked_add(tail.len() as u64))
        .ok_or_else(|| ImgError::overflow("jpeg_embed_primary_len", None, None))?;
    let sec_len = secondary_jpeg.as_ref().map_or(0u64, |s| s.len() as u64);
    let total_out_len = primary_out_len
        .checked_add(sec_len)
        .ok_or_else(|| ImgError::overflow("jpeg_embed_total_len", None, None))?;
    budget.check_alloc_bytes(total_out_len)?;

    let mpf_bytes = if secondary_jpeg.is_some() {
        let primary_u32 = u32::try_from(primary_out_len).map_err(|_| {
            ImgError::malformed("JPEG primary image exceeds 32-bit MPF size limit", None)
        })?;
        let sec_u32 = u32::try_from(sec_len).map_err(|_| {
            ImgError::malformed("JPEG gain-map image exceeds 32-bit MPF size limit", None)
        })?;
        let mpf_tiff_base = mpf_seg_offset + 8;
        let rel_off = u32::try_from(primary_out_len - mpf_tiff_base).map_err(|_| {
            ImgError::malformed("JPEG MPF secondary offset exceeds 32-bit limit", None)
        })?;
        Some(build_mpf_app2_segment(primary_u32, sec_u32, rel_off))
    } else {
        None
    };

    let mut out = Vec::with_capacity(
        usize::try_from(total_out_len)
            .map_err(|_| ImgError::overflow("jpeg_embed_usize", Some(total_out_len), None))?,
    );
    out.extend_from_slice(&[0xFF, 0xD8]);
    for seg in leading_app0 {
        out.extend_from_slice(seg);
    }
    if let Some(ref exif) = prepared_exif {
        write_app_segment(&mut out, 0xE1, JPEG_EXIF_PREFIX, exif);
    }
    if let Some(pxmp) = primary_xmp {
        write_app_segment(&mut out, 0xE1, JPEG_XMP_PREFIX, pxmp);
    }
    if let Some(icc) = metadata.icc_profile {
        let count_u8 = icc_chunks as u8;
        for (idx, chunk) in icc.chunks(JPEG_ICC_MAX_CHUNK_BYTES).enumerate() {
            let seg_len = (2 + JPEG_ICC_PREFIX.len() + 2 + chunk.len()) as u16;
            out.extend_from_slice(&[0xFF, 0xE2]);
            out.extend_from_slice(&seg_len.to_be_bytes());
            out.extend_from_slice(JPEG_ICC_PREFIX);
            out.push((idx + 1) as u8);
            out.push(count_u8);
            out.extend_from_slice(chunk);
        }
    }
    if let Some(iso) = primary_iso {
        write_app_segment(&mut out, 0xE2, ISO_21496_1_URN, iso);
    }
    if let Some(ref mpf) = mpf_bytes {
        out.extend_from_slice(mpf);
    }
    for seg in kept_segments {
        out.extend_from_slice(seg);
    }
    out.extend_from_slice(tail);
    if let Some(ref sec) = secondary_jpeg {
        out.extend_from_slice(sec);
    }
    Ok(out)
}

fn write_app_segment(out: &mut Vec<u8>, marker: u8, prefix: &[u8], body: &[u8]) {
    let seg_len = (2 + prefix.len() + body.len()) as u16;
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(prefix);
    out.extend_from_slice(body);
}

fn map_jpeg_error(err: DecodeErrors, budget: &ResourceBudget) -> ImgError {
    match err {
        DecodeErrors::LargeDimensions(observed) => ImgError::budget_exceeded(
            BudgetKind::Width,
            u64::from(budget.max_width),
            observed as u64,
        ),
        DecodeErrors::ExhaustedData => ImgError::malformed("truncated JPEG bitstream", None),
        DecodeErrors::Unsupported(u) => ImgError::unsupported(format!("{u:?}"), None),
        other => ImgError::malformed(other.to_string(), None),
    }
}
