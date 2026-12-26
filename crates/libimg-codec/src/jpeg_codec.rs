use std::sync::Arc;

use libimg_core::{
    AlphaMode, BudgetKind, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    Orientation, PixelFormat, ResourceBudget, SeekTier,
};
use zune_core::bytestream::{ZByteIoError, ZByteReaderTrait, ZSeekFrom};
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;
use zune_jpeg::errors::DecodeErrors;

use crate::exif::{JPEG_EXIF_PREFIX, copy_exif_bounded, prepare_exif_for_encode_with_budget};
use crate::gainmap::{
    GainMap, GainMapImageFormat, ISO_21496_1_URN, JPEG_ICC_PREFIX, JPEG_MPF_PREFIX,
    JPEG_XMP_PREFIX, MPF_APP2_SEGMENT_LEN, build_mpf_app2_segment, extract_jpeg_gain_map,
    parse_iso_21496_1, scan_jpeg_metadata, xmp_indicates_gain_map,
};
use crate::preflight::{self, JpegPreflightHints};
use crate::{ContainerKind, DecodedImage};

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

/// Direct in-memory [`ZByteReaderTrait`] adapter that intentionally omits `std::io::BufRead` and
/// `std::io::Seek`.
///
/// Under `zune-core 0.5`'s `std` feature, `ZCursor` implements `BufRead + Seek` and therefore
/// hits the blanket `ZByteReaderTrait` impl (a `while` loop around `io::Read::read`, dynamic-size
/// `memcpy`, `io::Seek` rewind on short reads, and `io::Error` conversion on every Huffman refill).
/// Implementing `ZByteReaderTrait` directly lets fixed-size reads fold to a single bounds-checked
/// load and avoids `pos + len` overflow or 32-bit `u64 as usize` truncation on seeks.
struct SliceZReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SliceZReader<'a> {
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
}

impl ZByteReaderTrait for SliceZReader<'_> {
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn read_byte_no_error(&mut self) -> u8 {
        if let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            b
        } else {
            0
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        self.peek_exact_bytes(buf)?;
        self.pos += buf.len();
        Ok(())
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn read_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        let n = self.peek_bytes(buf)?;
        self.pos += n;
        Ok(n)
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn peek_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        let rem = self.bytes.get(self.pos..).unwrap_or(&[]);
        let len = buf.len();
        if let Some(src) = rem.get(..len) {
            buf.copy_from_slice(src);
            Ok(len)
        } else {
            let n = rem.len();
            buf[..n].copy_from_slice(rem);
            Ok(n)
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn peek_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        let rem = self.bytes.get(self.pos..).unwrap_or(&[]);
        let len = buf.len();
        if let Some(src) = rem.get(..len) {
            buf.copy_from_slice(src);
            Ok(())
        } else {
            Err(ZByteIoError::NotEnoughBytes(rem.len(), len))
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn z_seek(&mut self, from: ZSeekFrom) -> Result<u64, ZByteIoError> {
        let (base, offset) = match from {
            ZSeekFrom::Start(n) => {
                let pos =
                    usize::try_from(n).map_err(|_| ZByteIoError::SeekError("Seek overflow"))?;
                self.pos = pos;
                return Ok(n);
            }
            ZSeekFrom::End(n) => (self.bytes.len(), n),
            ZSeekFrom::Current(n) => (self.pos, n),
        };
        let off = isize::try_from(offset).map_err(|_| ZByteIoError::SeekError("Seek overflow"))?;
        match base.checked_add_signed(off) {
            Some(n) => {
                self.pos = n;
                Ok(n as u64)
            }
            None => Err(ZByteIoError::SeekError("Seek out of bounds")),
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn is_eof(&mut self) -> Result<bool, ZByteIoError> {
        Ok(self.pos >= self.bytes.len())
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn z_position(&mut self) -> Result<u64, ZByteIoError> {
        Ok(self.pos as u64)
    }

    fn read_remaining(&mut self, sink: &mut Vec<u8>) -> Result<usize, ZByteIoError> {
        let rem = self.bytes.get(self.pos..).unwrap_or(&[]);
        sink.extend_from_slice(rem);
        self.pos += rem.len();
        Ok(rem.len())
    }
}

/// Decode a JPEG image using `zune-jpeg 0.5` gated by [`preflight::check_container_preflight`]
/// (`B2`, `B3`, `B5`, `B10`) and exact [`ResourceBudget`] memory verification before pixel alloc.
pub fn decode_jpeg(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let (report, hints) = preflight::check_container_preflight_with_hints(src, budget)?;
    decode_jpeg_preflighted(src, budget, &report, hints.jpeg)
}

pub(crate) fn decode_jpeg_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
    hints: JpegPreflightHints,
) -> ImgResult<DecodedImage> {
    let meta_scan = if hints.scanned {
        hints.to_meta_scan(src)
    } else {
        scan_jpeg_metadata(src, budget)?
    };
    let primary_src = &src[..meta_scan.eoi_end];

    let options = DecoderOptions::new_safe()
        .set_max_width(budget.max_width as usize)
        .set_max_height(budget.max_height as usize)
        .jpeg_set_max_scans(budget.max_scans as usize);

    let mut decoder = JpegDecoder::new_with_options(SliceZReader::new(primary_src), options);
    decoder
        .decode_headers()
        .map_err(|e| map_jpeg_error(e, budget))?;

    let (raw_w, raw_h) = decoder.dimensions().ok_or_else(|| {
        ImgError::malformed("JPEG headers unavailable after decode_headers", None)
    })?;
    let width = u32::try_from(raw_w)
        .map_err(|_| ImgError::overflow("jpeg_width", Some(raw_w as u64), None))?;
    let height = u32::try_from(raw_h)
        .map_err(|_| ImgError::overflow("jpeg_height", Some(raw_h as u64), None))?;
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
/// Any existing trailing bytes past the primary `EOI` (and any stale `MPF\0`, ISO 21496-1 APP2,
/// or gain-map XMP segments) are stripped and only re-emitted when `metadata.gain_map` is
/// supplied, so emitted MPF offsets and `has_gain_map` preflight detection always stay consistent.
pub fn embed_jpeg_metadata(
    jpeg: &[u8],
    metadata: &JpegMetadata<'_>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    let (report, hints) = preflight::check_container_preflight_with_hints(jpeg, budget)?;
    if report.container != ContainerKind::Jpeg {
        return Err(ImgError::malformed(
            format!("expected JPEG container, got {:?}", report.container),
            Some(0),
        ));
    }
    let scan = if hints.jpeg.scanned {
        hints.jpeg.to_meta_scan(jpeg)
    } else {
        scan_jpeg_metadata(jpeg, budget)?
    };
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
        let exif_opt =
            prepare_exif_for_encode_with_budget(base_exif, metadata.orientation, budget)?;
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
    let mut secondary_jpeg: Option<(&[u8], Option<&[u8]>)> = None;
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

        let inject_xmp = if let Some(ref xmp) = gm.xmp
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
            new_meta_bytes = new_meta_bytes
                .checked_add((JPEG_XMP_PREFIX.len() + xmp.len()) as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_sec_xmp_meta_bytes", None, None))?;
            Some(xmp.as_ref())
        } else {
            None
        };
        new_meta_bytes = new_meta_bytes
            .checked_add((MPF_APP2_SEGMENT_LEN - 4) as u64)
            .ok_or_else(|| ImgError::overflow("jpeg_embed_mpf_bytes", None, None))?;
        secondary_jpeg = Some((sec_raw, inject_xmp));
    }

    budget.check_metadata_bytes(new_meta_bytes)?;

    // Partition pre-SOS primary segments into leading APP0 (preserved right after SOI) and
    // remaining kept segments, plus the verbatim tail from the first SOS through EOI.
    let replace_icc = metadata.icc_profile.is_some();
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
                    || payload
                        .strip_prefix(JPEG_XMP_PREFIX)
                        .is_some_and(xmp_indicates_gain_map)
            }
            0xE2 => {
                (replace_icc && payload.starts_with(JPEG_ICC_PREFIX))
                    || payload.starts_with(JPEG_MPF_PREFIX)
                    || payload.starts_with(ISO_21496_1_URN)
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
    let sec_len = match secondary_jpeg {
        Some((sec_raw, Some(xmp))) => (sec_raw.len() as u64)
            .checked_add((4 + JPEG_XMP_PREFIX.len() + xmp.len()) as u64)
            .ok_or_else(|| ImgError::overflow("jpeg_sec_xmp_len", None, None))?,
        Some((sec_raw, None)) => sec_raw.len() as u64,
        None => 0,
    };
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
    if let Some((sec_raw, inject_xmp)) = secondary_jpeg {
        if let Some(xmp) = inject_xmp {
            out.extend_from_slice(&sec_raw[..2]); // SOI
            write_app_segment(&mut out, 0xE1, JPEG_XMP_PREFIX, xmp);
            out.extend_from_slice(&sec_raw[2..]);
        } else {
            out.extend_from_slice(sec_raw);
        }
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

#[cfg(feature = "jpeg_encode")]
pub use encoder::{
    JpegEncodeOptions, JpegSubsampling, encode_jpeg, encode_jpeg_with_budget,
    encode_jpeg_with_options,
};

#[cfg(feature = "jpeg_encode")]
mod encoder {
    //! Clean-room ITU-T T.81 baseline sequential DCT (`SOF0`, 8-bit) JPEG encoder with
    //! ITU-T T.871 (JFIF 1.01) `APP0` header and Annex K quantization/Huffman tables.

    use libimg_core::{
        BitDepth, ChannelLayout, ImageSpec, ImgError, ImgResult, ResourceBudget, SampleType,
    };

    use super::{
        JPEG_ICC_MAX_CHUNK_BYTES, JPEG_ICC_MAX_TOTAL_BYTES, JPEG_MAX_SEGMENT_PAYLOAD, JpegMetadata,
        embed_jpeg_metadata, write_app_segment,
    };
    use crate::exif::{JPEG_EXIF_PREFIX, strip_exif_prefix};
    use crate::gainmap::{GainMap, GainMapImageFormat, parse_iso_21496_1};

    /// Maximum dimension representable in an ITU-T T.81 `SOF0` 16-bit `X`/`Y` field.
    const JPEG_MAX_DIMENSION: u32 = u16::MAX as u32;

    /// Exact non-entropy framing bytes for single-component (`4:0:0`) baseline JPEG:
    /// `SOI(2) + APP0(18) + DQT(69) + SOF0(13) + DHT_DC(33) + DHT_AC(183) + SOS(10) + EOI(2)`.
    const GRAY_FRAMING_BYTES: u64 = 330;

    /// Exact non-entropy framing bytes for three-component (`4:4:4` / `4:2:0`) baseline JPEG:
    /// `SOI(2) + APP0(18) + 2*DQT(138) + SOF0(19) + 2*DHT_DC(66) + 2*DHT_AC(366) + SOS(14) + EOI(2)`.
    const COLOR_FRAMING_BYTES: u64 = 625;

    /// JFIF 1.01 `APP0` payload (no density units, 1:1 aspect ratio, no thumbnail).
    const JFIF_APP0_PAYLOAD: &[u8; 14] = b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00";

    /// Chroma subsampling mode for baseline 8-bit JPEG encoding of `Rgb8`/`Rgba8` images.
    ///
    /// `Gray8` inputs are always encoded as single-component `4:0:0` luminance regardless of
    /// this setting.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub enum JpegSubsampling {
        /// Full chroma resolution (`4:4:4`: `1x1` Y, `1x1` Cb, `1x1` Cr; `8x8` MCU).
        S444,
        /// Half horizontal and vertical chroma resolution (`4:2:0`: `2x2` Y, `1x1` Cb, `1x1` Cr;
        /// `16x16` MCU).
        #[default]
        S420,
    }

    /// Options controlling [`encode_jpeg_with_options`] and [`encode_jpeg_with_budget`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct JpegEncodeOptions {
        /// Quantization quality in `1..=100` (default `85`).
        ///
        /// Values outside `1..=100` (`0` or `> 100`) are rejected with
        /// [`ImgError::MalformedContainer`]. `50` emits the exact ITU-T T.81 Annex K.1/K.2
        /// tables; `100` clamps every quantization entry to `1`.
        pub quality: u8,
        /// Chroma subsampling for `Rgb8`/`Rgba8` inputs (default [`JpegSubsampling::S420`]).
        /// `Gray8` inputs always encode as single-component `4:0:0` luminance.
        pub subsampling: JpegSubsampling,
    }

    impl Default for JpegEncodeOptions {
        fn default() -> Self {
            Self {
                quality: 85,
                subsampling: JpegSubsampling::S420,
            }
        }
    }

    /// Encode an interleaved 8-bit `Gray`, `Rgb`, or `Rgba` image (alpha dropped) as a baseline
    /// ITU-T T.81 (`SOF0`) JPEG using default [`JpegEncodeOptions`] (`quality = 85`, `4:2:0` for
    /// color, `4:0:0` for `Gray`) under [`ResourceBudget::default()`].
    ///
    /// Preserves non-empty `spec.color.icc_profile`, `spec.exif`, and non-identity
    /// `spec.orientation` via [`embed_jpeg_metadata`] when present.
    pub fn encode_jpeg(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
        encode_jpeg_with_options(spec, data, JpegEncodeOptions::default())
    }

    /// Encode an interleaved 8-bit `Gray`, `Rgb`, or `Rgba` image (alpha dropped) as a baseline
    /// ITU-T T.81 (`SOF0`) JPEG with explicit [`JpegEncodeOptions`] under
    /// [`ResourceBudget::default()`].
    pub fn encode_jpeg_with_options(
        spec: &ImageSpec,
        data: &[u8],
        opts: JpegEncodeOptions,
    ) -> ImgResult<Vec<u8>> {
        encode_jpeg_with_budget(spec, data, opts, None, &ResourceBudget::default())
    }

    /// Encode an interleaved 8-bit `Gray`, `Rgb`, or `Rgba` image (alpha dropped) as a baseline
    /// ITU-T T.81 (`SOF0`) JPEG with explicit [`JpegEncodeOptions`], an optional unmodified JPEG
    /// [`GainMap`], and an explicit [`ResourceBudget`].
    ///
    /// - `Gray8` emits single-component `4:0:0` luminance; `Rgb8` and `Rgba8` (alpha channel
    ///   discarded because baseline JPEG is opaque) emit `4:4:4` or `4:2:0` ITU-T T.871 YCbCr.
    /// - Dimensions must satisfy `budget.check_dimensions` and fit in `1..=65535` (`SOF0`).
    /// - `opts.quality` must lie in `1..=100` (`0` and `> 100` return
    ///   [`ImgError::MalformedContainer`]).
    /// - MCUs are encoded directly from `data` using fixed stack-resident `8x8` blocks (no
    ///   full-frame intermediate YCbCr allocation); output buffer initial reservation and every
    ///   subsequent growth are checked against `budget.check_alloc_bytes`.
    /// - When `spec.color.icc_profile`, `spec.exif`, non-identity `spec.orientation`, and
    ///   `gain_map` are all absent, the encoded buffer is returned in a single pass. Otherwise,
    ///   metadata is attached via [`embed_jpeg_metadata`] (rejecting non-JPEG `gain_map` payloads
    ///   with [`ImgError::UnsupportedFeature`]).
    pub fn encode_jpeg_with_budget(
        spec: &ImageSpec,
        data: &[u8],
        opts: JpegEncodeOptions,
        gain_map: Option<&GainMap>,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        budget.validate()?;
        let pixels = budget.check_dimensions(spec.width, spec.height)?;
        let width_u16 = u16::try_from(spec.width).map_err(|_| {
            ImgError::malformed_bounds(
                "JPEG SOF0 width exceeds 16-bit limit",
                None,
                u64::from(JPEG_MAX_DIMENSION),
                u64::from(spec.width),
            )
        })?;
        let height_u16 = u16::try_from(spec.height).map_err(|_| {
            ImgError::malformed_bounds(
                "JPEG SOF0 height exceeds 16-bit limit",
                None,
                u64::from(JPEG_MAX_DIMENSION),
                u64::from(spec.height),
            )
        })?;
        if !(1..=100).contains(&opts.quality) {
            return Err(ImgError::malformed_bounds(
                "JPEG quality must be in 1..=100",
                None,
                100,
                u64::from(opts.quality),
            ));
        }

        spec.format.validate()?;
        if spec.format.is_planar
            || spec.format.sample_type != SampleType::U8
            || spec.format.bit_depth != BitDepth::B8
        {
            return Err(ImgError::unsupported(
                format!(
                    "JPEG encoder requires interleaved 8-bit U8 pixels, got {:?} {:?} (planar={})",
                    spec.format.sample_type, spec.format.bit_depth, spec.format.is_planar
                ),
                None,
            ));
        }
        let in_channels = match spec.format.layout {
            ChannelLayout::Gray => 1usize,
            ChannelLayout::Rgb => 3usize,
            ChannelLayout::Rgba => 4usize,
            other => {
                return Err(ImgError::unsupported(
                    format!("JPEG encoder requires Gray, Rgb, or Rgba layout, got {other:?}"),
                    None,
                ));
            }
        };

        let expected_u64 = spec.buffer_bytes_u64()?;
        budget.check_alloc_bytes(expected_u64)?;
        let expected = usize::try_from(expected_u64)
            .map_err(|_| ImgError::overflow("jpeg_encode_input_usize", Some(expected_u64), None))?;
        if data.len() != expected {
            return Err(ImgError::malformed_bounds(
                "JPEG encoder input byte length mismatch",
                None,
                expected_u64,
                data.len() as u64,
            ));
        }

        let icc = spec.color.icc_profile.as_deref().filter(|b| !b.is_empty());
        let exif = spec
            .exif
            .as_deref()
            .filter(|b| !strip_exif_prefix(b).is_empty());
        let orientation = spec.orientation;
        let has_exif = exif.is_some() || orientation.is_some_and(|o| !o.is_identity());
        let has_metadata = icc.is_some() || has_exif || gain_map.is_some();
        if has_metadata {
            precheck_metadata(icc, exif, has_exif, gain_map, budget)?;
        }

        let is_gray = in_channels == 1;
        let framing_bytes = if is_gray {
            GRAY_FRAMING_BYTES
        } else {
            COLOR_FRAMING_BYTES
        };
        budget.check_alloc_bytes(framing_bytes)?;
        let out_channels = if is_gray { 1u64 } else { 3u64 };
        let cap_limit = budget
            .max_live_bytes
            .min(budget.max_total_bytes)
            .min(isize::MAX as u64);
        let est_cap = framing_bytes
            .saturating_add(pixels.saturating_mul(out_channels) / 4)
            .max(framing_bytes + 64)
            .min(cap_limit);
        let init_cap = if budget.check_alloc_bytes(est_cap).is_ok() {
            est_cap
        } else {
            framing_bytes
        };
        let init_cap_usize = usize::try_from(init_cap)
            .map_err(|_| ImgError::overflow("jpeg_encode_init_usize", Some(init_cap), None))?;
        let mut out = Vec::with_capacity(init_cap_usize);

        let luma_qt = scale_qtable(&ANNEX_K_LUMA_QTABLE, opts.quality);
        let luma_tables = CompTables::new(
            &luma_qt,
            &ANNEX_K_LUMA_DC_BITS,
            &ANNEX_K_LUMA_DC_VALS,
            &ANNEX_K_LUMA_AC_BITS,
            &ANNEX_K_LUMA_AC_VALS,
        );

        let w = usize::from(width_u16);
        let h = usize::from(height_u16);

        // SOI + JFIF APP0
        out.extend_from_slice(&[0xFF, 0xD8]);
        write_app_segment(&mut out, 0xE0, &[], JFIF_APP0_PAYLOAD);

        if is_gray {
            write_dqt(&mut out, 0, &luma_qt);
            write_sof0(&mut out, width_u16, height_u16, &[(1, 0x11, 0)]);
            write_dht(&mut out, 0, 0, &ANNEX_K_LUMA_DC_BITS, &ANNEX_K_LUMA_DC_VALS);
            write_dht(&mut out, 1, 0, &ANNEX_K_LUMA_AC_BITS, &ANNEX_K_LUMA_AC_VALS);
            write_sos(&mut out, &[(1, 0x00)]);
            debug_assert_eq!(out.len() as u64, framing_bytes - 2);

            let mut bw = JpegBitWriter::new(&mut out, budget);
            encode_gray_mcus(&mut bw, data, w, h, &luma_tables)?;
            bw.finish_eoi()?;
        } else {
            let chroma_qt = scale_qtable(&ANNEX_K_CHROMA_QTABLE, opts.quality);
            let chroma_tables = CompTables::new(
                &chroma_qt,
                &ANNEX_K_CHROMA_DC_BITS,
                &ANNEX_K_CHROMA_DC_VALS,
                &ANNEX_K_CHROMA_AC_BITS,
                &ANNEX_K_CHROMA_AC_VALS,
            );
            let y_hv = match opts.subsampling {
                JpegSubsampling::S444 => 0x11,
                JpegSubsampling::S420 => 0x22,
            };
            write_dqt(&mut out, 0, &luma_qt);
            write_dqt(&mut out, 1, &chroma_qt);
            write_sof0(
                &mut out,
                width_u16,
                height_u16,
                &[(1, y_hv, 0), (2, 0x11, 1), (3, 0x11, 1)],
            );
            write_dht(&mut out, 0, 0, &ANNEX_K_LUMA_DC_BITS, &ANNEX_K_LUMA_DC_VALS);
            write_dht(&mut out, 1, 0, &ANNEX_K_LUMA_AC_BITS, &ANNEX_K_LUMA_AC_VALS);
            write_dht(
                &mut out,
                0,
                1,
                &ANNEX_K_CHROMA_DC_BITS,
                &ANNEX_K_CHROMA_DC_VALS,
            );
            write_dht(
                &mut out,
                1,
                1,
                &ANNEX_K_CHROMA_AC_BITS,
                &ANNEX_K_CHROMA_AC_VALS,
            );
            write_sos(&mut out, &[(1, 0x00), (2, 0x11), (3, 0x11)]);
            debug_assert_eq!(out.len() as u64, framing_bytes - 2);

            let raster = ColorRaster {
                data,
                width: w,
                height: h,
                stride: w * in_channels,
                channels: in_channels,
            };
            let mut bw = JpegBitWriter::new(&mut out, budget);
            match opts.subsampling {
                JpegSubsampling::S444 => {
                    encode_ycbcr_444_mcus(&mut bw, &raster, &luma_tables, &chroma_tables)?;
                }
                JpegSubsampling::S420 => {
                    encode_ycbcr_420_mcus(&mut bw, &raster, &luma_tables, &chroma_tables)?;
                }
            }
            bw.finish_eoi()?;
        }

        if !has_metadata {
            return Ok(out);
        }
        out.shrink_to_fit();
        embed_jpeg_metadata(
            &out,
            &JpegMetadata {
                icc_profile: icc,
                exif,
                orientation,
                gain_map,
            },
            budget,
        )
    }

    /// Fail fast on obviously oversized or incompatible metadata before allocating or encoding
    /// the primary JPEG bitstream; [`embed_jpeg_metadata`] enforces the full remux contract.
    fn precheck_metadata(
        icc: Option<&[u8]>,
        exif: Option<&[u8]>,
        has_exif: bool,
        gain_map: Option<&GainMap>,
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        let mut pre_meta = 0u64;
        if let Some(icc_bytes) = icc {
            if icc_bytes.len() > JPEG_ICC_MAX_TOTAL_BYTES {
                return Err(ImgError::malformed_bounds(
                    "ICC profile exceeds JPEG 255-chunk APP2 limit",
                    None,
                    JPEG_ICC_MAX_TOTAL_BYTES as u64,
                    icc_bytes.len() as u64,
                ));
            }
            let chunks = icc_bytes.len().div_ceil(JPEG_ICC_MAX_CHUNK_BYTES);
            pre_meta = pre_meta
                .checked_add((icc_bytes.len() + chunks * 14) as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_encode_icc_bytes", None, None))?;
        }
        if let Some(exif_bytes) = exif {
            budget.check_metadata_bytes(exif_bytes.len() as u64)?;
            let stripped = strip_exif_prefix(exif_bytes);
            let max_exif = JPEG_MAX_SEGMENT_PAYLOAD - JPEG_EXIF_PREFIX.len();
            if stripped.len() > max_exif {
                return Err(ImgError::malformed_bounds(
                    "EXIF payload exceeds single JPEG APP1 segment limit",
                    None,
                    max_exif as u64,
                    stripped.len() as u64,
                ));
            }
            pre_meta = pre_meta
                .checked_add(stripped.len() as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_encode_exif_bytes", None, None))?;
        } else if has_exif {
            pre_meta = pre_meta
                .checked_add((26 + JPEG_EXIF_PREFIX.len()) as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_encode_exif_bytes", None, None))?;
        }
        if let Some(gm) = gain_map {
            if gm.image_format != GainMapImageFormat::Jpeg {
                return Err(ImgError::unsupported(
                    format!(
                        "cannot embed {:?} gain-map bitstream into a JPEG container",
                        gm.image_format
                    ),
                    None,
                ));
            }
            budget.check_chunk_bytes(gm.image_data.len() as u64)?;
            if let Some(ref iso) = gm.iso_21496 {
                let _ = parse_iso_21496_1(iso)?;
            }
        }
        budget.check_metadata_bytes(pre_meta)
    }

    struct ColorRaster<'a> {
        data: &'a [u8],
        width: usize,
        height: usize,
        stride: usize,
        channels: usize,
    }

    struct CompTables {
        inv_q_zz: [f64; 64],
        dc_lut: [(u8, u16); 256],
        ac_lut: [(u8, u16); 256],
    }

    impl CompTables {
        fn new(
            qt: &[u8; 64],
            dc_bits: &[u8; 16],
            dc_vals: &[u8],
            ac_bits: &[u8; 16],
            ac_vals: &[u8],
        ) -> Self {
            let mut inv_q_zz = [0.0f64; 64];
            for (zi, &ri) in ZIGZAG.iter().enumerate() {
                inv_q_zz[zi] = 1.0 / f64::from(qt[ri]);
            }
            Self {
                inv_q_zz,
                dc_lut: build_huff_lut(dc_bits, dc_vals),
                ac_lut: build_huff_lut(ac_bits, ac_vals),
            }
        }
    }

    #[inline]
    fn rgb_to_y_shifted(r: f64, g: f64, b: f64) -> f64 {
        0.299 * r + 0.587 * g + 0.114 * b - 128.0
    }

    #[inline]
    fn rgb_to_cb_cr_shifted(r: f64, g: f64, b: f64) -> (f64, f64) {
        let cb = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
        let cr = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
        (cb, cr)
    }

    #[inline]
    fn read_rgb(row: &[u8], x: usize, channels: usize) -> (f64, f64, f64) {
        let off = x * channels;
        (
            f64::from(row[off]),
            f64::from(row[off + 1]),
            f64::from(row[off + 2]),
        )
    }

    fn encode_gray_mcus(
        bw: &mut JpegBitWriter<'_>,
        data: &[u8],
        width: usize,
        height: usize,
        luma: &CompTables,
    ) -> ImgResult<()> {
        let mcu_cols = width.div_ceil(8);
        let mcu_rows = height.div_ceil(8);
        let mut dc_pred = 0i32;
        let mut block = [0.0f64; 64];
        for my in 0..mcu_rows {
            let base_y = my * 8;
            for mx in 0..mcu_cols {
                let base_x = mx * 8;
                for py in 0..8 {
                    let sy = (base_y + py).min(height - 1);
                    let row = &data[sy * width..];
                    for px in 0..8 {
                        let sx = (base_x + px).min(width - 1);
                        block[py * 8 + px] = f64::from(row[sx]) - 128.0;
                    }
                }
                encode_block(bw, &block, luma, &mut dc_pred)?;
            }
        }
        Ok(())
    }

    fn encode_ycbcr_444_mcus(
        bw: &mut JpegBitWriter<'_>,
        raster: &ColorRaster<'_>,
        luma: &CompTables,
        chroma: &CompTables,
    ) -> ImgResult<()> {
        let mcu_cols = raster.width.div_ceil(8);
        let mcu_rows = raster.height.div_ceil(8);
        let mut dc_pred = [0i32; 3];
        let mut y_block = [0.0f64; 64];
        let mut cb_block = [0.0f64; 64];
        let mut cr_block = [0.0f64; 64];
        for my in 0..mcu_rows {
            let base_y = my * 8;
            for mx in 0..mcu_cols {
                let base_x = mx * 8;
                for py in 0..8 {
                    let sy = (base_y + py).min(raster.height - 1);
                    let row = &raster.data[sy * raster.stride..];
                    for px in 0..8 {
                        let sx = (base_x + px).min(raster.width - 1);
                        let (r, g, b) = read_rgb(row, sx, raster.channels);
                        let idx = py * 8 + px;
                        y_block[idx] = rgb_to_y_shifted(r, g, b);
                        let (cb, cr) = rgb_to_cb_cr_shifted(r, g, b);
                        cb_block[idx] = cb;
                        cr_block[idx] = cr;
                    }
                }
                encode_block(bw, &y_block, luma, &mut dc_pred[0])?;
                encode_block(bw, &cb_block, chroma, &mut dc_pred[1])?;
                encode_block(bw, &cr_block, chroma, &mut dc_pred[2])?;
            }
        }
        Ok(())
    }

    fn encode_ycbcr_420_mcus(
        bw: &mut JpegBitWriter<'_>,
        raster: &ColorRaster<'_>,
        luma: &CompTables,
        chroma: &CompTables,
    ) -> ImgResult<()> {
        let mcu_cols = raster.width.div_ceil(16);
        let mcu_rows = raster.height.div_ceil(16);
        let mut dc_pred = [0i32; 3];
        let mut y_blocks = [[0.0f64; 64]; 4];
        let mut cb_block = [0.0f64; 64];
        let mut cr_block = [0.0f64; 64];
        for my in 0..mcu_rows {
            let base_y = my * 16;
            for mx in 0..mcu_cols {
                let base_x = mx * 16;
                for cy in 0..8 {
                    let sy0 = (base_y + cy * 2).min(raster.height - 1);
                    let sy1 = (base_y + cy * 2 + 1).min(raster.height - 1);
                    let row0 = &raster.data[sy0 * raster.stride..];
                    let row1 = &raster.data[sy1 * raster.stride..];
                    let by = cy >> 2;
                    let ly = (cy & 3) * 2;
                    for cx in 0..8 {
                        let sx0 = (base_x + cx * 2).min(raster.width - 1);
                        let sx1 = (base_x + cx * 2 + 1).min(raster.width - 1);
                        let (r00, g00, b00) = read_rgb(row0, sx0, raster.channels);
                        let (r01, g01, b01) = read_rgb(row0, sx1, raster.channels);
                        let (r10, g10, b10) = read_rgb(row1, sx0, raster.channels);
                        let (r11, g11, b11) = read_rgb(row1, sx1, raster.channels);

                        let bx = cx >> 2;
                        let lx = (cx & 3) * 2;
                        let blk = &mut y_blocks[by * 2 + bx];
                        blk[ly * 8 + lx] = rgb_to_y_shifted(r00, g00, b00);
                        blk[ly * 8 + lx + 1] = rgb_to_y_shifted(r01, g01, b01);
                        blk[(ly + 1) * 8 + lx] = rgb_to_y_shifted(r10, g10, b10);
                        blk[(ly + 1) * 8 + lx + 1] = rgb_to_y_shifted(r11, g11, b11);

                        let r_avg = 0.25 * (r00 + r01 + r10 + r11);
                        let g_avg = 0.25 * (g00 + g01 + g10 + g11);
                        let b_avg = 0.25 * (b00 + b01 + b10 + b11);
                        let (cb, cr) = rgb_to_cb_cr_shifted(r_avg, g_avg, b_avg);
                        cb_block[cy * 8 + cx] = cb;
                        cr_block[cy * 8 + cx] = cr;
                    }
                }
                for blk in &y_blocks {
                    encode_block(bw, blk, luma, &mut dc_pred[0])?;
                }
                encode_block(bw, &cb_block, chroma, &mut dc_pred[1])?;
                encode_block(bw, &cr_block, chroma, &mut dc_pred[2])?;
            }
        }
        Ok(())
    }

    fn write_dqt(out: &mut Vec<u8>, dest: u8, qt: &[u8; 64]) {
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, dest]); // Pq = 0 (8-bit), Tq = dest
        for &ri in &ZIGZAG {
            out.push(qt[ri]);
        }
    }

    fn write_sof0(out: &mut Vec<u8>, width: u16, height: u16, comps: &[(u8, u8, u8)]) {
        let seg_len = (8 + 3 * comps.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xC0]);
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.push(8); // P = 8-bit sample precision
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.push(comps.len() as u8);
        for &(id, hv, tq) in comps {
            out.extend_from_slice(&[id, hv, tq]);
        }
    }

    fn write_dht(out: &mut Vec<u8>, class: u8, dest: u8, bits: &[u8; 16], vals: &[u8]) {
        let seg_len = (2 + 1 + 16 + vals.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.push((class << 4) | dest);
        out.extend_from_slice(bits);
        out.extend_from_slice(vals);
    }

    fn write_sos(out: &mut Vec<u8>, comps: &[(u8, u8)]) {
        let seg_len = (6 + 2 * comps.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xDA]);
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.push(comps.len() as u8);
        for &(id, td_ta) in comps {
            out.extend_from_slice(&[id, td_ta]);
        }
        out.extend_from_slice(&[0, 63, 0]); // Ss = 0, Se = 63, Ah/Al = 0
    }

    fn scale_qtable(base: &[u8; 64], quality: u8) -> [u8; 64] {
        debug_assert!((1..=100).contains(&quality));
        let q = u32::from(quality);
        let scale = if q < 50 { 5000 / q } else { 200 - q * 2 };
        let mut out = [1u8; 64];
        for (dst, &src) in out.iter_mut().zip(base.iter()) {
            *dst = ((u32::from(src) * scale + 50) / 100).clamp(1, 255) as u8;
        }
        out
    }

    fn build_huff_lut(bits: &[u8; 16], vals: &[u8]) -> [(u8, u16); 256] {
        let mut lut = [(0u8, 0u16); 256];
        let mut code = 0u32;
        let mut vi = 0usize;
        for (len_idx, &count) in bits.iter().enumerate() {
            let len = (len_idx + 1) as u8;
            for _ in 0..count {
                debug_assert!(code < (1u32 << len) - 1);
                lut[usize::from(vals[vi])] = (len, code as u16);
                code += 1;
                vi += 1;
            }
            code <<= 1;
        }
        debug_assert_eq!(vi, vals.len());
        lut
    }

    /// Exact 1D orthonormal 8-point DCT-II (`0.5 * C(u) * sum_n x[n] cos((2n+1) u pi / 16)`)
    /// factored via even/odd symmetry.
    #[inline]
    fn fdct_1d(x: [f64; 8]) -> [f64; 8] {
        const C1: f64 = 0.490_392_640_201_615_2;
        const C2: f64 = 0.461_939_766_255_643_37;
        const C3: f64 = 0.415_734_806_151_272_6;
        const C4: f64 = 0.5 * std::f64::consts::FRAC_1_SQRT_2;
        const C5: f64 = 0.277_785_116_509_801_14;
        const C6: f64 = 0.191_341_716_182_544_92;
        const C7: f64 = 0.097_545_161_008_064_17;

        let e0 = x[0] + x[7];
        let e1 = x[1] + x[6];
        let e2 = x[2] + x[5];
        let e3 = x[3] + x[4];
        let o0 = x[0] - x[7];
        let o1 = x[1] - x[6];
        let o2 = x[2] - x[5];
        let o3 = x[3] - x[4];

        let ee0 = e0 + e3;
        let ee1 = e1 + e2;
        let eo0 = e0 - e3;
        let eo1 = e1 - e2;

        [
            C4 * (ee0 + ee1),
            C1 * o0 + C3 * o1 + C5 * o2 + C7 * o3,
            C2 * eo0 + C6 * eo1,
            C3 * o0 - C7 * o1 - C1 * o2 - C5 * o3,
            C4 * (ee0 - ee1),
            C5 * o0 - C1 * o1 + C7 * o2 + C3 * o3,
            C6 * eo0 - C2 * eo1,
            C7 * o0 - C5 * o1 + C3 * o2 - C1 * o3,
        ]
    }

    /// Separable 8x8 FDCT-II (ITU-T T.81 A.3.3), quantization, and zigzag reorder.
    ///
    /// DC is clamped to `[-1024, 1023]` so any consecutive `DIFF = DC - PRED` stays within
    /// `[-2047, 2047]` (Table F.1, `SSSS` in `0..=11`). AC coefficients are clamped to
    /// `[-1023, 1023]` (Table F.2, baseline `SSSS` in `1..=10`).
    fn fdct_and_quantize(block: &[f64; 64], inv_q_zz: &[f64; 64]) -> [i32; 64] {
        let mut tmp = [0.0f64; 64];
        for (src_row, dst_row) in block
            .as_chunks::<8>()
            .0
            .iter()
            .zip(tmp.as_chunks_mut::<8>().0)
        {
            *dst_row = fdct_1d(*src_row);
        }
        let mut dct = [0.0f64; 64];
        for u in 0..8 {
            let col = fdct_1d([
                tmp[u],
                tmp[8 + u],
                tmp[16 + u],
                tmp[24 + u],
                tmp[32 + u],
                tmp[40 + u],
                tmp[48 + u],
                tmp[56 + u],
            ]);
            for v in 0..8 {
                dct[v * 8 + u] = col[v];
            }
        }
        let mut zz = [0i32; 64];
        zz[0] = (dct[0] * inv_q_zz[0]).round().clamp(-1024.0, 1023.0) as i32;
        for zi in 1..64 {
            zz[zi] = (dct[ZIGZAG[zi]] * inv_q_zz[zi])
                .round()
                .clamp(-1023.0, 1023.0) as i32;
        }
        zz
    }

    #[inline]
    fn coeff_bits(v: i32) -> (u8, u16) {
        debug_assert!(v != 0 && (-2047..=2047).contains(&v));
        let abs = v.unsigned_abs() as u16;
        let len = (16 - abs.leading_zeros()) as u8;
        let mask = (1u16 << len) - 1;
        let val = if v < 0 {
            (v - 1) as u16 & mask
        } else {
            v as u16 & mask
        };
        (len, val)
    }

    fn encode_block(
        bw: &mut JpegBitWriter<'_>,
        block: &[f64; 64],
        tables: &CompTables,
        dc_pred: &mut i32,
    ) -> ImgResult<()> {
        let zz = fdct_and_quantize(block, &tables.inv_q_zz);

        // DC differential coding (ITU-T T.81 F.1.2.1).
        let diff = (zz[0] - *dc_pred).clamp(-2047, 2047);
        *dc_pred = zz[0];
        if diff == 0 {
            let (hlen, hcode) = tables.dc_lut[0];
            debug_assert!(hlen > 0);
            bw.write_bits(hcode, hlen)?;
        } else {
            let (len, bits) = coeff_bits(diff);
            let (hlen, hcode) = tables.dc_lut[usize::from(len)];
            debug_assert!(hlen > 0);
            bw.write_bits(hcode, hlen)?;
            bw.write_bits(bits, len)?;
        }

        // AC run-length coding (ITU-T T.81 F.1.2.2).
        let mut zeros = 0u8;
        for &c in &zz[1..] {
            if c == 0 {
                zeros += 1;
            } else {
                while zeros >= 16 {
                    let (hlen, hcode) = tables.ac_lut[0xF0];
                    debug_assert!(hlen > 0);
                    bw.write_bits(hcode, hlen)?;
                    zeros -= 16;
                }
                let (len, bits) = coeff_bits(c);
                let sym = (zeros << 4) | len;
                let (hlen, hcode) = tables.ac_lut[usize::from(sym)];
                debug_assert!(hlen > 0);
                bw.write_bits(hcode, hlen)?;
                bw.write_bits(bits, len)?;
                zeros = 0;
            }
        }
        if zeros > 0 {
            let (hlen, hcode) = tables.ac_lut[0x00];
            debug_assert!(hlen > 0);
            bw.write_bits(hcode, hlen)?;
        }
        Ok(())
    }

    struct JpegBitWriter<'a> {
        out: &'a mut Vec<u8>,
        budget: &'a ResourceBudget,
        acc: u32,
        bits: u8,
    }

    impl<'a> JpegBitWriter<'a> {
        fn new(out: &'a mut Vec<u8>, budget: &'a ResourceBudget) -> Self {
            Self {
                out,
                budget,
                acc: 0,
                bits: 0,
            }
        }

        #[cold]
        fn grow(&mut self, additional: usize) -> ImgResult<()> {
            let required = (self.out.len() as u64)
                .checked_add(additional as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_encode_output_bytes", None, None))?;
            self.budget.check_alloc_bytes(required)?;
            let max_vec = isize::MAX as u64;
            if required > max_vec {
                return Err(ImgError::overflow(
                    "jpeg_encode_output_capacity",
                    Some(required),
                    None,
                ));
            }
            let cap_limit = self
                .budget
                .max_live_bytes
                .min(self.budget.max_total_bytes)
                .min(max_vec);
            let doubled = (self.out.capacity().max(64) as u64)
                .saturating_mul(2)
                .max(required)
                .min(cap_limit);
            let target = if self.budget.check_alloc_bytes(doubled).is_ok() {
                doubled
            } else {
                required
            };
            let target_usize = usize::try_from(target)
                .map_err(|_| ImgError::overflow("jpeg_encode_output_usize", Some(target), None))?;
            self.out.reserve_exact(target_usize - self.out.len());
            Ok(())
        }

        #[inline]
        fn push_raw_byte(&mut self, byte: u8) -> ImgResult<()> {
            if self.out.len() == self.out.capacity() {
                self.grow(1)?;
            }
            self.out.push(byte);
            Ok(())
        }

        #[inline]
        fn write_bits(&mut self, code: u16, len: u8) -> ImgResult<()> {
            debug_assert!((1..=16).contains(&len));
            self.acc = (self.acc << len) | u32::from(code);
            self.bits += len;
            while self.bits >= 8 {
                self.bits -= 8;
                let byte = ((self.acc >> self.bits) & 0xFF) as u8;
                self.push_raw_byte(byte)?;
                if byte == 0xFF {
                    self.push_raw_byte(0x00)?;
                }
            }
            Ok(())
        }

        /// Pad any trailing partial byte with `1`-bits (ITU-T T.81 F.1.2.3, byte-stuffing
        /// `0xFF` -> `0xFF 0x00`) and append the `EOI` marker (`0xFF 0xD9`).
        fn finish_eoi(&mut self) -> ImgResult<()> {
            if self.bits > 0 {
                let pad = 8 - self.bits;
                let pad_bits = (1u16 << pad) - 1;
                self.write_bits(pad_bits, pad)?;
            }
            self.push_raw_byte(0xFF)?;
            self.push_raw_byte(0xD9)
        }
    }

    // ITU-T T.81 Figure A.6 zigzag sequence of quantized DCT coefficients (natural-order index).
    #[rustfmt::skip]
    const ZIGZAG: [usize; 64] = [
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    ];

    // ITU-T T.81 Table K.1: luminance quantization table (natural order).
    #[rustfmt::skip]
    const ANNEX_K_LUMA_QTABLE: [u8; 64] = [
        16,  11,  10,  16,  24,  40,  51,  61,
        12,  12,  14,  19,  26,  58,  60,  55,
        14,  13,  16,  24,  40,  57,  69,  56,
        14,  17,  22,  29,  51,  87,  80,  62,
        18,  22,  37,  56,  68, 109, 103,  77,
        24,  35,  55,  64,  81, 104, 113,  92,
        49,  64,  78,  87, 103, 121, 120, 101,
        72,  92,  95,  98, 112, 100, 103,  99,
    ];

    // ITU-T T.81 Table K.2: chrominance quantization table (natural order).
    #[rustfmt::skip]
    const ANNEX_K_CHROMA_QTABLE: [u8; 64] = [
        17,  18,  24,  47,  99,  99,  99,  99,
        18,  21,  26,  66,  99,  99,  99,  99,
        24,  26,  56,  99,  99,  99,  99,  99,
        47,  66,  99,  99,  99,  99,  99,  99,
        99,  99,  99,  99,  99,  99,  99,  99,
        99,  99,  99,  99,  99,  99,  99,  99,
        99,  99,  99,  99,  99,  99,  99,  99,
        99,  99,  99,  99,  99,  99,  99,  99,
    ];

    // ITU-T T.81 Tables K.3–K.6: standard baseline DC/AC Huffman tables.
    const ANNEX_K_LUMA_DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    const ANNEX_K_LUMA_DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    const ANNEX_K_CHROMA_DC_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
    const ANNEX_K_CHROMA_DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    const ANNEX_K_LUMA_AC_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
    const ANNEX_K_LUMA_AC_VALS: [u8; 162] = [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
        0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52,
        0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25,
        0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45,
        0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64,
        0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83,
        0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
        0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
        0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3,
        0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8,
        0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
    ];
    const ANNEX_K_CHROMA_AC_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
    const ANNEX_K_CHROMA_AC_VALS: [u8; 162] = [
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61,
        0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33,
        0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18,
        0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44,
        0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63,
        0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A,
        0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
        0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
        0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA,
        0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7,
        0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
    ];

    #[cfg(test)]
    mod tests {
        use libimg_core::BudgetKind;

        use super::*;

        #[test]
        fn fdct_1d_matches_direct_cosine_definition() {
            let input = [-128.0, 42.5, -17.25, 127.0, 0.0, -99.0, 63.75, 11.0];
            let got = fdct_1d(input);
            for (u, &g) in got.iter().enumerate() {
                let cu = if u == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                let mut expected = 0.0;
                for (n, &xn) in input.iter().enumerate() {
                    expected += xn * (((2 * n + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos();
                }
                expected *= 0.5 * cu;
                assert!(
                    (g - expected).abs() < 1e-11,
                    "u={u}: got={g} expected={expected}"
                );
            }
        }

        #[test]
        fn annex_k_tables_and_quality_scaling_are_valid() {
            // Zigzag is a bijection over 0..64.
            let mut seen_zz = [false; 64];
            for &idx in &ZIGZAG {
                assert!(!seen_zz[idx]);
                seen_zz[idx] = true;
            }

            // Quality scaling anchors: Q1 -> 255, Q50 -> exact K.1/K.2, Q100 -> 1, monotonic.
            assert_eq!(scale_qtable(&ANNEX_K_LUMA_QTABLE, 1), [255; 64]);
            assert_eq!(scale_qtable(&ANNEX_K_CHROMA_QTABLE, 1), [255; 64]);
            assert_eq!(scale_qtable(&ANNEX_K_LUMA_QTABLE, 50), ANNEX_K_LUMA_QTABLE);
            assert_eq!(
                scale_qtable(&ANNEX_K_CHROMA_QTABLE, 50),
                ANNEX_K_CHROMA_QTABLE
            );
            assert_eq!(scale_qtable(&ANNEX_K_LUMA_QTABLE, 100), [1; 64]);
            assert_eq!(scale_qtable(&ANNEX_K_CHROMA_QTABLE, 100), [1; 64]);
            for q in 1..100u8 {
                let lo = scale_qtable(&ANNEX_K_LUMA_QTABLE, q);
                let hi = scale_qtable(&ANNEX_K_LUMA_QTABLE, q + 1);
                assert!(lo.iter().zip(hi).all(|(&a, b)| a >= b), "q={q}");
                let clo = scale_qtable(&ANNEX_K_CHROMA_QTABLE, q);
                let chi = scale_qtable(&ANNEX_K_CHROMA_QTABLE, q + 1);
                assert!(clo.iter().zip(chi).all(|(&a, b)| a >= b), "chroma q={q}");
            }

            // Huffman tables: exact counts, Kraft sum < 65536 (no all-ones code), full symbol set.
            let check_kraft = |bits: &[u8; 16], vals: &[u8]| {
                let total: usize = bits.iter().map(|&b| usize::from(b)).sum();
                assert_eq!(total, vals.len());
                let kraft: u32 = bits
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| u32::from(c) << (15 - i))
                    .sum();
                assert!(kraft < 65_536, "kraft={kraft}");
                let lut = build_huff_lut(bits, vals);
                let mut seen = [false; 256];
                for &v in vals {
                    assert!(!seen[usize::from(v)], "duplicate symbol {v:#04x}");
                    seen[usize::from(v)] = true;
                    let (len, code) = lut[usize::from(v)];
                    assert!((1..=16).contains(&len));
                    assert!(u32::from(code) < (1u32 << len) - 1);
                }
                seen
            };

            for (bits, vals) in [
                (&ANNEX_K_LUMA_DC_BITS, &ANNEX_K_LUMA_DC_VALS[..]),
                (&ANNEX_K_CHROMA_DC_BITS, &ANNEX_K_CHROMA_DC_VALS[..]),
            ] {
                let seen = check_kraft(bits, vals);
                for (s, &present) in seen[..=11].iter().enumerate() {
                    assert!(present, "missing DC category {s}");
                }
            }
            for (bits, vals) in [
                (&ANNEX_K_LUMA_AC_BITS, &ANNEX_K_LUMA_AC_VALS[..]),
                (&ANNEX_K_CHROMA_AC_BITS, &ANNEX_K_CHROMA_AC_VALS[..]),
            ] {
                let seen = check_kraft(bits, vals);
                assert!(seen[0x00] && seen[0xF0]);
                for r in 0..=15usize {
                    for s in 1..=10usize {
                        assert!(seen[(r << 4) | s], "missing AC symbol r={r} s={s}");
                    }
                }
            }
        }

        #[test]
        fn bit_writer_stuffs_ff_including_padded_tail_and_respects_budget() {
            let budget = ResourceBudget::default();
            let mut out = Vec::new();
            let mut bw = JpegBitWriter::new(&mut out, &budget);
            // 0xFF byte, then 3 leading 1-bits padded with 5 trailing 1-bits -> second 0xFF 0x00.
            bw.write_bits(0xFF, 8).unwrap();
            bw.write_bits(0b111, 3).unwrap();
            bw.finish_eoi().unwrap();
            assert_eq!(out, [0xFF, 0x00, 0xFF, 0x00, 0xFF, 0xD9]);

            let tight = ResourceBudget {
                max_live_bytes: 5,
                ..ResourceBudget::default()
            };
            let mut out_tight = Vec::new();
            let mut bw_tight = JpegBitWriter::new(&mut out_tight, &tight);
            bw_tight.write_bits(0xFF, 8).unwrap();
            bw_tight.write_bits(0b111, 3).unwrap();
            let err = bw_tight.finish_eoi().unwrap_err();
            assert!(matches!(
                err,
                ImgError::BudgetExceeded {
                    kind: BudgetKind::LiveBytes,
                    ..
                }
            ));
            assert!(out_tight.capacity() <= 5);
        }

        #[test]
        fn fdct_quantize_clamps_dc_and_ac_to_baseline_categories() {
            let inv_q = [1.0f64; 64];
            let lo = fdct_and_quantize(&[-10_000.0; 64], &inv_q);
            let hi = fdct_and_quantize(&[10_000.0; 64], &inv_q);
            assert_eq!(lo[0], -1024);
            assert_eq!(hi[0], 1023);
            assert_eq!(coeff_bits(hi[0] - lo[0]), (11, 2047));
            assert_eq!(coeff_bits(lo[0] - hi[0]), (11, 0));

            let mut impulse = [0.0f64; 64];
            impulse[0] = 200_000.0;
            let zz = fdct_and_quantize(&impulse, &inv_q);
            assert!(zz[1..].iter().all(|&c| c == 1023));
            impulse[0] = -200_000.0;
            let zz_neg = fdct_and_quantize(&impulse, &inv_q);
            assert!(zz_neg[1..].iter().all(|&c| c == -1023));
            assert_eq!(coeff_bits(1023), (10, 1023));
            assert_eq!(coeff_bits(-1023), (10, 0));
        }
    }
}

#[cfg(test)]
mod slice_zreader_tests {
    use super::*;
    use zune_core::bytestream::ZCursor;

    #[test]
    fn slice_zreader_matches_zcursor_and_handles_boundaries() {
        let data = b"\xFF\xD8\x11\x22\x33\x44\xFF\xD9";
        let mut s = SliceZReader::new(data);
        let mut z = ZCursor::new(data.as_slice());

        assert_eq!(s.is_eof().unwrap(), z.is_eof().unwrap());
        assert_eq!(s.read_byte_no_error(), z.read_byte_no_error());
        assert_eq!(s.z_position().unwrap(), z.z_position().unwrap());

        let (mut sb, mut zb) = ([0u8; 4], [0u8; 4]);
        s.peek_exact_bytes(&mut sb).unwrap();
        z.peek_exact_bytes(&mut zb).unwrap();
        assert_eq!(sb, zb);
        assert_eq!(s.z_position().unwrap(), 1);

        s.read_exact_bytes(&mut sb).unwrap();
        z.read_exact_bytes(&mut zb).unwrap();
        assert_eq!(sb, zb);
        assert_eq!(s.z_position().unwrap(), 5);

        // Short exact read/peek must leave position unchanged and report (avail, requested).
        assert!(matches!(
            s.peek_exact_bytes(&mut sb),
            Err(ZByteIoError::NotEnoughBytes(3, 4))
        ));
        assert!(matches!(
            s.read_exact_bytes(&mut sb),
            Err(ZByteIoError::NotEnoughBytes(3, 4))
        ));
        assert!(matches!(
            z.read_exact_bytes(&mut zb),
            Err(ZByteIoError::NotEnoughBytes(3, 4))
        ));
        assert_eq!(s.z_position().unwrap(), z.z_position().unwrap());

        // Short peek_bytes / read_bytes and EOF read_byte_no_error.
        let (mut sp, mut zp) = ([0xAAu8; 4], [0xAAu8; 4]);
        assert_eq!(s.peek_bytes(&mut sp).unwrap(), 3);
        assert_eq!(z.peek_bytes(&mut zp).unwrap(), 3);
        assert_eq!(sp, zp);
        assert_eq!(s.read_bytes(&mut sp).unwrap(), 3);
        assert_eq!(z.read_bytes(&mut zp).unwrap(), 3);
        assert!(s.is_eof().unwrap());
        assert_eq!(s.read_byte_no_error(), z.read_byte_no_error());
        assert_eq!(s.z_position().unwrap(), z.z_position().unwrap());

        // Seek Start / Current / End / negative / past-EOF + read_remaining.
        assert_eq!(
            s.z_seek(ZSeekFrom::End(-2)).unwrap(),
            z.z_seek(ZSeekFrom::End(-2)).unwrap()
        );
        assert_eq!(
            s.z_seek(ZSeekFrom::Current(-1)).unwrap(),
            z.z_seek(ZSeekFrom::Current(-1)).unwrap()
        );
        assert!(s.z_seek(ZSeekFrom::Current(-100)).is_err());
        assert!(z.z_seek(ZSeekFrom::Current(-100)).is_err());
        assert_eq!(s.z_position().unwrap(), z.z_position().unwrap());

        let (mut sr, mut zr) = (Vec::new(), Vec::new());
        assert_eq!(
            s.read_remaining(&mut sr).unwrap(),
            z.read_remaining(&mut zr).unwrap()
        );
        assert_eq!(sr, zr);

        // Past-EOF (including usize::MAX) must not overflow on reads/peeks/seeks,
        // and empty exact reads/peeks match ZCursor by returning Ok(()).
        let past_eof = (data.len() + 1) as u64;
        assert_eq!(
            s.z_seek(ZSeekFrom::Start(past_eof)).unwrap(),
            z.z_seek(ZSeekFrom::Start(past_eof)).unwrap()
        );
        s.peek_exact_bytes(&mut []).unwrap();
        z.peek_exact_bytes(&mut []).unwrap();
        s.read_exact_bytes(&mut []).unwrap();
        z.read_exact_bytes(&mut []).unwrap();
        assert_eq!(s.z_position().unwrap(), past_eof);

        assert_eq!(
            s.z_seek(ZSeekFrom::Start(usize::MAX as u64)).unwrap(),
            usize::MAX as u64
        );
        assert!(s.is_eof().unwrap());
        assert_eq!(s.read_byte_no_error(), 0);
        assert_eq!(s.read_bytes(&mut sp).unwrap(), 0);
        s.peek_exact_bytes(&mut []).unwrap();
        s.read_exact_bytes(&mut []).unwrap();
        assert_eq!(s.z_position().unwrap(), usize::MAX as u64);
        assert!(matches!(
            s.read_exact_bytes(&mut sp),
            Err(ZByteIoError::NotEnoughBytes(0, 4))
        ));
        assert_eq!(s.read_remaining(&mut sr).unwrap(), 0);
        assert!(s.z_seek(ZSeekFrom::Current(1)).is_err());
    }
}
