//! `MetadataPolicy` EXIF/gain-map redaction and policy-aware export helpers.
//!
//! Supports `KeepAll`, `WebSafe`, and `StripAllExceptColor` across JPEG, PNG,
//! WebP, AVIF, JXL, and TIFF (including optional XMP packet embedding after
//! scrubbing), without modifying the `wasm32` code paths of `png_codec`,
//! `jpeg_codec`, `webp_codec`, or `exif.rs`.

use std::borrow::Cow;
use std::sync::Arc;

use libimg_core::{
    BudgetKind, ImageSpec, ImgError, ImgResult, MetadataPolicy, ResourceBudget, scrub_xmp,
    scrub_xmp_preserving_gain_map,
};
use libimg_io::CycleGuard;
use libimg_io::container::{TiffHeader, parse_tiff_header};

use crate::exif::{
    JPEG_EXIF_PREFIX, TAG_EXIF_IFD, TAG_GPS_IFD, TAG_ORIENTATION, strip_exif_prefix,
};
use crate::gainmap::{GainMap, GainMapImageFormat, ISO_21496_1_URN, JPEG_XMP_PREFIX};
use crate::{CodecFormat, DecodedImage, encode_slice_with_budget};

const TIFF_TYPE_BYTE: u16 = 1;
const TIFF_TYPE_ASCII: u16 = 2;
const TIFF_TYPE_SHORT: u16 = 3;
const TIFF_TYPE_LONG: u16 = 4;
const TIFF_TYPE_RATIONAL: u16 = 5;
const TIFF_TYPE_SBYTE: u16 = 6;
const TIFF_TYPE_UNDEFINED: u16 = 7;
const TIFF_TYPE_SSHORT: u16 = 8;
const TIFF_TYPE_SLONG: u16 = 9;
const TIFF_TYPE_SRATIONAL: u16 = 10;
const TIFF_TYPE_FLOAT: u16 = 11;
const TIFF_TYPE_DOUBLE: u16 = 12;
const TIFF_TYPE_IFD: u16 = 13;
const TIFF_TYPE_LONG8: u16 = 16;
const TIFF_TYPE_SLONG8: u16 = 17;
const TIFF_TYPE_IFD8: u16 = 18;

const TAG_XMP: u16 = 0x02BC;
const TAG_IPTC_NAA: u16 = 0x83BB;
const TAG_PHOTOSHOP_IRB: u16 = 0x8649;
const TAG_ICC_PROFILE: u16 = 0x8773;
const TAG_MAKER_NOTE: u16 = 0x927C;

const JPEG_MAX_SEGMENT_PAYLOAD: usize = 65_533;
const MAX_SECONDARY_JPEG_SEGMENTS: u32 = 65_536;
const JPEG_ICC_PREFIX: &[u8] = b"ICC_PROFILE\0";
const GCONTAINER_ITEM_NS: &str = "http://ns.google.com/photos/1.0/container/item/";

#[cfg(feature = "png")]
const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
#[cfg(feature = "png")]
const PNG_XMP_ITXT_PREFIX: &[u8] = b"XML:com.adobe.xmp\0\0\0\0\0";

#[cfg(feature = "webp")]
const VP8X_FLAG_XMP: u8 = 0x04;
#[cfg(feature = "webp")]
const VP8X_FLAG_ALPHA: u8 = 0x10;

#[cfg(feature = "jxl")]
const JXL_CONTAINER_MAGIC: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];

/// Summary counts produced by [`scrub_exif_with_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExifScrubReport {
    /// Number of GPS tags removed (at least `1` when a `GPSInfoIFD` pointer was
    /// dropped).
    pub stripped_gps_tags: u32,
    /// Number of camera/lens serial, owner, unique-ID, or `MakerNote` tags
    /// removed due to `strip_serial`.
    pub stripped_serial_tags: u32,
    /// Number of private/vendor/note/IPTC/Photoshop tags removed (or embedded
    /// `0x02BC` XMP packets modified/dropped).
    pub stripped_private_tags: u32,
    /// Number of copyright/artist/author tags removed when `keep_copyright` is
    /// `false`.
    pub stripped_copyright_tags: u32,
    /// `true` when a chained `IFD1` (typically an embedded thumbnail) was
    /// omitted during repacking.
    pub stripped_thumbnail_ifd: bool,
    /// Total number of value tags retained across `IFD0`, `ExifIFD`, and
    /// `GPSInfoIFD` (excluding synthesized `0x8769`/`0x8825` pointer entries).
    pub kept_tags: u32,
}

struct ScrubTag<'a> {
    tag: u16,
    field_type: u16,
    count: u32,
    bytes: Cow<'a, [u8]>,
    src_be: bool,
}

/// Redact a raw TIFF-header EXIF payload (with or without a leading JPEG
/// `Exif\0\0` preamble) according to `policy` under `budget`.
///
/// Under [`MetadataPolicy::WebSafe`], surviving tags are repacked into a fresh,
/// compact classic little-endian TIFF (`II`, version `42`) without `Exif\0\0`,
/// omitting any `IFD1` thumbnail and all unreferenced slack bytes so stripped
/// GPS coordinates, serial numbers, or `MakerNote` bytes cannot linger. Fails
/// closed on malformed, truncated, cyclic, or over-budget EXIF blocks under
/// `WebSafe`.
pub fn scrub_exif(
    exif: &[u8],
    policy: MetadataPolicy,
    budget: &ResourceBudget,
) -> ImgResult<Option<Vec<u8>>> {
    scrub_exif_with_report(exif, policy, budget).map(|(out, _)| out)
}

/// Same as [`scrub_exif`], also returning an [`ExifScrubReport`].
pub fn scrub_exif_with_report(
    exif: &[u8],
    policy: MetadataPolicy,
    budget: &ResourceBudget,
) -> ImgResult<(Option<Vec<u8>>, ExifScrubReport)> {
    budget.validate()?;
    let mut report = ExifScrubReport::default();
    if exif.is_empty() {
        return Ok((None, report));
    }
    let raw = strip_exif_prefix(exif);
    if raw.is_empty() {
        return Ok((None, report));
    }

    match policy {
        MetadataPolicy::StripAllExceptColor => return Ok((None, report)),
        MetadataPolicy::KeepAll => {
            let len_u64 = raw.len() as u64;
            budget.check_metadata_bytes(len_u64)?;
            let mut out = try_alloc_vec(raw.len(), budget)?;
            out.extend_from_slice(raw);
            return Ok((Some(out), report));
        }
        MetadataPolicy::WebSafe { .. } => {}
    }

    budget.check_metadata_bytes(raw.len() as u64)?;
    let hdr = parse_tiff_header(raw)?;
    if hdr.first_ifd == 0 {
        return Ok((None, report));
    }

    let mut guard = CycleGuard::from_budget(budget);
    let mut total_entries = 0u32;
    let mut scratch_bytes = 0u64;

    guard.enter(hdr.first_ifd)?;
    let (ifd0_count, ifd0_start, entry_len, next_ifd) =
        read_ifd_bounds(raw, hdr, hdr.first_ifd, &mut total_entries, budget)?;
    if next_ifd != 0 {
        report.stripped_thumbnail_ifd = true;
    }

    let mut ifd0_tags: Vec<ScrubTag<'_>> = Vec::new();
    let mut exif_ifd_off: Option<u64> = None;
    let mut gps_ifd_off: Option<u64> = None;

    for i in 0..ifd0_count as usize {
        let off = ifd0_start + i * entry_len;
        let entry = &raw[off..off + entry_len];
        let tag = read_u16(&entry[0..2], hdr.big_endian);
        let field_type = read_u16(&entry[2..4], hdr.big_endian);

        if tag == TAG_EXIF_IFD {
            let ptr = read_ifd_ptr_entry(raw, hdr, entry, off as u64)?;
            if ptr != 0 && exif_ifd_off.is_none() {
                exif_ifd_off = Some(ptr);
            }
            continue;
        }
        if tag == TAG_GPS_IFD {
            let ptr = read_ifd_ptr_entry(raw, hdr, entry, off as u64)?;
            if policy.strips_gps() {
                let counted = peek_ifd_entry_count(raw, hdr, ptr).unwrap_or(1).max(1);
                report.stripped_gps_tags = report.stripped_gps_tags.saturating_add(counted);
            } else if ptr != 0 && gps_ifd_off.is_none() {
                gps_ifd_off = Some(ptr);
            }
            continue;
        }
        if tag == TAG_ICC_PROFILE || crate::preflight::tiff_is_subifd_ptr(tag) {
            continue;
        }

        // Classify sensitive tags before checking unknown/non-classic types so
        // stripped counts stay accurate and unknown types are never copied.
        if !classify_and_keep_tag(tag, true, policy, &mut report) {
            continue;
        }

        let Some((val_count, bytes)) = read_ifd_entry_value(raw, hdr, entry, off as u64)? else {
            continue;
        };
        if !is_classic_value_type(field_type) {
            continue;
        }
        let Ok(count32) = u32::try_from(val_count) else {
            continue;
        };
        budget.check_metadata_bytes(bytes.len() as u64)?;

        if tag == TAG_XMP {
            if let Some(clean_xmp) = scrub_xmp(bytes, policy, budget)? {
                if clean_xmp.as_slice() != bytes {
                    report.stripped_private_tags = report.stripped_private_tags.saturating_add(1);
                }
                let xmp_len = u32::try_from(clean_xmp.len()).map_err(|_| {
                    ImgError::overflow("exif_scrub_xmp_len", Some(clean_xmp.len() as u64), None)
                })?;
                charge_scratch(&mut scratch_bytes, clean_xmp.len(), budget)?;
                push_tag(
                    &mut ifd0_tags,
                    ScrubTag {
                        tag: TAG_XMP,
                        field_type: TIFF_TYPE_BYTE,
                        count: xmp_len,
                        bytes: Cow::Owned(clean_xmp),
                        src_be: false,
                    },
                    &mut scratch_bytes,
                    budget,
                )?;
            } else if !bytes.is_empty() {
                report.stripped_private_tags = report.stripped_private_tags.saturating_add(1);
            }
            continue;
        }

        push_tag(
            &mut ifd0_tags,
            ScrubTag {
                tag,
                field_type,
                count: count32,
                bytes: Cow::Borrowed(bytes),
                src_be: hdr.big_endian,
            },
            &mut scratch_bytes,
            budget,
        )?;
    }

    let exif_tags = if let Some(off) = exif_ifd_off {
        read_sub_ifd(
            raw,
            hdr,
            off,
            SubIfdKind::Exif,
            policy,
            &mut guard,
            &mut SubIfdState {
                total_entries: &mut total_entries,
                scratch_bytes: &mut scratch_bytes,
                report: &mut report,
                budget,
            },
        )?
    } else {
        Vec::new()
    };

    let gps_tags = if let Some(off) = gps_ifd_off {
        read_sub_ifd(
            raw,
            hdr,
            off,
            SubIfdKind::Gps,
            policy,
            &mut guard,
            &mut SubIfdState {
                total_entries: &mut total_entries,
                scratch_bytes: &mut scratch_bytes,
                report: &mut report,
                budget,
            },
        )?
    } else {
        Vec::new()
    };
    guard.leave();

    ifd0_tags.sort_by_key(|t| t.tag);
    ifd0_tags.dedup_by_key(|t| t.tag);

    let kept_total = ifd0_tags
        .len()
        .saturating_add(exif_tags.len())
        .saturating_add(gps_tags.len());
    if kept_total == 0 {
        return Ok((None, report));
    }
    report.kept_tags = u32::try_from(kept_total).unwrap_or(u32::MAX);

    let out =
        serialize_classic_exif_le(&mut ifd0_tags, &exif_tags, &gps_tags, scratch_bytes, budget)?;
    Ok((Some(out), report))
}

/// Return a copy of `spec` with EXIF, orientation, ICC, and CICP metadata
/// redacted according to `policy` under `budget`.
///
/// - [`MetadataPolicy::KeepAll`] preserves all fields unchanged (zero copy of
///   `Arc<[u8]>` payloads).
/// - [`MetadataPolicy::WebSafe`] preserves `orientation`, scrubs `exif` via
///   [`scrub_exif`], and clears `color.icc_profile` and `color.cicp` only when
///   `keep_icc_cicp` is `false`.
/// - [`MetadataPolicy::StripAllExceptColor`] clears `exif` and `orientation`
///   while preserving `color.icc_profile`, `color.cicp`, and colorimetry.
pub fn apply_metadata_policy(
    spec: &ImageSpec,
    policy: MetadataPolicy,
    budget: &ResourceBudget,
) -> ImgResult<ImageSpec> {
    budget.validate()?;
    let mut out = spec.clone();
    match policy {
        MetadataPolicy::KeepAll => {
            if let Some(ref exif) = out.exif {
                budget.check_metadata_bytes(exif.len() as u64)?;
            }
            if let Some(ref icc) = out.color.icc_profile {
                budget.check_metadata_bytes(icc.len() as u64)?;
            }
        }
        MetadataPolicy::WebSafe { keep_icc_cicp, .. } => {
            if let Some(ref exif) = spec.exif {
                out.exif = scrub_exif(exif, policy, budget)?.map(Arc::from);
            }
            if !keep_icc_cicp {
                out.color.icc_profile = None;
                out.color.cicp = None;
            } else if let Some(ref icc) = out.color.icc_profile {
                budget.check_metadata_bytes(icc.len() as u64)?;
            }
        }
        MetadataPolicy::StripAllExceptColor => {
            out.exif = None;
            out.orientation = None;
            if let Some(ref icc) = out.color.icc_profile {
                budget.check_metadata_bytes(icc.len() as u64)?;
            }
        }
    }
    Ok(out)
}

/// Redact metadata attached to a [`GainMap`] (its `xmp`, `primary_xmp`, and any
/// embedded `APP1` EXIF/XMP, opaque `APPn`, `COM`, stripped `APP2` ICC
/// segments, inter-scan markers, or trailing post-`EOI` bytes in a secondary
/// JPEG gain-map bitstream) while preserving `hdrgm:` and `Container:`/`Item:`
/// gain-map signaling and ISO 21496-1 metadata.
///
/// When scrubbing changes the byte length of a secondary JPEG `image_data`, any
/// GContainer `Item:Length` attribute on a `GainMap` item in `primary_xmp` is
/// updated to match the new length (element-form `Item:Length` is left
/// untouched).
pub fn scrub_gain_map(
    gain_map: &GainMap,
    policy: MetadataPolicy,
    budget: &ResourceBudget,
) -> ImgResult<GainMap> {
    budget.validate()?;
    if policy == MetadataPolicy::KeepAll {
        budget.check_metadata_bytes(gain_map.metadata_bytes())?;
        return Ok(gain_map.clone());
    }
    let mut out = gain_map.clone();
    if let Some(ref xmp) = gain_map.xmp {
        out.xmp = scrub_xmp_preserving_gain_map(xmp, policy, budget)?.map(Arc::from);
    }
    if let Some(ref pxmp) = gain_map.primary_xmp {
        out.primary_xmp = scrub_xmp_preserving_gain_map(pxmp, policy, budget)?.map(Arc::from);
    }
    if gain_map.image_format == GainMapImageFormat::Jpeg {
        out.image_data = scrub_jpeg_secondary_metadata(&gain_map.image_data, policy, budget)?;
        if out.image_data.len() != gain_map.image_data.len()
            && let Some(ref pxmp) = out.primary_xmp
            && let Some(updated) =
                update_gcontainer_gain_map_length(pxmp, out.image_data.len(), budget)?
        {
            out.primary_xmp = Some(Arc::from(updated));
        }
    }
    Ok(out)
}

/// Encode a [`DecodedImage`] into `format` after applying `policy` under
/// `budget`.
#[inline]
pub fn encode_format_with_policy(
    image: &DecodedImage,
    format: CodecFormat,
    policy: MetadataPolicy,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_slice_with_policy(
        &image.spec,
        &image.data,
        image.gain_map.as_ref(),
        None,
        format,
        policy,
        budget,
    )
}

/// Encode a [`DecodedImage`] and optional sidecar/primary XMP packet into
/// `format` after applying `policy` under `budget`.
///
/// Surviving XMP is embedded natively for JPEG (`APP1`), PNG (`iTXt`
/// `XML:com.adobe.xmp`), WebP (`VP8X` + `XMP `), AVIF (`mime`
/// `application/rdf+xml` item with `cdsc` reference), JXL (ISO/IEC 18181-2
/// `xml ` box), and TIFF (tag `700` `XMLPacket`). Other formats reject
/// non-empty surviving XMP with [`ImgError::UnsupportedFeature`].
#[inline]
pub fn encode_format_with_policy_and_xmp(
    image: &DecodedImage,
    xmp: Option<&[u8]>,
    format: CodecFormat,
    policy: MetadataPolicy,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_slice_with_policy(
        &image.spec,
        &image.data,
        image.gain_map.as_ref(),
        xmp,
        format,
        policy,
        budget,
    )
}

/// Encode borrowed pixel bytes `(spec, data)` with optional `gain_map` and
/// `xmp` into `format` after applying `policy` under `budget`.
pub fn encode_slice_with_policy(
    spec: &ImageSpec,
    data: &[u8],
    gain_map: Option<&GainMap>,
    xmp: Option<&[u8]>,
    format: CodecFormat,
    policy: MetadataPolicy,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let clean_spec = apply_metadata_policy(spec, policy, budget)?;
    let mut clean_gm = match gain_map {
        Some(gm) => Some(scrub_gain_map(gm, policy, budget)?),
        None => None,
    };
    let clean_xmp = match xmp {
        Some(bytes) => scrub_xmp(bytes, policy, budget)?,
        None => None,
    };

    let total_meta = clean_spec
        .exif
        .as_deref()
        .map_or(0u64, |b| b.len() as u64)
        .saturating_add(
            clean_spec
                .color
                .icc_profile
                .as_deref()
                .map_or(0u64, |b| b.len() as u64),
        )
        .saturating_add(clean_xmp.as_deref().map_or(0u64, |b| b.len() as u64));
    budget.check_metadata_bytes(total_meta)?;

    match format {
        #[cfg(feature = "jpeg_encode")]
        CodecFormat::Jpeg => {
            let mut post_xmp = clean_xmp.as_deref();
            if let Some(x) = post_xmp
                && let Some(ref mut gm) = clean_gm
                && gm.image_format == GainMapImageFormat::Jpeg
            {
                match gm.primary_xmp {
                    None => {
                        gm.primary_xmp = Some(Arc::from(x));
                        post_xmp = None;
                    }
                    Some(ref existing) if existing.as_ref() == x => {
                        post_xmp = None;
                    }
                    Some(_) => {
                        return Err(ImgError::unsupported(
                            "JPEG export cannot carry both gain_map.primary_xmp and a distinct standard XMP APP1 packet",
                            None,
                        ));
                    }
                }
            }
            let encoded = crate::jpeg_codec::encode_jpeg_with_budget(
                &clean_spec,
                data,
                crate::jpeg_codec::JpegEncodeOptions::default(),
                clean_gm
                    .as_ref()
                    .filter(|gm| gm.image_format == GainMapImageFormat::Jpeg),
                budget,
            )?;
            match post_xmp {
                Some(x) => inject_jpeg_xmp(&encoded, x, budget),
                None => Ok(encoded),
            }
        }
        #[cfg(feature = "png")]
        CodecFormat::Png => {
            let encoded = encode_slice_with_budget(
                &clean_spec,
                data,
                clean_gm.as_ref(),
                CodecFormat::Png,
                budget,
            )?;
            match clean_xmp.as_deref() {
                Some(x) => inject_png_xmp(&encoded, x, budget),
                None => Ok(encoded),
            }
        }
        #[cfg(feature = "webp")]
        CodecFormat::Webp => {
            let encoded = encode_slice_with_budget(
                &clean_spec,
                data,
                clean_gm.as_ref(),
                CodecFormat::Webp,
                budget,
            )?;
            match clean_xmp.as_deref() {
                Some(x) => {
                    inject_webp_xmp(&encoded, clean_spec.width, clean_spec.height, x, budget)
                }
                None => Ok(encoded),
            }
        }
        #[cfg(feature = "avif")]
        CodecFormat::Avif => {
            let mut opts = crate::avif_codec::AvifEncodeOptions::default();
            if clean_spec.format.sample_type == libimg_core::SampleType::U16 {
                opts.bit_depth = crate::avif_codec::AvifBitDepth::Ten;
            }
            crate::avif_codec::encode_avif_with_xmp_and_budget(
                &clean_spec,
                data,
                opts,
                clean_gm.as_ref(),
                clean_xmp.as_deref(),
                budget,
            )
        }
        #[cfg(feature = "jxl")]
        CodecFormat::Jxl => {
            let encoded = encode_slice_with_budget(
                &clean_spec,
                data,
                clean_gm.as_ref(),
                CodecFormat::Jxl,
                budget,
            )?;
            match clean_xmp.as_deref() {
                Some(x) => inject_jxl_xmp(&encoded, x, budget),
                None => Ok(encoded),
            }
        }
        #[cfg(feature = "tiff")]
        CodecFormat::Tiff => crate::tiff_codec::encode_tiff_with_xmp_and_budget(
            &clean_spec,
            data,
            crate::tiff_codec::TiffEncodeOptions::default(),
            clean_xmp.as_deref(),
            budget,
        ),
        other => {
            let _ = &mut clean_gm;
            if clean_xmp.is_some() {
                return Err(ImgError::unsupported(
                    format!("XMP embedding is not supported for {other:?}"),
                    None,
                ));
            }
            encode_slice_with_budget(&clean_spec, data, clean_gm.as_ref(), other, budget)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubIfdKind {
    Exif,
    Gps,
}

struct SubIfdState<'a> {
    total_entries: &'a mut u32,
    scratch_bytes: &'a mut u64,
    report: &'a mut ExifScrubReport,
    budget: &'a ResourceBudget,
}

fn is_serial_tag(tag: u16) -> bool {
    matches!(
        tag,
        0x013C // HostComputer
            | 0x9211 // ImageNumber
            | 0xA420 // ImageUniqueID
            | 0xA430 // CameraOwnerName
            | 0xA431 // BodySerialNumber
            | 0xA435 // LensSerialNumber
            | 0xC62F // CameraSerialNumber (DNG)
            | 0xC634 // DNGPrivateData
            | 0xC65D // RawDataUniqueID
            | 0xC68B // OriginalRawFileName
            | 0xC68C // OriginalRawFileData
            | 0xC71D // RawImageDigest
            | 0xC71E // OriginalRawFileDigest
            | 0xFDE8 // OwnerName (vendor)
            | 0xFDE9 // SerialNumber (vendor)
    )
}

fn is_copyright_tag(tag: u16) -> bool {
    matches!(
        tag,
        0x013B // Artist
            | 0x8298 // Copyright
            | 0x9C9D // XPAuthor
            | 0xA437 // Photographer (EXIF 3.0)
            | 0xA438 // ImageEditor (EXIF 3.0)
    )
}

fn is_private_note_tag(tag: u16) -> bool {
    tag >= 0xC000
        || matches!(
            tag,
            0x010D // DocumentName
                | 0x9212 // SecurityClassification
                | 0x9213 // ImageHistory
                | 0x9286 // UserComment
                | 0x9C9C // XPComment
                | 0x9C9E // XPKeywords
                | 0xA004 // RelatedSoundFile
        )
}

fn is_ifd0_public_tag(tag: u16) -> bool {
    matches!(
        tag,
        0x010E // ImageDescription
            | 0x010F // Make
            | 0x0110 // Model
            | TAG_ORIENTATION // 0x0112
            | 0x011A // XResolution
            | 0x011B // YResolution
            | 0x0128 // ResolutionUnit
            | 0x0131 // Software
            | 0x0132 // DateTime
            | TAG_XMP // 0x02BC (scrubbed separately)
    )
}

fn classify_and_keep_tag(
    tag: u16,
    is_ifd0: bool,
    policy: MetadataPolicy,
    report: &mut ExifScrubReport,
) -> bool {
    if tag == TAG_MAKER_NOTE {
        if policy.strips_serial() {
            report.stripped_serial_tags = report.stripped_serial_tags.saturating_add(1);
            return false;
        }
        if policy.strips_private_xmp() {
            report.stripped_private_tags = report.stripped_private_tags.saturating_add(1);
            return false;
        }
        return !is_ifd0;
    }
    if is_serial_tag(tag) {
        if policy.strips_serial() {
            report.stripped_serial_tags = report.stripped_serial_tags.saturating_add(1);
            return false;
        }
        if policy.strips_private_xmp() && tag >= 0xC000 {
            report.stripped_private_tags = report.stripped_private_tags.saturating_add(1);
            return false;
        }
        return !is_ifd0 || matches!(tag, 0x013C | 0xC62F);
    }
    if is_copyright_tag(tag) {
        if !policy.keeps_copyright() {
            report.stripped_copyright_tags = report.stripped_copyright_tags.saturating_add(1);
            return false;
        }
        return true;
    }
    if tag == TAG_IPTC_NAA || tag == TAG_PHOTOSHOP_IRB {
        if policy.strips_private_xmp()
            || policy.strips_gps()
            || policy.strips_serial()
            || !policy.keeps_copyright()
        {
            report.stripped_private_tags = report.stripped_private_tags.saturating_add(1);
        }
        return false;
    }
    if is_private_note_tag(tag) {
        if policy.strips_private_xmp() {
            report.stripped_private_tags = report.stripped_private_tags.saturating_add(1);
            return false;
        }
        return !is_ifd0;
    }
    if is_ifd0 {
        is_ifd0_public_tag(tag)
    } else {
        true
    }
}

fn read_sub_ifd<'a>(
    src: &'a [u8],
    hdr: TiffHeader,
    ifd_off: u64,
    kind: SubIfdKind,
    policy: MetadataPolicy,
    guard: &mut CycleGuard,
    st: &mut SubIfdState<'_>,
) -> ImgResult<Vec<ScrubTag<'a>>> {
    guard.enter(ifd_off)?;
    let res = (|| {
        let (count, entries_start, entry_len, _next) =
            read_ifd_bounds(src, hdr, ifd_off, st.total_entries, st.budget)?;
        let mut tags = Vec::new();
        for i in 0..count as usize {
            let off = entries_start + i * entry_len;
            let entry = &src[off..off + entry_len];
            let tag = read_u16(&entry[0..2], hdr.big_endian);
            let field_type = read_u16(&entry[2..4], hdr.big_endian);

            if crate::preflight::tiff_is_subifd_ptr(tag) {
                if tag == TAG_GPS_IFD && policy.strips_gps() {
                    st.report.stripped_gps_tags = st.report.stripped_gps_tags.saturating_add(1);
                }
                continue;
            }
            match kind {
                SubIfdKind::Exif => {
                    if tag == TAG_ICC_PROFILE {
                        continue;
                    }
                    if tag == TAG_XMP {
                        // XMP belongs only in IFD0; drop any misplaced copy inside ExifIFD.
                        st.report.stripped_private_tags =
                            st.report.stripped_private_tags.saturating_add(1);
                        continue;
                    }
                    if !classify_and_keep_tag(tag, false, policy, st.report) {
                        continue;
                    }
                }
                SubIfdKind::Gps => {
                    // Standard EXIF GPSInfoIFD tags occupy 0x0000..=0x001F; drop
                    // misplaced tags (such as XMP or vendor tags) even when keeping GPS.
                    if tag > 0x001F {
                        if tag == TAG_XMP || policy.strips_private_xmp() {
                            st.report.stripped_private_tags =
                                st.report.stripped_private_tags.saturating_add(1);
                        }
                        continue;
                    }
                }
            }
            let Some((val_count, bytes)) = read_ifd_entry_value(src, hdr, entry, off as u64)?
            else {
                continue;
            };
            if !is_classic_value_type(field_type) {
                continue;
            }
            let Ok(count32) = u32::try_from(val_count) else {
                continue;
            };
            st.budget.check_metadata_bytes(bytes.len() as u64)?;
            push_tag(
                &mut tags,
                ScrubTag {
                    tag,
                    field_type,
                    count: count32,
                    bytes: Cow::Borrowed(bytes),
                    src_be: hdr.big_endian,
                },
                st.scratch_bytes,
                st.budget,
            )?;
        }
        tags.sort_by_key(|t| t.tag);
        tags.dedup_by_key(|t| t.tag);
        Ok(tags)
    })();
    guard.leave();
    res
}

fn classic_ifd_byte_len(tags: &[ScrubTag<'_>], extra_inline_entries: usize) -> ImgResult<usize> {
    let entries = tags
        .len()
        .checked_add(extra_inline_entries)
        .ok_or_else(|| ImgError::overflow("exif_scrub_ifd_entries", None, None))?;
    if entries > usize::from(u16::MAX) {
        return Err(ImgError::malformed(
            "EXIF IFD exceeds classic TIFF 65535-entry limit",
            None,
        ));
    }
    let mut len = 2usize
        .checked_add(entries * 12)
        .and_then(|v| v.checked_add(4))
        .ok_or_else(|| ImgError::overflow("exif_scrub_ifd_header", None, None))?;
    for t in tags {
        if t.bytes.len() > 4 {
            let padded = t
                .bytes
                .len()
                .checked_add(t.bytes.len() & 1)
                .ok_or_else(|| ImgError::overflow("exif_scrub_value_pad", None, None))?;
            len = len
                .checked_add(padded)
                .ok_or_else(|| ImgError::overflow("exif_scrub_ifd_len", None, None))?;
        }
    }
    Ok(len)
}

fn serialize_classic_exif_le(
    ifd0_tags: &mut Vec<ScrubTag<'_>>,
    exif_tags: &[ScrubTag<'_>],
    gps_tags: &[ScrubTag<'_>],
    scratch_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let has_exif = !exif_tags.is_empty();
    let has_gps = !gps_tags.is_empty();
    let extra = usize::from(has_exif) + usize::from(has_gps);

    let ifd0_off = 8usize;
    let ifd0_len = classic_ifd_byte_len(ifd0_tags, extra)?;
    let exif_off = ifd0_off
        .checked_add(ifd0_len)
        .ok_or_else(|| ImgError::overflow("exif_scrub_exif_off", None, None))?;
    let exif_len = if has_exif {
        classic_ifd_byte_len(exif_tags, 0)?
    } else {
        0
    };
    let gps_off = exif_off
        .checked_add(exif_len)
        .ok_or_else(|| ImgError::overflow("exif_scrub_gps_off", None, None))?;
    let gps_len = if has_gps {
        classic_ifd_byte_len(gps_tags, 0)?
    } else {
        0
    };
    let total = gps_off
        .checked_add(gps_len)
        .ok_or_else(|| ImgError::overflow("exif_scrub_total", None, None))?;
    if total > u32::MAX as usize {
        return Err(ImgError::overflow(
            "exif_scrub_classic_u32",
            Some(total as u64),
            Some(u64::from(u32::MAX)),
        ));
    }

    budget.check_metadata_bytes(total as u64)?;
    let peak = (total as u64)
        .checked_add(scratch_bytes)
        .ok_or_else(|| ImgError::overflow("exif_scrub_peak", None, None))?;
    budget.check_alloc_bytes(peak)?;

    if has_exif {
        ifd0_tags.push(ScrubTag {
            tag: TAG_EXIF_IFD,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            bytes: Cow::Owned((exif_off as u32).to_le_bytes().to_vec()),
            src_be: false,
        });
    }
    if has_gps {
        ifd0_tags.push(ScrubTag {
            tag: TAG_GPS_IFD,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            bytes: Cow::Owned((gps_off as u32).to_le_bytes().to_vec()),
            src_be: false,
        });
    }
    if extra > 0 {
        ifd0_tags.sort_by_key(|t| t.tag);
    }

    let mut out = try_alloc_vec(total, budget)?;
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&(ifd0_off as u32).to_le_bytes());

    write_classic_ifd_le(&mut out, ifd0_off, ifd0_tags);
    if has_exif {
        write_classic_ifd_le(&mut out, exif_off, exif_tags);
    }
    if has_gps {
        write_classic_ifd_le(&mut out, gps_off, gps_tags);
    }
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

fn write_classic_ifd_le(out: &mut Vec<u8>, ifd_off: usize, tags: &[ScrubTag<'_>]) {
    debug_assert_eq!(out.len(), ifd_off);
    out.extend_from_slice(&(tags.len() as u16).to_le_bytes());
    let mut data_cursor = ifd_off + 2 + tags.len() * 12 + 4;
    for t in tags {
        out.extend_from_slice(&t.tag.to_le_bytes());
        out.extend_from_slice(&t.field_type.to_le_bytes());
        out.extend_from_slice(&t.count.to_le_bytes());
        if t.bytes.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..t.bytes.len()].copy_from_slice(&t.bytes);
            if t.src_be {
                swap_value_endianness_in_place(t.field_type, &mut inline[..t.bytes.len()]);
            }
            out.extend_from_slice(&inline);
        } else {
            out.extend_from_slice(&(data_cursor as u32).to_le_bytes());
            data_cursor += t.bytes.len() + (t.bytes.len() & 1);
        }
    }
    // next_ifd = 0 (no IFD1 thumbnail)
    out.extend_from_slice(&0u32.to_le_bytes());
    for t in tags {
        if t.bytes.len() > 4 {
            let start = out.len();
            out.extend_from_slice(&t.bytes);
            if t.src_be {
                swap_value_endianness_in_place(t.field_type, &mut out[start..]);
            }
            if t.bytes.len() & 1 == 1 {
                out.push(0);
            }
        }
    }
}

fn peek_ifd_entry_count(src: &[u8], hdr: TiffHeader, ifd_off: u64) -> Option<u32> {
    if ifd_off == 0 {
        return None;
    }
    let off = usize::try_from(ifd_off).ok()?;
    let (count, end, entry_len) = if hdr.is_bigtiff {
        let end = off.checked_add(8)?;
        let c = u32::try_from(read_u64(src.get(off..end)?, hdr.big_endian)).ok()?;
        (c, end, 20usize)
    } else {
        let end = off.checked_add(2)?;
        let c = u32::from(read_u16(src.get(off..end)?, hdr.big_endian));
        (c, end, 12usize)
    };
    let table_end = end.checked_add((count as usize).checked_mul(entry_len)?)?;
    (table_end <= src.len()).then_some(count)
}

fn read_ifd_bounds(
    src: &[u8],
    hdr: TiffHeader,
    ifd_off: u64,
    total_entries: &mut u32,
    budget: &ResourceBudget,
) -> ImgResult<(u32, usize, usize, u64)> {
    let off = usize::try_from(ifd_off).map_err(|_| {
        ImgError::malformed_bounds(
            "EXIF IFD offset exceeds buffer",
            Some(ifd_off),
            src.len() as u64,
            ifd_off,
        )
    })?;
    let (count, entries_start, entry_len, next_len) = if hdr.is_bigtiff {
        let end = off
            .checked_add(8)
            .ok_or_else(|| ImgError::overflow("exif_ifd_count_end", Some(ifd_off), Some(8)))?;
        if end > src.len() {
            return Err(ImgError::malformed(
                "truncated BigTIFF EXIF IFD header",
                Some(ifd_off),
            ));
        }
        let c = read_u64(&src[off..end], hdr.big_endian);
        let c32 = u32::try_from(c).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::IfdEntries, u64::from(budget.max_ifd_entries), c)
        })?;
        (c32, end, 20usize, 8usize)
    } else {
        let end = off
            .checked_add(2)
            .ok_or_else(|| ImgError::overflow("exif_ifd_count_end", Some(ifd_off), Some(2)))?;
        if end > src.len() {
            return Err(ImgError::malformed(
                "truncated EXIF IFD header",
                Some(ifd_off),
            ));
        }
        (
            u32::from(read_u16(&src[off..end], hdr.big_endian)),
            end,
            12usize,
            4usize,
        )
    };

    let new_total = u64::from(*total_entries) + u64::from(count);
    if new_total > u64::from(budget.max_ifd_entries) {
        return Err(ImgError::budget_exceeded(
            BudgetKind::IfdEntries,
            u64::from(budget.max_ifd_entries),
            new_total,
        ));
    }
    *total_entries = new_total as u32;

    let table_bytes = (count as usize)
        .checked_mul(entry_len)
        .ok_or_else(|| ImgError::overflow("exif_ifd_table_bytes", Some(ifd_off), None))?;
    let entries_end = entries_start
        .checked_add(table_bytes)
        .ok_or_else(|| ImgError::overflow("exif_ifd_entries_end", Some(ifd_off), None))?;
    let next_end = entries_end
        .checked_add(next_len)
        .ok_or_else(|| ImgError::overflow("exif_ifd_next_end", Some(ifd_off), None))?;
    if next_end > src.len() {
        return Err(ImgError::malformed_bounds(
            "truncated EXIF IFD table",
            Some(ifd_off),
            src.len() as u64,
            next_end as u64,
        ));
    }
    let next_ifd = if hdr.is_bigtiff {
        read_u64(&src[entries_end..next_end], hdr.big_endian)
    } else {
        u64::from(read_u32(&src[entries_end..next_end], hdr.big_endian))
    };
    Ok((count, entries_start, entry_len, next_ifd))
}

fn read_ifd_entry_value<'a>(
    src: &'a [u8],
    hdr: TiffHeader,
    entry: &'a [u8],
    entry_off: u64,
) -> ImgResult<Option<(u64, &'a [u8])>> {
    let field_type = read_u16(&entry[2..4], hdr.big_endian);
    let Some(unit) = tiff_type_unit_size(field_type) else {
        return Ok(None);
    };
    let (count, val_field, inline_cap) = if hdr.is_bigtiff {
        (read_u64(&entry[4..12], hdr.big_endian), &entry[12..20], 8)
    } else {
        (
            u64::from(read_u32(&entry[4..8], hdr.big_endian)),
            &entry[8..12],
            4,
        )
    };
    let byte_len_u64 = count
        .checked_mul(unit as u64)
        .ok_or_else(|| ImgError::overflow("exif_entry_byte_len", Some(count), Some(unit as u64)))?;
    let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
        ImgError::malformed_bounds(
            "EXIF entry length exceeds buffer",
            Some(entry_off),
            src.len() as u64,
            byte_len_u64,
        )
    })?;
    if byte_len <= inline_cap {
        return Ok(Some((count, &val_field[..byte_len])));
    }
    let val_off_u64 = if hdr.is_bigtiff {
        read_u64(val_field, hdr.big_endian)
    } else {
        u64::from(read_u32(val_field, hdr.big_endian))
    };
    let val_off = usize::try_from(val_off_u64).map_err(|_| {
        ImgError::malformed_bounds(
            "EXIF entry offset exceeds buffer",
            Some(entry_off),
            src.len() as u64,
            val_off_u64,
        )
    })?;
    let val_end = val_off.checked_add(byte_len).ok_or_else(|| {
        ImgError::overflow("exif_entry_end", Some(val_off_u64), Some(byte_len_u64))
    })?;
    if val_end > src.len() {
        return Err(ImgError::malformed_bounds(
            "EXIF entry value exceeds buffer",
            Some(entry_off),
            src.len() as u64,
            val_end as u64,
        ));
    }
    Ok(Some((count, &src[val_off..val_end])))
}

fn read_ifd_ptr_entry(src: &[u8], hdr: TiffHeader, entry: &[u8], entry_off: u64) -> ImgResult<u64> {
    let field_type = read_u16(&entry[2..4], hdr.big_endian);
    let Some((count, bytes)) = read_ifd_entry_value(src, hdr, entry, entry_off)? else {
        return Err(ImgError::malformed(
            "invalid EXIF sub-IFD pointer type",
            Some(entry_off),
        ));
    };
    if count != 1 {
        return Err(ImgError::malformed(
            "EXIF sub-IFD pointer must have count 1",
            Some(entry_off),
        ));
    }
    match field_type {
        TIFF_TYPE_LONG | TIFF_TYPE_IFD if bytes.len() == 4 => {
            Ok(u64::from(read_u32(bytes, hdr.big_endian)))
        }
        TIFF_TYPE_LONG8 | TIFF_TYPE_IFD8 if bytes.len() == 8 => Ok(read_u64(bytes, hdr.big_endian)),
        _ => Err(ImgError::malformed(
            "invalid EXIF sub-IFD pointer type",
            Some(entry_off),
        )),
    }
}

fn tiff_type_unit_size(field_type: u16) -> Option<usize> {
    match field_type {
        TIFF_TYPE_BYTE | TIFF_TYPE_ASCII | TIFF_TYPE_SBYTE | TIFF_TYPE_UNDEFINED => Some(1),
        TIFF_TYPE_SHORT | TIFF_TYPE_SSHORT => Some(2),
        TIFF_TYPE_LONG | TIFF_TYPE_SLONG | TIFF_TYPE_FLOAT | TIFF_TYPE_IFD => Some(4),
        TIFF_TYPE_RATIONAL | TIFF_TYPE_SRATIONAL | TIFF_TYPE_DOUBLE | TIFF_TYPE_LONG8
        | TIFF_TYPE_SLONG8 | TIFF_TYPE_IFD8 => Some(8),
        _ => None,
    }
}

fn is_classic_value_type(field_type: u16) -> bool {
    matches!(field_type, TIFF_TYPE_BYTE..=TIFF_TYPE_DOUBLE)
}

fn swap_value_endianness_in_place(field_type: u16, buf: &mut [u8]) {
    let swap_width = match field_type {
        TIFF_TYPE_SHORT | TIFF_TYPE_SSHORT => 2,
        TIFF_TYPE_LONG | TIFF_TYPE_SLONG | TIFF_TYPE_FLOAT | TIFF_TYPE_IFD | TIFF_TYPE_RATIONAL
        | TIFF_TYPE_SRATIONAL => 4,
        TIFF_TYPE_DOUBLE | TIFF_TYPE_LONG8 | TIFF_TYPE_SLONG8 | TIFF_TYPE_IFD8 => 8,
        _ => 1,
    };
    if swap_width > 1 {
        for chunk in buf.chunks_exact_mut(swap_width) {
            chunk.reverse();
        }
    }
}

fn charge_scratch(scratch: &mut u64, add: usize, budget: &ResourceBudget) -> ImgResult<()> {
    let next = scratch.checked_add(add as u64).ok_or_else(|| {
        ImgError::overflow("exif_scrub_scratch", Some(*scratch), Some(add as u64))
    })?;
    budget.check_alloc_bytes(next)?;
    *scratch = next;
    Ok(())
}

fn push_tag<'a>(
    tags: &mut Vec<ScrubTag<'a>>,
    tag: ScrubTag<'a>,
    scratch: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    charge_scratch(scratch, std::mem::size_of::<ScrubTag<'_>>(), budget)?;
    if tags.len() == tags.capacity() {
        tags.try_reserve(1).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, *scratch)
        })?;
    }
    tags.push(tag);
    Ok(())
}

fn try_alloc_vec(cap: usize, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    let cap_u64 = cap as u64;
    budget.check_alloc_bytes(cap_u64)?;
    let mut v = Vec::new();
    v.try_reserve_exact(cap).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, cap_u64)
    })?;
    Ok(v)
}

type JpegEdit = (usize, usize, Vec<u8>);

fn push_jpeg_edit(
    edits: &mut Vec<JpegEdit>,
    edit: JpegEdit,
    scratch: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let slot_bytes = if edits.len() == edits.capacity() {
        let grow = edits.capacity().max(1);
        let bytes = grow
            .checked_mul(std::mem::size_of::<JpegEdit>())
            .ok_or_else(|| ImgError::overflow("gain_map_jpeg_edit_cap", None, None))?;
        (grow, bytes)
    } else {
        (0, 0)
    };
    let add = slot_bytes
        .1
        .checked_add(edit.2.capacity())
        .ok_or_else(|| ImgError::overflow("gain_map_jpeg_edit_bytes", None, None))?;
    charge_scratch(scratch, add, budget)?;
    if slot_bytes.0 > 0 {
        edits.try_reserve_exact(slot_bytes.0).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, *scratch)
        })?;
    }
    edits.push(edit);
    Ok(())
}

fn skip_jpeg_entropy_segment(src: &[u8], mut pos: usize) -> usize {
    while pos < src.len() {
        if src[pos] != 0xFF {
            pos += 1;
            continue;
        }
        let marker_start = pos;
        while pos < src.len() && src[pos] == 0xFF {
            pos += 1;
        }
        if pos >= src.len() {
            return src.len();
        }
        let b = src[pos];
        if b == 0x00 || (0xD0..=0xD7).contains(&b) {
            pos += 1;
            continue;
        }
        return marker_start;
    }
    src.len()
}

fn scrub_jpeg_secondary_metadata(
    src: &Arc<[u8]>,
    policy: MetadataPolicy,
    budget: &ResourceBudget,
) -> ImgResult<Arc<[u8]>> {
    budget.check_bytes_read(src.len() as u64)?;
    if src.len() < 4 || src[0] != 0xFF || src[1] != 0xD8 {
        return Err(ImgError::malformed(
            "secondary gain-map JPEG missing SOI marker",
            Some(0),
        ));
    }
    let drop_opaque_meta = policy.strips_private_xmp()
        || policy.strips_gps()
        || policy.strips_serial()
        || !policy.keeps_copyright();

    let mut edits: Vec<JpegEdit> = Vec::new();
    let mut scratch_bytes = 0u64;
    let mut segments = 0u32;
    let mut pos = 2usize;
    while pos < src.len() {
        let seg_start = pos;
        if src[pos] != 0xFF {
            return Err(ImgError::malformed(
                "expected JPEG marker in secondary gain-map",
                Some(pos as u64),
            ));
        }
        while pos < src.len() && src[pos] == 0xFF {
            pos += 1;
        }
        if pos >= src.len() {
            return Err(ImgError::malformed(
                "truncated JPEG marker in secondary gain-map",
                Some(seg_start as u64),
            ));
        }
        let marker = src[pos];
        pos += 1;
        if marker == 0xD9 {
            if pos < src.len() && drop_opaque_meta {
                push_jpeg_edit(
                    &mut edits,
                    (pos, src.len(), Vec::new()),
                    &mut scratch_bytes,
                    budget,
                )?;
            }
            break;
        }
        segments = segments.saturating_add(1);
        if segments > MAX_SECONDARY_JPEG_SEGMENTS {
            return Err(ImgError::malformed(
                "secondary gain-map JPEG exceeds maximum marker segment count",
                Some(seg_start as u64),
            ));
        }
        if marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > src.len() {
            return Err(ImgError::malformed(
                "truncated JPEG segment length in secondary gain-map",
                Some(pos as u64),
            ));
        }
        let seg_len = usize::from(u16::from_be_bytes([src[pos], src[pos + 1]]));
        if seg_len < 2 || pos + seg_len > src.len() {
            return Err(ImgError::malformed(
                "invalid JPEG segment length in secondary gain-map",
                Some(pos as u64),
            ));
        }
        let payload = &src[pos + 2..pos + seg_len];
        let seg_end = pos + seg_len;

        if marker == 0xDA {
            pos = skip_jpeg_entropy_segment(src, seg_end);
            continue;
        }

        match marker {
            0xE1 if payload.starts_with(JPEG_EXIF_PREFIX) => {
                let clean = scrub_exif(payload, policy, budget)?;
                match clean {
                    Some(bytes) => {
                        let need = (4 + JPEG_EXIF_PREFIX.len() + bytes.len()) as u64;
                        budget.check_alloc_bytes(scratch_bytes.saturating_add(need))?;
                        let repl = build_jpeg_app1(JPEG_EXIF_PREFIX, &bytes, budget)?;
                        if repl.as_slice() != &src[seg_start..seg_end] {
                            push_jpeg_edit(
                                &mut edits,
                                (seg_start, seg_end, repl),
                                &mut scratch_bytes,
                                budget,
                            )?;
                        }
                    }
                    None => push_jpeg_edit(
                        &mut edits,
                        (seg_start, seg_end, Vec::new()),
                        &mut scratch_bytes,
                        budget,
                    )?,
                }
            }
            0xE1 if payload.starts_with(JPEG_XMP_PREFIX) => {
                let xmp = &payload[JPEG_XMP_PREFIX.len()..];
                let clean = scrub_xmp_preserving_gain_map(xmp, policy, budget)?;
                match clean {
                    Some(bytes) if bytes.as_slice() != xmp => {
                        let need = (4 + JPEG_XMP_PREFIX.len() + bytes.len()) as u64;
                        budget.check_alloc_bytes(scratch_bytes.saturating_add(need))?;
                        let repl = build_jpeg_app1(JPEG_XMP_PREFIX, &bytes, budget)?;
                        push_jpeg_edit(
                            &mut edits,
                            (seg_start, seg_end, repl),
                            &mut scratch_bytes,
                            budget,
                        )?;
                    }
                    Some(_) => {}
                    None => push_jpeg_edit(
                        &mut edits,
                        (seg_start, seg_end, Vec::new()),
                        &mut scratch_bytes,
                        budget,
                    )?,
                }
            }
            // Drop ExtendedXMP and any unknown-prefix APP1 segment.
            0xE1 if drop_opaque_meta => {
                push_jpeg_edit(
                    &mut edits,
                    (seg_start, seg_end, Vec::new()),
                    &mut scratch_bytes,
                    budget,
                )?;
            }
            // Preserve ISO 21496-1 APP2 and (when requested) ICC_PROFILE APP2;
            // drop all other opaque APP2 segments.
            0xE2 if payload.starts_with(ISO_21496_1_URN) => {}
            0xE2 if payload.starts_with(JPEG_ICC_PREFIX) => {
                if !policy.keeps_icc_cicp() {
                    push_jpeg_edit(
                        &mut edits,
                        (seg_start, seg_end, Vec::new()),
                        &mut scratch_bytes,
                        budget,
                    )?;
                }
            }
            0xE2 if drop_opaque_meta => {
                push_jpeg_edit(
                    &mut edits,
                    (seg_start, seg_end, Vec::new()),
                    &mut scratch_bytes,
                    budget,
                )?;
            }
            // Drop APP3..=APP13 (incl. APP11 JUMBF/C2PA and APP13 IPTC/IRB) and
            // APP15, keeping APP0 (JFIF) and APP14 (Adobe color transform).
            0xE3..=0xED | 0xEF if drop_opaque_meta => {
                push_jpeg_edit(
                    &mut edits,
                    (seg_start, seg_end, Vec::new()),
                    &mut scratch_bytes,
                    budget,
                )?;
            }
            0xFE if policy.strips_private_xmp() => {
                push_jpeg_edit(
                    &mut edits,
                    (seg_start, seg_end, Vec::new()),
                    &mut scratch_bytes,
                    budget,
                )?;
            }
            _ => {}
        }
        pos = seg_end;
    }

    if edits.is_empty() {
        return Ok(Arc::clone(src));
    }

    let mut out_len = src.len();
    for (s, e, repl) in &edits {
        out_len = out_len
            .checked_sub(e - s)
            .and_then(|v| v.checked_add(repl.len()))
            .ok_or_else(|| ImgError::overflow("gain_map_jpeg_scrub_len", None, None))?;
    }
    let peak = (out_len as u64)
        .checked_add(scratch_bytes)
        .ok_or_else(|| ImgError::overflow("gain_map_jpeg_scrub_peak", None, None))?;
    budget.check_alloc_bytes(peak)?;
    let mut out = try_alloc_vec(out_len, budget)?;
    let mut cursor = 0usize;
    for (s, e, repl) in &edits {
        out.extend_from_slice(&src[cursor..*s]);
        out.extend_from_slice(repl);
        cursor = *e;
    }
    out.extend_from_slice(&src[cursor..]);
    Ok(Arc::from(out))
}

/// Rewrite the GContainer `Item:Length` attribute on the `GainMap` item of an
/// already-validated UTF-8 `primary_xmp` packet when `image_data` changed size.
fn update_gcontainer_gain_map_length(
    xmp: &[u8],
    new_len: usize,
    budget: &ResourceBudget,
) -> ImgResult<Option<Vec<u8>>> {
    /// Maximum active `(depth, prefix, is_item_ns)` bindings tracked on the
    /// stack without heap allocation (`MAX_XMP_DEPTH` is 64).
    const MAX_ITEM_NS_BINDINGS: usize = 64;

    fn is_item_prefix(bindings: &[(usize, &str, bool)], pfx: &str) -> bool {
        bindings
            .iter()
            .rev()
            .find(|&&(_, p, _)| p == pfx)
            .is_some_and(|&(_, _, is_item)| is_item)
    }

    enum AttrStep<'a> {
        Attr(&'a str, &'a str, usize, usize),
        End { self_closing: bool },
        Malformed,
    }

    fn next_xml_attr<'a>(src: &'a str, bytes: &[u8], i: &mut usize) -> AttrStep<'a> {
        while *i < bytes.len() && matches!(bytes[*i], b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        }
        if *i >= bytes.len() || bytes[*i] == b'>' {
            *i = (*i + 1).min(bytes.len());
            return AttrStep::End {
                self_closing: false,
            };
        }
        if bytes[*i] == b'/' {
            *i = (*i + 2).min(bytes.len());
            return AttrStep::End { self_closing: true };
        }
        let ns = *i;
        while *i < bytes.len()
            && !matches!(bytes[*i], b'=' | b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'>')
        {
            *i += 1;
        }
        let name = &src[ns..*i];
        while *i < bytes.len() && matches!(bytes[*i], b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        }
        if bytes.get(*i) != Some(&b'=') {
            return AttrStep::Malformed;
        }
        *i += 1;
        while *i < bytes.len() && matches!(bytes[*i], b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        }
        let Some(&q @ (b'"' | b'\'')) = bytes.get(*i) else {
            return AttrStep::Malformed;
        };
        let vs = *i + 1;
        let Some(vrel) = bytes[vs..].iter().position(|&b| b == q) else {
            return AttrStep::Malformed;
        };
        let ve = vs + vrel;
        *i = ve + 1;
        AttrStep::Attr(name, &src[vs..ve], vs, ve)
    }

    let Ok(src) = std::str::from_utf8(xmp) else {
        return Ok(None);
    };
    let bytes = src.as_bytes();
    let mut bindings: [(usize, &str, bool); MAX_ITEM_NS_BINDINGS] =
        [(0, "", false); MAX_ITEM_NS_BINDINGS];
    let mut bind_len = 0usize;
    let mut depth = 0usize;
    let mut target: Option<(usize, usize)> = None;
    let mut pos = 0usize;
    while let Some(rel) = bytes[pos..].iter().position(|&b| b == b'<') {
        let lt = pos + rel;
        if bytes[lt..].starts_with(b"<!--") {
            let Some(end) = src[lt + 4..].find("-->") else {
                break;
            };
            pos = lt + 4 + end + 3;
            continue;
        }
        if bytes[lt..].starts_with(b"<![CDATA[") {
            let Some(end) = src[lt + 9..].find("]]>") else {
                break;
            };
            pos = lt + 9 + end + 3;
            continue;
        }
        if bytes[lt..].starts_with(b"<?") {
            let Some(end) = src[lt + 2..].find("?>") else {
                break;
            };
            pos = lt + 2 + end + 2;
            continue;
        }
        if matches!(bytes.get(lt + 1), Some(b'/' | b'!') | None) {
            if bytes.get(lt + 1) == Some(&b'/') && depth > 0 {
                while bind_len > 0 && bindings[bind_len - 1].0 == depth {
                    bind_len -= 1;
                }
                depth -= 1;
            }
            let Some(end) = bytes[lt + 1..].iter().position(|&b| b == b'>') else {
                break;
            };
            pos = lt + 2 + end;
            continue;
        }
        // Skip element name.
        let mut i = lt + 1;
        while i < bytes.len() && !matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'>') {
            i += 1;
        }
        let attrs_start = i;
        let elem_depth = depth.saturating_add(1);
        let saved_bind_len = bind_len;
        let mut self_closing = false;
        let mut malformed_tag = false;
        // Pass 1: record local `xmlns:*` bindings (and shadows of active item
        // prefixes) so attribute order cannot hide or override `Item:*`.
        loop {
            match next_xml_attr(src, bytes, &mut i) {
                AttrStep::Attr(name, val, _, _) => {
                    if let Some(pfx) = name.strip_prefix("xmlns:") {
                        let is_item = val == GCONTAINER_ITEM_NS;
                        if is_item || is_item_prefix(&bindings[..bind_len], pfx) {
                            if bind_len >= MAX_ITEM_NS_BINDINGS {
                                return Ok(None);
                            }
                            bindings[bind_len] = (elem_depth, pfx, is_item);
                            bind_len += 1;
                        }
                    }
                }
                AttrStep::End { self_closing: sc } => {
                    self_closing = sc;
                    break;
                }
                AttrStep::Malformed => {
                    malformed_tag = true;
                    break;
                }
            }
        }
        let tag_end = i;
        if malformed_tag {
            return Ok(None);
        }
        // Pass 2: match `Semantic="GainMap"` and `Length` strictly against
        // prefixes currently bound to `GCONTAINER_ITEM_NS` so a trailing
        // `other:Length` or `other:Semantic` never overwrites the real span.
        if bind_len > 0 {
            let active = &bindings[..bind_len];
            let mut j = attrs_start;
            let mut has_gain_map_sem = false;
            let mut len_attr: Option<(usize, usize)> = None;
            while let AttrStep::Attr(name, val, vs, ve) = next_xml_attr(src, bytes, &mut j) {
                if let Some((pfx, local)) = name.split_once(':')
                    && pfx != "xmlns"
                    && is_item_prefix(active, pfx)
                {
                    if local == "Semantic" && val == "GainMap" {
                        has_gain_map_sem = true;
                    } else if local == "Length"
                        && len_attr.is_none()
                        && !val.is_empty()
                        && val.bytes().all(|b| b.is_ascii_digit())
                    {
                        len_attr = Some((vs, ve));
                    }
                }
            }
            if has_gain_map_sem && let Some(span) = len_attr {
                target = Some(span);
                break;
            }
        }
        if self_closing {
            bind_len = saved_bind_len;
        } else {
            depth = elem_depth;
        }
        pos = tag_end.max(lt + 1);
    }

    let Some((vs, ve)) = target else {
        return Ok(None);
    };
    let repl = new_len.to_string();
    if &src[vs..ve] == repl.as_str() {
        return Ok(None);
    }
    let out_len = xmp
        .len()
        .checked_sub(ve - vs)
        .and_then(|v| v.checked_add(repl.len()))
        .ok_or_else(|| ImgError::overflow("gain_map_item_length_xmp", None, None))?;
    budget.check_metadata_bytes(out_len as u64)?;
    let mut out = try_alloc_vec(out_len, budget)?;
    out.extend_from_slice(&xmp[..vs]);
    out.extend_from_slice(repl.as_bytes());
    out.extend_from_slice(&xmp[ve..]);
    Ok(Some(out))
}

fn build_jpeg_app1(prefix: &[u8], body: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    let payload_len = prefix
        .len()
        .checked_add(body.len())
        .ok_or_else(|| ImgError::overflow("jpeg_app1_len", None, None))?;
    if payload_len > JPEG_MAX_SEGMENT_PAYLOAD {
        return Err(ImgError::malformed_bounds(
            "metadata payload exceeds JPEG APP1 segment limit",
            None,
            JPEG_MAX_SEGMENT_PAYLOAD as u64,
            payload_len as u64,
        ));
    }
    let mut seg = try_alloc_vec(4 + payload_len, budget)?;
    seg.extend_from_slice(&[0xFF, 0xE1]);
    seg.extend_from_slice(&((2 + payload_len) as u16).to_be_bytes());
    seg.extend_from_slice(prefix);
    seg.extend_from_slice(body);
    Ok(seg)
}

#[cfg(feature = "jpeg_encode")]
fn inject_jpeg_xmp(jpeg: &[u8], xmp: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    if jpeg.len() < 2 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return Err(ImgError::malformed(
            "encoded JPEG missing SOI marker",
            Some(0),
        ));
    }
    let payload_len = JPEG_XMP_PREFIX
        .len()
        .checked_add(xmp.len())
        .ok_or_else(|| ImgError::overflow("jpeg_xmp_len", None, None))?;
    if payload_len > JPEG_MAX_SEGMENT_PAYLOAD {
        return Err(ImgError::malformed_bounds(
            "XMP payload exceeds JPEG APP1 segment limit",
            None,
            (JPEG_MAX_SEGMENT_PAYLOAD - JPEG_XMP_PREFIX.len()) as u64,
            xmp.len() as u64,
        ));
    }
    // Insert after SOI and any leading APP0 / APP1 Exif segments.
    let mut insert_at = 2usize;
    while insert_at + 4 <= jpeg.len() && jpeg[insert_at] == 0xFF {
        let marker = jpeg[insert_at + 1];
        if marker != 0xE0 && marker != 0xE1 {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([
            jpeg[insert_at + 2],
            jpeg[insert_at + 3],
        ]));
        if seg_len < 2 || insert_at + 2 + seg_len > jpeg.len() {
            break;
        }
        if marker == 0xE1
            && !jpeg[insert_at + 4..insert_at + 2 + seg_len].starts_with(JPEG_EXIF_PREFIX)
        {
            break;
        }
        insert_at += 2 + seg_len;
    }

    let total = jpeg
        .len()
        .checked_add(4 + payload_len)
        .ok_or_else(|| ImgError::overflow("jpeg_xmp_total", None, None))?;
    let peak = (total as u64)
        .checked_add(jpeg.len() as u64)
        .ok_or_else(|| ImgError::overflow("jpeg_xmp_peak", None, None))?;
    budget.check_alloc_bytes(peak)?;
    let mut out = try_alloc_vec(total, budget)?;
    out.extend_from_slice(&jpeg[..insert_at]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&((2 + payload_len) as u16).to_be_bytes());
    out.extend_from_slice(JPEG_XMP_PREFIX);
    out.extend_from_slice(xmp);
    out.extend_from_slice(&jpeg[insert_at..]);
    Ok(out)
}

#[cfg(feature = "png")]
fn inject_png_xmp(png: &[u8], xmp: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    if !png.starts_with(PNG_SIG) {
        return Err(ImgError::malformed(
            "encoded PNG missing signature",
            Some(0),
        ));
    }
    let chunk_data_len = PNG_XMP_ITXT_PREFIX
        .len()
        .checked_add(xmp.len())
        .ok_or_else(|| ImgError::overflow("png_xmp_len", None, None))?;
    if chunk_data_len > i32::MAX as usize {
        return Err(ImgError::malformed_bounds(
            "XMP payload exceeds PNG chunk length limit",
            None,
            i32::MAX as u64,
            chunk_data_len as u64,
        ));
    }
    // Insert right before the first IDAT chunk (after IHDR and color/eXIf chunks).
    let mut pos = PNG_SIG.len();
    let mut insert_at = None;
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let ctype = &png[pos + 4..pos + 8];
        if ctype == b"IDAT" || ctype == b"IEND" {
            insert_at = Some(pos);
            break;
        }
        let next = pos
            .checked_add(12)
            .and_then(|v| v.checked_add(len))
            .ok_or_else(|| ImgError::overflow("png_xmp_walk", None, None))?;
        if next > png.len() {
            return Err(ImgError::malformed(
                "truncated encoded PNG chunk",
                Some(pos as u64),
            ));
        }
        pos = next;
    }
    let insert_at =
        insert_at.ok_or_else(|| ImgError::malformed("encoded PNG missing IDAT chunk", None))?;

    let total = png
        .len()
        .checked_add(12)
        .and_then(|v| v.checked_add(chunk_data_len))
        .ok_or_else(|| ImgError::overflow("png_xmp_total", None, None))?;
    let peak = (total as u64)
        .checked_add(png.len() as u64)
        .ok_or_else(|| ImgError::overflow("png_xmp_peak", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let mut crc = libimg_io::deflate::Crc32::new();
    crc.update(b"iTXt");
    crc.update(PNG_XMP_ITXT_PREFIX);
    crc.update(xmp);

    let mut out = try_alloc_vec(total, budget)?;
    out.extend_from_slice(&png[..insert_at]);
    out.extend_from_slice(&(chunk_data_len as u32).to_be_bytes());
    out.extend_from_slice(b"iTXt");
    out.extend_from_slice(PNG_XMP_ITXT_PREFIX);
    out.extend_from_slice(xmp);
    out.extend_from_slice(&crc.finalize().to_be_bytes());
    out.extend_from_slice(&png[insert_at..]);
    Ok(out)
}

#[cfg(feature = "webp")]
fn inject_webp_xmp(
    webp: &[u8],
    width: u32,
    height: u32,
    xmp: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    if webp.len() < 20 || &webp[0..4] != b"RIFF" || &webp[8..12] != b"WEBP" {
        return Err(ImgError::malformed(
            "encoded WebP missing RIFF/WEBP header",
            Some(0),
        ));
    }
    if width == 0 || height == 0 || width > (1 << 24) || height > (1 << 24) {
        return Err(ImgError::malformed(
            "WebP dimensions out of VP8X range",
            None,
        ));
    }
    let has_vp8x = &webp[12..16] == b"VP8X"
        && webp.len() >= 30
        && u32::from_le_bytes([webp[16], webp[17], webp[18], webp[19]]) == 10;
    let vp8x_add = if has_vp8x { 0usize } else { 18usize };
    let pad = xmp.len() & 1;
    let xmp_chunk_len = 8usize
        .checked_add(xmp.len())
        .and_then(|v| v.checked_add(pad))
        .ok_or_else(|| ImgError::overflow("webp_xmp_chunk_len", None, None))?;
    let total = webp
        .len()
        .checked_add(vp8x_add)
        .and_then(|v| v.checked_add(xmp_chunk_len))
        .ok_or_else(|| ImgError::overflow("webp_xmp_total", None, None))?;
    let riff_size = u32::try_from(total - 8).map_err(|_| {
        ImgError::malformed_bounds(
            "WebP with XMP exceeds RIFF 32-bit size limit",
            None,
            u64::from(u32::MAX),
            (total - 8) as u64,
        )
    })?;
    let peak = (total as u64)
        .checked_add(webp.len() as u64)
        .ok_or_else(|| ImgError::overflow("webp_xmp_peak", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let mut out = try_alloc_vec(total, budget)?;
    if has_vp8x {
        out.extend_from_slice(webp);
        out[4..8].copy_from_slice(&riff_size.to_le_bytes());
        out[20] |= VP8X_FLAG_XMP;
    } else {
        let mut flags = VP8X_FLAG_XMP;
        // RFC 9649 §3.5: VP8L signature 0x2f followed by 32-bit LE header where
        // bit 28 (byte 4 bit 4) is `alpha_is_used`.
        if &webp[12..16] == b"VP8L"
            && webp.len() >= 25
            && webp[20] == 0x2F
            && (webp[24] & 0x10) != 0
        {
            flags |= VP8X_FLAG_ALPHA;
        }
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WEBP");
        out.extend_from_slice(b"VP8X");
        out.extend_from_slice(&10u32.to_le_bytes());
        out.extend_from_slice(&[flags, 0, 0, 0]);
        let wm1 = (width - 1).to_le_bytes();
        let hm1 = (height - 1).to_le_bytes();
        out.extend_from_slice(&wm1[..3]);
        out.extend_from_slice(&hm1[..3]);
        out.extend_from_slice(&webp[12..]);
    }
    out.extend_from_slice(b"XMP ");
    out.extend_from_slice(&(xmp.len() as u32).to_le_bytes());
    out.extend_from_slice(xmp);
    if pad == 1 {
        out.push(0);
    }
    Ok(out)
}

#[cfg(feature = "jxl")]
fn inject_jxl_xmp(jxl: &[u8], xmp: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    let box_overhead = |n: usize| -> usize {
        if 8u64 + n as u64 <= u64::from(u32::MAX) {
            8
        } else {
            16
        }
    };
    let write_box = |out: &mut Vec<u8>, btype: &[u8; 4], payload: &[u8]| {
        let total = 8u64 + payload.len() as u64;
        if total <= u64::from(u32::MAX) {
            out.extend_from_slice(&(total as u32).to_be_bytes());
            out.extend_from_slice(btype);
        } else {
            out.extend_from_slice(&1u32.to_be_bytes());
            out.extend_from_slice(btype);
            out.extend_from_slice(&(16u64 + payload.len() as u64).to_be_bytes());
        }
        out.extend_from_slice(payload);
    };

    let xml_box_len = box_overhead(xmp.len())
        .checked_add(xmp.len())
        .ok_or_else(|| ImgError::overflow("jxl_xmp_box_len", None, None))?;

    if jxl.starts_with(&JXL_CONTAINER_MAGIC) {
        // Confirm all existing boxes have explicit finite sizes before appending.
        let mut pos = JXL_CONTAINER_MAGIC.len();
        while pos < jxl.len() {
            if pos + 8 > jxl.len() {
                return Err(ImgError::malformed(
                    "truncated JXL container box",
                    Some(pos as u64),
                ));
            }
            let sz32 = u32::from_be_bytes([jxl[pos], jxl[pos + 1], jxl[pos + 2], jxl[pos + 3]]);
            let sz = match sz32 {
                0 => {
                    return Err(ImgError::unsupported(
                        "cannot append JXL xml box after open-ended box",
                        Some(pos as u64),
                    ));
                }
                1 => {
                    if pos + 16 > jxl.len() {
                        return Err(ImgError::malformed(
                            "truncated JXL extended box header",
                            Some(pos as u64),
                        ));
                    }
                    let ext = u64::from_be_bytes([
                        jxl[pos + 8],
                        jxl[pos + 9],
                        jxl[pos + 10],
                        jxl[pos + 11],
                        jxl[pos + 12],
                        jxl[pos + 13],
                        jxl[pos + 14],
                        jxl[pos + 15],
                    ]);
                    if ext < 16 {
                        return Err(ImgError::malformed(
                            "invalid JXL extended box size",
                            Some(pos as u64),
                        ));
                    }
                    usize::try_from(ext)
                        .map_err(|_| ImgError::overflow("jxl_box_size", Some(ext), None))?
                }
                n if n >= 8 => n as usize,
                _ => {
                    return Err(ImgError::malformed(
                        "invalid JXL box size",
                        Some(pos as u64),
                    ));
                }
            };
            let next = pos
                .checked_add(sz)
                .ok_or_else(|| ImgError::overflow("jxl_box_next", None, None))?;
            if next > jxl.len() {
                return Err(ImgError::malformed(
                    "truncated JXL container box",
                    Some(pos as u64),
                ));
            }
            pos = next;
        }
        let total = jxl
            .len()
            .checked_add(xml_box_len)
            .ok_or_else(|| ImgError::overflow("jxl_xmp_total", None, None))?;
        let peak = (total as u64)
            .checked_add(jxl.len() as u64)
            .ok_or_else(|| ImgError::overflow("jxl_xmp_peak", None, None))?;
        budget.check_alloc_bytes(peak)?;
        let mut out = try_alloc_vec(total, budget)?;
        out.extend_from_slice(jxl);
        write_box(&mut out, b"xml ", xmp);
        Ok(out)
    } else if jxl.starts_with(&[0xFF, 0x0A]) {
        let total = 32usize
            .checked_add(box_overhead(jxl.len()))
            .and_then(|v| v.checked_add(jxl.len()))
            .and_then(|v| v.checked_add(xml_box_len))
            .ok_or_else(|| ImgError::overflow("jxl_xmp_wrap_total", None, None))?;
        let peak = (total as u64)
            .checked_add(jxl.len() as u64)
            .ok_or_else(|| ImgError::overflow("jxl_xmp_wrap_peak", None, None))?;
        budget.check_alloc_bytes(peak)?;
        let mut out = try_alloc_vec(total, budget)?;
        out.extend_from_slice(&JXL_CONTAINER_MAGIC);
        out.extend_from_slice(&20u32.to_be_bytes());
        out.extend_from_slice(b"ftypjxl \x00\x00\x00\x00jxl ");
        write_box(&mut out, b"jxlc", jxl);
        write_box(&mut out, b"xml ", xmp);
        Ok(out)
    } else {
        Err(ImgError::malformed(
            "encoded JXL missing signature",
            Some(0),
        ))
    }
}

#[inline]
fn read_u16(b: &[u8], big_endian: bool) -> u16 {
    if big_endian {
        u16::from_be_bytes([b[0], b[1]])
    } else {
        u16::from_le_bytes([b[0], b[1]])
    }
}

#[inline]
fn read_u32(b: &[u8], big_endian: bool) -> u32 {
    if big_endian {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

#[inline]
fn read_u64(b: &[u8], big_endian: bool) -> u64 {
    let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    if big_endian {
        u64::from_be_bytes(arr)
    } else {
        u64::from_le_bytes(arr)
    }
}
