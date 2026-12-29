//! M22 Wave 2/4 integration tests (pure-image / IO / sidecar primitives):
//! - 3-way disjoint XMP merge (`merge_xmp_disjoint`) with verbatim foreign
//!   namespace preservation, multi-prefix URIs, prefix collisions, and all 4
//!   `XmpConflictKind` diagnostics
//! - Hierarchical keyword delimiter bridge (`|` <-> `/`) & `ColorLabelMap`
//! - `ResourceBudget`-bounded ZIP / `.eip` span inspector (`inspect_zip_*`)
//!   including ZIP64, zero-payload-read proof, and traversal/symlink/bomb guards
//! - Unified zero-pixel `probe_container_metadata` across JPEG/PNG/WebP/AVIF/JXL/TIFF
//!   + `inspect_icc_profile`
//! - W1 R2 P3 regressions (`metadata.rs` `item_pfx` stack & `xmp.rs` `rdf:RDF` attrs)

#![cfg(all(
    not(target_arch = "wasm32"),
    feature = "jpeg",
    feature = "jpeg_encode",
    feature = "png",
    feature = "webp",
    feature = "avif",
    feature = "jxl",
    feature = "tiff",
))]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use libimg::codec::{
    GainMap, GainMapImageFormat, GainMapKind, JpegEncodeOptions, encode_format_with_policy_and_xmp,
    encode_jpeg_with_budget, scrub_gain_map,
};
use libimg::core::{
    AlphaMode, BudgetKind, Cicp, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    MetadataPolicy, Orientation, PixelFormat, Primaries, ResourceBudget, TransferFn, XmpDocument,
    scrub_xmp,
};
use libimg::io::{ByteSource, MeteredSource, SliceSource};
use libimg::ops::icc::ColorProfile;
use libimg::{
    CodecFormat, ColorLabelEntry, ColorLabelMap, DecodedImage, EipEntryRole, KeywordDelimiter,
    KeywordDiagnosticKind, KeywordEscapeMode, MAX_URGENCY, MAX_ZIP_ENTRIES, MetadataProbeOptions,
    XmpConflictKind, XmpFieldValue, ZipCompression, ZipInspectOptions,
    convert_hierarchical_keyword, convert_hierarchical_keywords, inspect_icc_profile,
    inspect_zip_bytes, inspect_zip_source, inspect_zip_source_with_options,
    join_hierarchical_keyword, merge_xmp_disjoint, parse_exif_summary, parse_xmp_summary,
    probe_container_metadata, probe_container_metadata_bytes, split_hierarchical_keyword,
};

/// Sparse `ByteSource` backed by a small prefix + suffix with a forbidden gap
/// in `[gap_start, gap_end)` that counts any read overlapping the gap.
struct GuardedGapSource {
    prefix: Vec<u8>,
    gap_len: u64,
    suffix: Vec<u8>,
    gap_hits: Arc<AtomicU64>,
}

impl GuardedGapSource {
    fn total_len(&self) -> u64 {
        self.prefix.len() as u64 + self.gap_len + self.suffix.len() as u64
    }
}

impl ByteSource for GuardedGapSource {
    fn len(&self) -> Option<u64> {
        Some(self.total_len())
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        let total = self.total_len();
        if offset >= total || dst.is_empty() {
            return Ok(0);
        }
        let n = usize::try_from((total - offset).min(dst.len() as u64)).unwrap();
        let end = offset + n as u64;
        let gap_start = self.prefix.len() as u64;
        let gap_end = gap_start + self.gap_len;
        if offset < gap_end && end > gap_start {
            self.gap_hits.fetch_add(1, Ordering::Relaxed);
            return Err(ImgError::malformed(
                "forbidden read into guarded payload gap",
                Some(offset),
            ));
        }
        if end <= gap_start {
            let s = offset as usize;
            dst[..n].copy_from_slice(&self.prefix[s..s + n]);
        } else {
            let s = (offset - gap_end) as usize;
            dst[..n].copy_from_slice(&self.suffix[s..s + n]);
        }
        Ok(n)
    }
}

struct NonSeekableSource(Vec<u8>);

impl ByteSource for NonSeekableSource {
    fn len(&self) -> Option<u64> {
        Some(self.0.len() as u64)
    }
    fn is_seekable(&self) -> bool {
        false
    }
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        let s = offset as usize;
        if s >= self.0.len() {
            return Ok(0);
        }
        let n = (self.0.len() - s).min(dst.len());
        dst[..n].copy_from_slice(&self.0[s..s + n]);
        Ok(n)
    }
}

#[test]
fn xmp_merge_disjoint_mapped_and_foreign_verbatim() {
    let budget = ResourceBudget::default();
    let base_xml = concat!(
        "<?xpacket begin='\u{feff}' id='W5M0MpCehiHzreSzNTczkc9d'?>\n",
        "<!-- keep comment verbatim -->\n",
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n",
        " <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n",
        "  <rdf:Description rdf:about=\"\"\n",
        "    xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n",
        "    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n",
        "    xmlns:lr=\"http://ns.adobe.com/lightroom/1.0/\"\n",
        "    xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"\n",
        "    xmlns:vendor=\"https://example.invalid/ns/vendor/1.0/\"\n",
        "    xmlns:pm=\"http://ns.camerabits.com/photomechanic/1.0/\"\n",
        "   xmp:Rating=\"2\"\n",
        "   xmp:Label=\"Yellow\"\n",
        "   vendor:opaque='keep &amp; exact  spacing'\n",
        "   pm:Tagged=\"True\"\n",
        "   crs:Exposure2012=\"+0.25\"\n",
        "   crs:Contrast2012=\"10\">\n",
        "   <vendor:history><rdf:Seq><rdf:li><![CDATA[raw<data>&123]]></rdf:li></rdf:Seq></vendor:history>\n",
        "   <crs:MaskGroupBasedCorrections><rdf:Seq><rdf:li crs:What=\"Mask/AI\"/></rdf:Seq></crs:MaskGroupBasedCorrections>\n",
        "  </rdf:Description>\n",
        " </rdf:RDF>\n",
        "</x:xmpmeta>\n",
    );

    let base = XmpDocument::parse(base_xml.as_bytes(), &budget).unwrap();
    let mut ours = base.clone();
    ours.metadata.rating = Some(5);
    ours.metadata.label = None; // one-sided delete
    ours.metadata.keywords = vec!["alps".to_owned(), "dawn".to_owned()];
    ours.metadata.rights = Some("© 2026 Studio".to_owned()); // convergent
    ours.crs.exposure_2012 = Some(0.75);

    let mut theirs = base.clone();
    theirs.metadata.urgency = Some(3);
    theirs.metadata.title = Some("First Light".to_owned());
    theirs.metadata.hierarchical_keywords = vec!["Places|Alps".to_owned()];
    theirs.metadata.rights = Some("© 2026 Studio".to_owned()); // convergent
    theirs.crs.contrast_2012 = Some(-15.0);
    theirs.crs.tone_curve_pv2012 = vec![(0, 0), (128, 140), (255, 255)];

    let merged = merge_xmp_disjoint(&base, &ours, &theirs, &budget).unwrap();
    assert!(
        merged.is_clean(),
        "unexpected conflicts: {:?}",
        merged.conflicts
    );
    assert!(!merged.has_conflicts());
    assert_eq!(merged.document.metadata.rating, Some(5));
    assert_eq!(merged.document.metadata.label, None);
    assert_eq!(merged.document.metadata.urgency, Some(3));
    assert_eq!(
        merged.document.metadata.title.as_deref(),
        Some("First Light")
    );
    assert_eq!(
        merged.document.metadata.rights.as_deref(),
        Some("© 2026 Studio")
    );
    assert_eq!(merged.document.metadata.keywords, vec!["alps", "dawn"]);
    assert_eq!(
        merged.document.metadata.hierarchical_keywords,
        vec!["Places|Alps"]
    );
    assert_eq!(merged.document.crs.exposure_2012, Some(0.75));
    assert_eq!(merged.document.crs.contrast_2012, Some(-15.0));
    assert_eq!(
        merged.document.crs.tone_curve_pv2012,
        vec![(0, 0), (128, 140), (255, 255)]
    );

    let xml = merged.document.to_xml_with_budget(&budget).unwrap();
    assert!(xml.contains("<!-- keep comment verbatim -->"));
    assert!(xml.contains("vendor:opaque='keep &amp; exact  spacing'"));
    assert!(xml.contains("pm:Tagged=\"True\""));
    assert!(xml.contains("<![CDATA[raw<data>&123]]>"));
    assert!(xml.contains("crs:What=\"Mask/AI\""));
    // Round-trip re-parse matches.
    let reparsed = XmpDocument::parse(xml.as_bytes(), &budget).unwrap();
    assert_eq!(reparsed.metadata, merged.document.metadata);
    assert_eq!(reparsed.crs, merged.document.crs);
}

#[test]
fn xmp_merge_conflicts_multiprefix_and_budget() {
    let budget = ResourceBudget::default();
    let base_xml = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description rdf:about=\"\"",
        " xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"",
        " xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"",
        " xmlns:a=\"https://example.invalid/a/\"",
        " xmp:Rating=\"3\" xmp:Label=\"Red\" crs:Exposure2012=\"0.0\"",
        " a:shared=\"v0\" a:keep=\"orig\"/>",
        "</rdf:RDF></x:xmpmeta>"
    );
    let ours_xml = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description rdf:about=\"\"",
        " xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"",
        " xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"",
        " xmlns:v1=\"https://example.invalid/a/\"",
        " xmlns:p=\"https://example.invalid/ours/\"",
        " xmp:Rating=\"4\" xmp:Label=\"Green\" crs:Contrast2012=\"5\"",
        " v1:shared=\"ours_val\" v1:keep=\"orig\" v1:same=\"eq\" p:tag=\"from_ours\"/>",
        "</rdf:RDF></x:xmpmeta>"
    );
    let theirs_xml = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description rdf:about=\"\"",
        " xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"",
        " xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"",
        " xmlns:v2=\"https://example.invalid/a/\"",
        " xmlns:p=\"https://example.invalid/theirs/\"",
        " xmp:Rating=\"5\" crs:Exposure2012=\"+1.0\" crs:Contrast2012=\"20\"",
        " v2:shared=\"theirs_val\" v2:keep=\"orig\" v2:same=\"eq\" p:tag=\"from_theirs\"/>",
        "</rdf:RDF></x:xmpmeta>"
    );

    let base = XmpDocument::parse(base_xml.as_bytes(), &budget).unwrap();
    let ours = XmpDocument::parse(ours_xml.as_bytes(), &budget).unwrap();
    let theirs = XmpDocument::parse(theirs_xml.as_bytes(), &budget).unwrap();

    let res = merge_xmp_disjoint(&base, &ours, &theirs, &budget).unwrap();
    assert!(res.has_conflicts());

    let find = |local: &str| {
        res.conflicts
            .iter()
            .find(|c| c.local_name == local)
            .unwrap()
    };
    assert_eq!(find("Rating").kind, XmpConflictKind::BothModified);
    assert_eq!(find("Rating").base, XmpFieldValue::Scalar("3".to_owned()));
    assert_eq!(find("Rating").ours, XmpFieldValue::Scalar("4".to_owned()));
    assert_eq!(find("Rating").theirs, XmpFieldValue::Scalar("5".to_owned()));
    assert_eq!(
        find("Label").kind,
        XmpConflictKind::OursModifiedTheirsDeleted
    );
    assert_eq!(
        find("Exposure2012").kind,
        XmpConflictKind::OursDeletedTheirsModified
    );
    assert_eq!(find("Contrast2012").kind, XmpConflictKind::BothAdded);
    let shared = find("shared");
    assert!(shared.is_foreign);
    assert_eq!(shared.namespace, "https://example.invalid/a/");
    assert_eq!(shared.kind, XmpConflictKind::BothModified);
    // `keep` (unchanged across different prefixes) and `same` (convergent across
    // different prefixes) and `p:tag` (same prefix, DIFFERENT namespace URIs!)
    // must NOT conflict.
    assert_eq!(res.conflicts.len(), 5, "conflicts: {:?}", res.conflicts);

    // Base values retained (neither side clobbered).
    assert_eq!(res.document.metadata.rating, Some(3));
    assert_eq!(res.document.metadata.label.as_deref(), Some("Red"));
    assert_eq!(res.document.crs.exposure_2012, Some(0.0));
    assert_eq!(res.document.crs.contrast_2012, None);

    let out_xml = res.document.to_xml_with_budget(&budget).unwrap();
    assert!(out_xml.contains("a:shared=\"v0\""), "{out_xml}");
    assert!(out_xml.contains("a:keep=\"orig\""), "{out_xml}");
    assert!(out_xml.contains("from_ours"), "{out_xml}");
    assert!(out_xml.contains("from_theirs"), "{out_xml}");
    assert!(
        out_xml.contains("https://example.invalid/ours/"),
        "{out_xml}"
    );
    assert!(
        out_xml.contains("https://example.invalid/theirs/"),
        "{out_xml}"
    );
    // Re-parse and verify both colliding-prefix `p:tag` entries are preserved
    // under their distinct URIs (no conflict when merged against self).
    let reparsed = XmpDocument::parse(out_xml.as_bytes(), &budget).unwrap();
    let self_merge = merge_xmp_disjoint(&reparsed, &reparsed, &reparsed, &budget).unwrap();
    assert!(self_merge.is_clean());

    // Fresh `XmpDocument::new()` base with disjoint foreign additions.
    let empty = XmpDocument::new();
    let o_only = XmpDocument::parse(
        br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:o="https://example.invalid/o/" o:k="1"/></rdf:RDF></x:xmpmeta>"#,
        &budget,
    )
    .unwrap();
    let t_only = XmpDocument::parse(
        br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:t="https://example.invalid/t/"><t:node>hi</t:node></rdf:Description></rdf:RDF></x:xmpmeta>"#,
        &budget,
    )
    .unwrap();
    let fresh_res = merge_xmp_disjoint(&empty, &o_only, &t_only, &budget).unwrap();
    assert!(fresh_res.is_clean());
    let fresh_xml = fresh_res.document.to_xml().unwrap();
    assert!(fresh_xml.contains("o:k=\"1\"") && fresh_xml.contains("<t:node>hi</t:node>"));

    // Tight budget fails closed.
    let tight = ResourceBudget {
        max_metadata_bytes: 64,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        merge_xmp_disjoint(&base, &ours, &theirs, &tight),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

#[test]
fn keyword_delimiter_bridge_and_color_label_map() {
    let budget = ResourceBudget::default();

    // Lossless round-trip under Escape mode (literal `/`, `|`, `\`, Unicode).
    let segs = ["Places", "A/B", "C|D", r"E\F", "東京"];
    let pipe = join_hierarchical_keyword(&segs, KeywordDelimiter::Pipe, KeywordEscapeMode::Escape);
    assert_eq!(
        split_hierarchical_keyword(&pipe, KeywordDelimiter::Pipe, KeywordEscapeMode::Escape),
        segs
    );
    let (slash, diags) = convert_hierarchical_keyword(
        &pipe,
        KeywordDelimiter::Pipe,
        KeywordDelimiter::Slash,
        KeywordEscapeMode::Escape,
        &budget,
    )
    .unwrap();
    assert!(
        diags
            .iter()
            .any(|d| d.kind == KeywordDiagnosticKind::LiteralTargetDelimiter)
    );
    assert!(
        diags
            .iter()
            .any(|d| d.kind == KeywordDiagnosticKind::LiteralBackslash)
    );
    assert_eq!(
        split_hierarchical_keyword(&slash, KeywordDelimiter::Slash, KeywordEscapeMode::Escape),
        segs
    );
    let (back, _) = convert_hierarchical_keyword(
        &slash,
        KeywordDelimiter::Slash,
        KeywordDelimiter::Pipe,
        KeywordEscapeMode::Escape,
        &budget,
    )
    .unwrap();
    assert_eq!(back, pipe);

    // WarnOnly detects collision between distinct inputs, not identical duplicates.
    let rep = convert_hierarchical_keywords(
        &["Gear|24/70", "Gear|24|70", "Gear|24/70", "A||B"],
        KeywordDelimiter::Pipe,
        KeywordDelimiter::Slash,
        KeywordEscapeMode::WarnOnly,
        &budget,
    )
    .unwrap();
    assert_eq!(
        rep.keywords,
        vec!["Gear/24/70", "Gear/24/70", "Gear/24/70", "A//B"]
    );
    assert!(rep.has_warnings() && rep.has_collisions());
    let colls: Vec<_> = rep
        .diagnostics
        .iter()
        .filter(|d| d.kind == KeywordDiagnosticKind::OutputCollision)
        .collect();
    assert_eq!(colls.len(), 1, "colls: {colls:?}");
    assert_eq!(colls[0].index, 1);
    assert_eq!(colls[0].collides_with_index, Some(0));
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.kind == KeywordDiagnosticKind::EmptySegment)
    );

    // Invalid escape (trailing `\` and `\x`) and illegal XML 1.0 char.
    let (esc_out, esc_diags) = convert_hierarchical_keyword(
        r"A\x|",
        KeywordDelimiter::Pipe,
        KeywordDelimiter::Slash,
        KeywordEscapeMode::Escape,
        &budget,
    )
    .unwrap();
    assert_eq!(esc_out, r"A\\x/");
    assert!(
        esc_diags
            .iter()
            .any(|d| d.kind == KeywordDiagnosticKind::InvalidEscape)
    );
    assert!(
        convert_hierarchical_keyword(
            "bad\0tag",
            KeywordDelimiter::Pipe,
            KeywordDelimiter::Slash,
            KeywordEscapeMode::Escape,
            &budget,
        )
        .is_err()
    );
    let tiny = ResourceBudget {
        max_metadata_bytes: 8,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        convert_hierarchical_keyword(
            "this|is|way|too|long|for|eight|bytes",
            KeywordDelimiter::Pipe,
            KeywordDelimiter::Slash,
            KeywordEscapeMode::Escape,
            &tiny,
        ),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // ColorLabelMap presets & custom localized table.
    let lr = ColorLabelMap::lightroom();
    assert_eq!(lr.urgency_to_label(0).unwrap(), None);
    assert_eq!(lr.urgency_to_label(1).unwrap(), Some("Red"));
    assert_eq!(lr.urgency_to_label(5).unwrap(), Some("Purple"));
    assert_eq!(lr.urgency_to_label(6).unwrap(), None);
    assert!(lr.urgency_to_label(MAX_URGENCY + 1).is_err());
    assert_eq!(lr.label_to_urgency("  green "), Some(3));
    assert_eq!(lr.label_to_urgency(""), None);
    assert_eq!(lr.label_to_urgency("Unknown"), None);

    let pm = ColorLabelMap::photo_mechanic();
    assert_eq!(pm.entries().len(), 8);
    assert_eq!(pm.urgency_to_label(1).unwrap(), Some("Winner"));
    assert_eq!(pm.urgency_to_label(8).unwrap(), Some("Trash"));

    let de = ColorLabelMap::from_entries([(3, "Grün"), (1, "Rot")]).unwrap();
    assert_eq!(de.entries()[0].urgency, 1);
    assert_eq!(de.label_to_urgency("GRÜN"), Some(3));
    assert!(ColorLabelMap::from_entries([(0, "None")]).is_err());
    assert!(ColorLabelMap::from_entries([(9, "Bad")]).is_err());
    assert!(ColorLabelMap::from_entries([(1, "   ")]).is_err());
    assert!(ColorLabelMap::from_entries([(1, "Red"), (1, "Blue")]).is_err());
    assert!(ColorLabelMap::from_entries([(1, "Red"), (2, "red")]).is_err());
    assert!(ColorLabelMap::from_entries([(1, "Bad\x07")]).is_err());
    let entries_vec: Vec<ColorLabelEntry> = de.clone().into();
    let de2 = ColorLabelMap::try_from(entries_vec).unwrap();
    assert_eq!(de, de2);
    let bad_entries = vec![ColorLabelEntry {
        urgency: 0,
        label: "Nope".to_owned(),
    }];
    assert!(ColorLabelMap::try_from(bad_entries).is_err());
}

struct ZipSpec<'a> {
    name: &'a [u8],
    lfh_name: Option<&'a [u8]>,
    method: u16,
    lfh_method: Option<u16>,
    flags: u16,
    payload: &'a [u8],
    uncomp_size: u32,
    version_made_by: u16,
    ext_attrs: u32,
    lfh_offset_override: Option<u32>,
}

impl<'a> ZipSpec<'a> {
    fn stored(name: &'a str, payload: &'a [u8]) -> Self {
        Self {
            name: name.as_bytes(),
            lfh_name: None,
            method: 0,
            lfh_method: None,
            flags: 0,
            payload,
            uncomp_size: payload.len() as u32,
            version_made_by: 20,
            ext_attrs: 0,
            lfh_offset_override: None,
        }
    }
}

fn push_lfh(
    out: &mut Vec<u8>,
    name: &[u8],
    method: u16,
    flags: u16,
    comp: u32,
    uncomp: u32,
    extra: &[u8],
) {
    out.extend_from_slice(b"PK\x03\x04");
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&method.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // mtime
    out.extend_from_slice(&0u16.to_le_bytes()); // mdate
    out.extend_from_slice(&0u32.to_le_bytes()); // crc32
    out.extend_from_slice(&comp.to_le_bytes());
    out.extend_from_slice(&uncomp.to_le_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&(extra.len() as u16).to_le_bytes());
    out.extend_from_slice(name);
    out.extend_from_slice(extra);
}

fn push_cdfh(out: &mut Vec<u8>, s: &ZipSpec<'_>, comp: u32, lfh_off: u32, extra: &[u8]) {
    out.extend_from_slice(b"PK\x01\x02");
    out.extend_from_slice(&s.version_made_by.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&s.flags.to_le_bytes());
    out.extend_from_slice(&s.method.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // mtime+mdate
    out.extend_from_slice(&0u32.to_le_bytes()); // crc32
    out.extend_from_slice(&comp.to_le_bytes());
    out.extend_from_slice(&s.uncomp_size.to_le_bytes());
    out.extend_from_slice(&(s.name.len() as u16).to_le_bytes());
    out.extend_from_slice(&(extra.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out.extend_from_slice(&0u16.to_le_bytes()); // disk start
    out.extend_from_slice(&0u16.to_le_bytes()); // int attrs
    out.extend_from_slice(&s.ext_attrs.to_le_bytes());
    out.extend_from_slice(&lfh_off.to_le_bytes());
    out.extend_from_slice(s.name);
    out.extend_from_slice(extra);
}

fn push_eocd(out: &mut Vec<u8>, count: u16, cd_size: u32, cd_off: u32, comment: &[u8]) {
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&(comment.len() as u16).to_le_bytes());
    out.extend_from_slice(comment);
}

fn build_zip(specs: &[ZipSpec<'_>], comment: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut offsets = Vec::with_capacity(specs.len());
    for s in specs {
        if let Some(ov) = s.lfh_offset_override {
            offsets.push(ov);
            continue;
        }
        offsets.push(out.len() as u32);
        push_lfh(
            &mut out,
            s.lfh_name.unwrap_or(s.name),
            s.lfh_method.unwrap_or(s.method),
            s.flags,
            s.payload.len() as u32,
            s.uncomp_size,
            &[],
        );
        out.extend_from_slice(s.payload);
    }
    let cd_off = out.len() as u32;
    for (s, &off) in specs.iter().zip(&offsets) {
        push_cdfh(&mut out, s, s.payload.len() as u32, off, &[]);
    }
    let cd_size = (out.len() as u32) - cd_off;
    push_eocd(&mut out, specs.len() as u16, cd_size, cd_off, comment);
    out
}

#[test]
fn zip_eip_inspector_valid_sparse_zip64_and_attacks() {
    let budget = ResourceBudget::default();

    // 1. Valid synthetic Capture One .eip with decoy EOCD signature in comment.
    let specs = [
        ZipSpec::stored("Manifest.xml", b"<EIP/>"),
        ZipSpec::stored("capture.iiq", b"IIQ_RAW_BYTES"),
        ZipSpec::stored("Settings/", b""),
        ZipSpec::stored("Settings/capture.cos", b"<IMG/>"),
        ZipSpec::stored("Settings/capture.comask", b"MASK"),
        ZipSpec::stored("Profiles/cam.icc", b"ICC"),
        ZipSpec::stored("capture.lcc", b"LCC"),
        ZipSpec::stored("capture.xmp", b"<xmp/>"),
        ZipSpec::stored("notes.txt", b"hello"),
    ];
    let decoy_comment = b"note PK\x05\x06 trailing text";
    let eip = build_zip(&specs, decoy_comment);
    let idx = inspect_zip_bytes(&eip, &budget).unwrap();
    assert!(!idx.is_zip64);
    assert_eq!(idx.entries.len(), 9);
    assert_eq!(idx.comment_len, decoy_comment.len() as u16);
    assert_eq!(
        idx.find_eip_role(EipEntryRole::Manifest).unwrap().name,
        "Manifest.xml"
    );
    let raw = idx.find_eip_role(EipEntryRole::RawImage).unwrap();
    assert!(raw.is_stored());
    assert_eq!(raw.compression, ZipCompression::Stored);
    assert_eq!(
        &eip[raw.data_range.offset as usize..(raw.data_range.offset + raw.data_range.len) as usize],
        b"IIQ_RAW_BYTES"
    );
    assert_eq!(
        idx.get("Settings/").unwrap().eip_role(),
        EipEntryRole::Directory
    );
    assert!(!idx.get("Settings/").unwrap().is_stored());
    assert_eq!(
        idx.get("Settings/capture.cos").unwrap().eip_role(),
        EipEntryRole::Settings
    );
    assert_eq!(
        idx.get("Settings/capture.comask").unwrap().eip_role(),
        EipEntryRole::Mask
    );
    assert_eq!(
        idx.get("Profiles/cam.icc").unwrap().eip_role(),
        EipEntryRole::ColorProfile
    );
    assert_eq!(
        idx.get("capture.lcc").unwrap().eip_role(),
        EipEntryRole::LensCast
    );
    assert_eq!(
        idx.get("capture.xmp").unwrap().eip_role(),
        EipEntryRole::SidecarXmp
    );
    assert_eq!(
        idx.get("notes.txt").unwrap().eip_role(),
        EipEntryRole::Other
    );

    // 2. Sparse 50 MiB stored .iiq: inspector must NEVER touch the payload gap
    //    and must read only a tiny fraction of the archive.
    let gap_len: u64 = 50 * 1024 * 1024;
    let mut prefix = Vec::new();
    push_lfh(
        &mut prefix,
        b"big.iiq",
        0,
        0,
        gap_len as u32,
        gap_len as u32,
        &[],
    );
    let big_spec = ZipSpec {
        uncomp_size: gap_len as u32,
        ..ZipSpec::stored("big.iiq", b"")
    };
    // Place a 66 KiB trailing entry after the gap so the <= 65,557-byte EOCD
    // tail scan never overlaps the forbidden 50 MiB raw payload region.
    let mut suffix2 = Vec::new();
    let pad_off = prefix.len() as u64 + gap_len;
    let pad = vec![b' '; 66_000];
    push_lfh(
        &mut suffix2,
        b"Manifest.xml",
        0,
        0,
        pad.len() as u32,
        pad.len() as u32,
        &[],
    );
    suffix2.extend_from_slice(&pad);
    let cd_off2 = pad_off + suffix2.len() as u64;
    let cd_start_in_suf = suffix2.len();
    push_cdfh(&mut suffix2, &big_spec, gap_len as u32, 0, &[]);
    push_cdfh(
        &mut suffix2,
        &ZipSpec::stored("Manifest.xml", &pad),
        pad.len() as u32,
        pad_off as u32,
        &[],
    );
    let cd_size2 = (suffix2.len() - cd_start_in_suf) as u32;
    push_eocd(&mut suffix2, 2, cd_size2, cd_off2 as u32, b"");
    let gap_hits = Arc::new(AtomicU64::new(0));
    let guarded = GuardedGapSource {
        prefix,
        gap_len,
        suffix: suffix2,
        gap_hits: Arc::clone(&gap_hits),
    };
    let metered = MeteredSource::new(guarded);
    let sparse_idx = inspect_zip_source(&metered, &budget).unwrap();
    assert_eq!(gap_hits.load(Ordering::Relaxed), 0);
    assert!(metered.meter().snapshot().bytes_read < 128 * 1024);
    assert_eq!(
        sparse_idx.get("big.iiq").unwrap().uncompressed_size,
        gap_len
    );

    // 3. Valid ZIP64 archive (extra field 0x0001 + ZIP64 EOCD + locator).
    let mut z64 = Vec::new();
    let payload = b"ZIP64_DATA";
    let mut z64_lfh_extra = Vec::new();
    z64_lfh_extra.extend_from_slice(&0x0001u16.to_le_bytes());
    z64_lfh_extra.extend_from_slice(&16u16.to_le_bytes());
    z64_lfh_extra.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    z64_lfh_extra.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    push_lfh(&mut z64, b"a.dng", 0, 0, u32::MAX, u32::MAX, &z64_lfh_extra);
    z64.extend_from_slice(payload);
    let z64_cd_off = z64.len() as u64;
    let mut z64_cd_extra = Vec::new();
    z64_cd_extra.extend_from_slice(&0x0001u16.to_le_bytes());
    z64_cd_extra.extend_from_slice(&24u16.to_le_bytes());
    z64_cd_extra.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    z64_cd_extra.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    z64_cd_extra.extend_from_slice(&0u64.to_le_bytes());
    let z64_spec = ZipSpec {
        uncomp_size: u32::MAX,
        version_made_by: 45,
        ..ZipSpec::stored("a.dng", payload)
    };
    push_cdfh(&mut z64, &z64_spec, u32::MAX, u32::MAX, &z64_cd_extra);
    let z64_cd_size = z64.len() as u64 - z64_cd_off;
    let z64_eocd_off = z64.len() as u64;
    z64.extend_from_slice(b"PK\x06\x06");
    z64.extend_from_slice(&44u64.to_le_bytes()); // size remaining
    z64.extend_from_slice(&45u16.to_le_bytes());
    z64.extend_from_slice(&45u16.to_le_bytes());
    z64.extend_from_slice(&0u32.to_le_bytes());
    z64.extend_from_slice(&0u32.to_le_bytes());
    z64.extend_from_slice(&1u64.to_le_bytes());
    z64.extend_from_slice(&1u64.to_le_bytes());
    z64.extend_from_slice(&z64_cd_size.to_le_bytes());
    z64.extend_from_slice(&z64_cd_off.to_le_bytes());
    z64.extend_from_slice(b"PK\x06\x07");
    z64.extend_from_slice(&0u32.to_le_bytes());
    z64.extend_from_slice(&z64_eocd_off.to_le_bytes());
    z64.extend_from_slice(&1u32.to_le_bytes());
    push_eocd(&mut z64, u16::MAX, u32::MAX, u32::MAX, b"");
    let z64_idx = inspect_zip_bytes(&z64, &budget).unwrap();
    assert!(z64_idx.is_zip64);
    assert_eq!(z64_idx.entries.len(), 1);
    assert_eq!(z64_idx.entries[0].uncompressed_size, payload.len() as u64);

    // 4. Malicious paths.
    for bad in [
        &b""[..],
        b"..",
        b"../escape.txt",
        b"a/../b.txt",
        b"a/./b.txt",
        b"/etc/passwd",
        b"a\\b.txt",
        b"C:foo.txt",
        b"a\0b.txt",
        b"a\x07b.txt",
        b"a//b.txt",
    ] {
        let mut s = ZipSpec::stored("x", b"1");
        s.name = bad;
        let z = build_zip(&[s], b"");
        assert!(
            inspect_zip_bytes(&z, &budget).is_err(),
            "accepted bad path {bad:?}"
        );
    }

    // Duplicate entry name.
    let dup = build_zip(
        &[
            ZipSpec::stored("a.txt", b"1"),
            ZipSpec::stored("a.txt", b"2"),
        ],
        b"",
    );
    assert!(inspect_zip_bytes(&dup, &budget).is_err());

    // Symlink, FIFO, and Windows reparse point.
    for (vmb, ext) in [
        (3u16 << 8 | 20, 0o120_777u32 << 16), // Unix S_IFLNK
        (3u16 << 8 | 20, 0o010_644u32 << 16), // Unix S_IFIFO
        (10u16 << 8 | 20, 0x0400u32),         // NTFS reparse point
    ] {
        let mut s = ZipSpec::stored("link", b"target");
        s.version_made_by = vmb;
        s.ext_attrs = ext;
        assert!(inspect_zip_bytes(&build_zip(&[s], b""), &budget).is_err());
    }

    // Encrypted entry rejected by default, permitted when opted out.
    let mut enc = ZipSpec::stored("secret.bin", b"1234");
    enc.flags = 1;
    let enc_zip = build_zip(&[enc], b"");
    assert!(inspect_zip_bytes(&enc_zip, &budget).is_err());
    let allow_enc = ZipInspectOptions {
        reject_encrypted: false,
        ..ZipInspectOptions::default()
    };
    let enc_idx =
        inspect_zip_source_with_options(&SliceSource::new(&enc_zip), allow_enc, &budget).unwrap();
    assert!(enc_idx.entries[0].is_encrypted);

    // Ratio bomb, zero-comp/nonzero-uncomp bomb, total_uncompressed bomb, Stored mismatch.
    let mut ratio_bomb = ZipSpec::stored("bomb.bin", b"1234");
    ratio_bomb.method = 8;
    ratio_bomb.uncomp_size = 10_000_000;
    assert!(matches!(
        inspect_zip_bytes(&build_zip(&[ratio_bomb], b""), &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let mut zero_bomb = ZipSpec::stored("z.bin", b"");
    zero_bomb.method = 8;
    zero_bomb.uncomp_size = 100;
    assert!(inspect_zip_bytes(&build_zip(&[zero_bomb], b""), &budget).is_err());
    let mut stored_bad = ZipSpec::stored("s.bin", b"12");
    stored_bad.uncomp_size = 99;
    assert!(inspect_zip_bytes(&build_zip(&[stored_bad], b""), &budget).is_err());

    let small_total = ZipInspectOptions {
        max_total_uncompressed_bytes: Some(10),
        ..ZipInspectOptions::default()
    };
    assert!(matches!(
        inspect_zip_source_with_options(&SliceSource::new(&eip), small_total, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let small_budget = ResourceBudget {
        max_live_bytes: 16 * 1024,
        max_total_bytes: 16 * 1024,
        ..ResourceBudget::default()
    };
    let mut big_uncomp = ZipSpec::stored("big.bin", &[0u8; 4096]);
    big_uncomp.method = 8;
    big_uncomp.uncomp_size = 32 * 1024;
    assert!(matches!(
        inspect_zip_bytes(&build_zip(&[big_uncomp], b""), &small_budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Compressed-overlap bomb (Fifield style): inner LFH embedded inside outer
    // entry's payload, both with valid distinct names.
    let mut inner = Vec::new();
    push_lfh(&mut inner, b"inner.bin", 0, 0, 4, 4, &[]);
    inner.extend_from_slice(b"ABCD");
    let mut ov = Vec::new();
    push_lfh(
        &mut ov,
        b"outer.bin",
        0,
        0,
        inner.len() as u32,
        inner.len() as u32,
        &[],
    );
    let inner_off = ov.len() as u32;
    ov.extend_from_slice(&inner);
    let ov_cd_off = ov.len() as u32;
    push_cdfh(
        &mut ov,
        &ZipSpec::stored("outer.bin", &inner),
        inner.len() as u32,
        0,
        &[],
    );
    push_cdfh(
        &mut ov,
        &ZipSpec::stored("inner.bin", b"ABCD"),
        4,
        inner_off,
        &[],
    );
    let ov_cd_size = ov.len() as u32 - ov_cd_off;
    push_eocd(&mut ov, 2, ov_cd_size, ov_cd_off, b"");
    assert!(inspect_zip_bytes(&ov, &budget).is_err());

    // Overflowing LFH offset & LFH/CDFH name/method mismatches.
    let mut bad_off = ZipSpec::stored("x.bin", b"1");
    bad_off.lfh_offset_override = Some(0xFFFF_FFFE);
    assert!(inspect_zip_bytes(&build_zip(&[bad_off], b""), &budget).is_err());
    let mut bad_name = ZipSpec::stored("a.bin", b"1");
    bad_name.lfh_name = Some(b"b.bin");
    assert!(inspect_zip_bytes(&build_zip(&[bad_name], b""), &budget).is_err());
    let mut bad_method = ZipSpec::stored("a.bin", b"1");
    bad_method.lfh_method = Some(8);
    assert!(inspect_zip_bytes(&build_zip(&[bad_method], b""), &budget).is_err());

    // max_entries, non-seekable, empty, invalid options.
    let max2 = ZipInspectOptions {
        max_entries: 2,
        ..ZipInspectOptions::default()
    };
    assert!(inspect_zip_source_with_options(&SliceSource::new(&eip), max2, &budget).is_err());
    assert!(inspect_zip_source(&NonSeekableSource(eip.clone()), &budget).is_err());
    assert!(inspect_zip_bytes(b"", &budget).is_err());
    assert!(
        ZipInspectOptions {
            max_entries: 0,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        ZipInspectOptions {
            max_entries: MAX_ZIP_ENTRIES + 1,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        ZipInspectOptions {
            max_compression_ratio: Some(0),
            ..Default::default()
        }
        .validate()
        .is_err()
    );
}

fn build_rich_exif(big_endian: bool) -> Vec<u8> {
    let u16b = |v: u16| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    let u32b = |v: u32| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    let i32b = |v: i32| {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    let rat = |n: u32, d: u32| {
        let mut v = Vec::with_capacity(8);
        v.extend_from_slice(&u32b(n));
        v.extend_from_slice(&u32b(d));
        v
    };
    let srat = |n: i32, d: i32| {
        let mut v = Vec::with_capacity(8);
        v.extend_from_slice(&i32b(n));
        v.extend_from_slice(&i32b(d));
        v
    };

    struct Entry {
        tag: u16,
        ty: u16,
        count: u32,
        data: Vec<u8>,
    }
    let write_ifd = |buf: &mut Vec<u8>, mut entries: Vec<Entry>| -> u32 {
        entries.sort_by_key(|e| e.tag);
        let start = buf.len() as u32;
        buf.extend_from_slice(&u16b(entries.len() as u16));
        let table_pos = buf.len();
        buf.resize(table_pos + entries.len() * 12 + 4, 0);
        for (i, e) in entries.iter().enumerate() {
            let ep = table_pos + i * 12;
            buf[ep..ep + 2].copy_from_slice(&u16b(e.tag));
            buf[ep + 2..ep + 4].copy_from_slice(&u16b(e.ty));
            buf[ep + 4..ep + 8].copy_from_slice(&u32b(e.count));
            if e.data.len() <= 4 {
                buf[ep + 8..ep + 8 + e.data.len()].copy_from_slice(&e.data);
            } else {
                let off = buf.len() as u32;
                buf.extend_from_slice(&e.data);
                if buf.len() % 2 == 1 {
                    buf.push(0);
                }
                buf[ep + 8..ep + 12].copy_from_slice(&u32b(off));
            }
        }
        start
    };
    let ascii = |tag: u16, s: &str| {
        let mut data = s.as_bytes().to_vec();
        data.push(0);
        Entry {
            tag,
            ty: 2,
            count: data.len() as u32,
            data,
        }
    };

    let mut buf = Vec::new();
    buf.extend_from_slice(if big_endian { b"MM" } else { b"II" });
    buf.extend_from_slice(&u16b(42));
    buf.extend_from_slice(&u32b(0)); // placeholder IFD0 offset

    let exif_off = write_ifd(
        &mut buf,
        vec![
            Entry {
                tag: 0x829A,
                ty: 5,
                count: 1,
                data: rat(1, 250),
            },
            Entry {
                tag: 0x829D,
                ty: 5,
                count: 1,
                data: rat(28, 10),
            },
            Entry {
                tag: 0x8827,
                ty: 3,
                count: 1,
                data: u16b(400).to_vec(),
            },
            ascii(0x9003, "2026:12:28 14:30:05"),
            ascii(0x9011, "-08:00"),
            Entry {
                tag: 0x9204,
                ty: 10,
                count: 1,
                data: srat(-2, 3),
            },
            Entry {
                tag: 0x920A,
                ty: 5,
                count: 1,
                data: rat(50, 1),
            },
            ascii(0x9291, "250"),
            ascii(0xA431, "BODY-SN-999"),
            ascii(0xA433, "OpticsCo"),
            ascii(0xA434, "50mm f/1.4"),
            ascii(0xA435, "LENS-SN-123"),
        ],
    );
    let mut lat = Vec::new();
    lat.extend(rat(33, 1));
    lat.extend(rat(30, 1));
    lat.extend(rat(0, 1));
    let mut lon = Vec::new();
    lon.extend(rat(70, 1));
    lon.extend(rat(15, 1));
    lon.extend(rat(0, 1));
    let gps_off = write_ifd(
        &mut buf,
        vec![
            ascii(0x0001, "S"),
            Entry {
                tag: 0x0002,
                ty: 5,
                count: 3,
                data: lat,
            },
            ascii(0x0003, "W"),
            Entry {
                tag: 0x0004,
                ty: 5,
                count: 3,
                data: lon,
            },
            Entry {
                tag: 0x0005,
                ty: 1,
                count: 1,
                data: vec![1],
            }, // below sea level
            Entry {
                tag: 0x0006,
                ty: 5,
                count: 1,
                data: rat(42, 1),
            },
        ],
    );
    let ifd0_off = write_ifd(
        &mut buf,
        vec![
            ascii(0x010F, "CamMaker"),
            ascii(0x0110, "Model Z"),
            Entry {
                tag: 0x0112,
                ty: 3,
                count: 1,
                data: u16b(6).to_vec(),
            },
            ascii(0x8298, "Copyright 2026 Test"),
            Entry {
                tag: 0x8769,
                ty: 4,
                count: 1,
                data: u32b(exif_off).to_vec(),
            },
            Entry {
                tag: 0x8825,
                ty: 4,
                count: 1,
                data: u32b(gps_off).to_vec(),
            },
        ],
    );
    buf[4..8].copy_from_slice(&u32b(ifd0_off));
    buf
}

#[test]
fn probe_container_metadata_across_six_formats_and_icc() {
    let budget = ResourceBudget::default();

    // LE & BE EXIF parity.
    for be in [false, true] {
        let raw = build_rich_exif(be);
        let ex = parse_exif_summary(&raw, &budget).unwrap();
        assert_eq!(ex.make.as_deref(), Some("CamMaker"));
        assert_eq!(ex.model.as_deref(), Some("Model Z"));
        assert_eq!(ex.lens_make.as_deref(), Some("OpticsCo"));
        assert_eq!(ex.lens_model.as_deref(), Some("50mm f/1.4"));
        assert_eq!(ex.serial_number.as_deref(), Some("BODY-SN-999"));
        assert_eq!(ex.lens_serial_number.as_deref(), Some("LENS-SN-123"));
        assert_eq!(ex.iso, Some(400));
        assert!((ex.shutter_speed_s.unwrap() - 0.004).abs() < 1e-9);
        assert!((ex.aperture_f_number.unwrap() - 2.8).abs() < 1e-9);
        assert!((ex.exposure_bias_ev.unwrap() + 2.0 / 3.0).abs() < 1e-6);
        assert!((ex.focal_length_mm.unwrap() - 50.0).abs() < 1e-9);
        assert_eq!(ex.capture_time.as_deref(), Some("2026:12:28 14:30:05"));
        assert_eq!(ex.subsec_time.as_deref(), Some("250"));
        assert_eq!(ex.offset_time.as_deref(), Some("-08:00"));
        assert_eq!(ex.orientation, Some(Orientation::Rotate90));
        let gps = ex.gps.unwrap();
        assert!((gps.latitude + 33.5).abs() < 1e-9);
        assert!((gps.longitude + 70.25).abs() < 1e-9);
        assert!((gps.altitude_m.unwrap() + 42.0).abs() < 1e-9);
    }

    // XMP with Rating, Label, dc:subject, lr:hierarchicalSubject, crs:, and hdrgm:.
    let xmp_bytes = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description rdf:about=\"\"",
        " xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"",
        " xmlns:dc=\"http://purl.org/dc/elements/1.1/\"",
        " xmlns:lr=\"http://ns.adobe.com/lightroom/1.0/\"",
        " xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"",
        " xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\"",
        " xmp:Rating=\"4\" xmp:Label=\"Blue\" crs:Exposure2012=\"+0.50\"",
        " hdrgm:Version=\"1.0\" hdrgm:GainMapMax=\"2.0\" hdrgm:HDRCapacityMax=\"2.0\">",
        "<dc:subject><rdf:Bag><rdf:li>sunset</rdf:li></rdf:Bag></dc:subject>",
        "<lr:hierarchicalSubject><rdf:Bag><rdf:li>Nature|Sunset</rdf:li></rdf:Bag></lr:hierarchicalSubject>",
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    .as_bytes();
    let xs = parse_xmp_summary(xmp_bytes, &budget).unwrap();
    assert_eq!(xs.rating, Some(4));
    assert_eq!(xs.label.as_deref(), Some("Blue"));
    assert_eq!(xs.subjects, vec!["sunset"]);
    assert_eq!(xs.hierarchical_subjects, vec!["Nature|Sunset"]);
    assert_eq!(xs.crs.as_ref().unwrap().exposure_2012, Some(0.5));
    assert!((xs.hdrgm.unwrap().alternate_hdr_headroom - 2.0).abs() < 1e-5);

    // ICC profile inspection (sRGB + Display P3 + malformed).
    let p3_icc = ColorProfile::display_p3().to_icc_bytes().unwrap();
    let p3_sum = inspect_icc_profile(&p3_icc, &budget).unwrap();
    assert_eq!(p3_sum.primaries, Some(Primaries::DisplayP3));
    assert_eq!(p3_sum.transfer, Some(TransferFn::Srgb));
    assert_eq!(p3_sum.byte_len, Some(p3_icc.len()));
    assert!(p3_sum.description.is_some());
    assert!(inspect_icc_profile(b"too short", &budget).is_err());

    // Encode a small Display P3 image with EXIF + ICC + CICP + XMP across all 6 formats.
    let exif_le = Arc::<[u8]>::from(build_rich_exif(false));
    let mut spec = ImageSpec::new(16, 16, PixelFormat::RGB8).unwrap();
    spec.color = ColorInfo {
        primaries: Primaries::DisplayP3,
        transfer: TransferFn::Srgb,
        alpha: AlphaMode::Opaque,
        cicp: Some(Cicp {
            color_primaries: 12,
            transfer_characteristics: 13,
            matrix_coefficients: 0,
            full_range: true,
        }),
        icc_profile: Some(p3_icc.clone()),
    };
    spec.exif = Some(exif_le);
    spec.orientation = Some(Orientation::Rotate90);
    let pixels = vec![128u8; 16 * 16 * 3];
    let img = DecodedImage::new(spec, DecodeCapabilities::default(), pixels).unwrap();

    let all_opts = MetadataProbeOptions {
        exif: true,
        icc: true,
        xmp: true,
    };
    for fmt in [
        CodecFormat::Jpeg,
        CodecFormat::Png,
        CodecFormat::Webp,
        CodecFormat::Avif,
        CodecFormat::Jxl,
        CodecFormat::Tiff,
    ] {
        let encoded = encode_format_with_policy_and_xmp(
            &img,
            Some(xmp_bytes),
            fmt,
            MetadataPolicy::KeepAll,
            &budget,
        )
        .unwrap();
        let cm = probe_container_metadata_bytes(&encoded, all_opts, &budget)
            .unwrap_or_else(|e| panic!("probe failed for {fmt:?}: {e}"));
        let ex = cm
            .exif
            .as_ref()
            .unwrap_or_else(|| panic!("missing EXIF for {fmt:?}"));
        assert_eq!(ex.make.as_deref(), Some("CamMaker"), "{fmt:?}");
        assert_eq!(ex.iso, Some(400), "{fmt:?}");
        assert!(ex.gps.is_some(), "{fmt:?}");
        let xm = cm
            .xmp
            .as_ref()
            .unwrap_or_else(|| panic!("missing XMP for {fmt:?}"));
        assert_eq!(xm.rating, Some(4), "{fmt:?}");
        assert!(
            cm.icc_profile.is_some() || cm.cicp.is_some() || cm.primaries.is_some(),
            "missing ICC/CICP for {fmt:?}"
        );
    }

    // Zero-pixel check: large JPEG (512x512) stops before reading entropy body.
    let mut big_spec = ImageSpec::new(512, 512, PixelFormat::RGB8).unwrap();
    big_spec.exif = Some(Arc::from(build_rich_exif(false)));
    let mut noisy = vec![0u8; 512 * 512 * 3];
    let mut st = 0x1234_5678u32;
    for b in &mut noisy {
        st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (st >> 24) as u8;
    }
    let big_jpg = encode_jpeg_with_budget(
        &big_spec,
        &noisy,
        JpegEncodeOptions {
            quality: 95,
            ..Default::default()
        },
        None,
        &budget,
    )
    .unwrap();
    let metered = MeteredSource::new(SliceSource::new(&big_jpg));
    let cm = probe_container_metadata(&metered, all_opts, &budget).unwrap();
    assert_eq!(cm.exif.unwrap().model.as_deref(), Some("Model Z"));
    assert!(
        metered.meter().snapshot().bytes_read < 16 * 1024
            && metered.meter().snapshot().bytes_read < (big_jpg.len() as u64) / 4,
        "read {} of {}",
        metered.meter().snapshot().bytes_read,
        big_jpg.len()
    );

    // Budget enforcement on metadata probe.
    let tight = ResourceBudget {
        max_metadata_bytes: 32,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        parse_exif_summary(&build_rich_exif(false), &tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
}

#[test]
fn w1_r2_p3_item_prefix_stack_and_rdf_root_attrs() {
    let budget = ResourceBudget::default();

    // 1. xmp.rs P3: when `strip_private_xmp = false`, sensitive attrs directly on
    //    `<rdf:RDF>` must be scrubbed while non-sensitive foreign attrs survive.
    let xmp_rdf_attrs = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"",
        " xmlns:exif=\"http://ns.adobe.com/exif/1.0/\"",
        " xmlns:aux=\"http://ns.adobe.com/exif/1.0/aux/\"",
        " xmlns:vendor=\"https://example.invalid/v/\"",
        " exif:GPSLatitude=\"37,46N\"",
        " aux:SerialNumber=\"SECRET-SN\"",
        " vendor:keep=\"yes\">",
        "<rdf:Description rdf:about=\"\" vendor:note=\"ok\"/>",
        "</rdf:RDF></x:xmpmeta>"
    );
    let policy = MetadataPolicy::WebSafe {
        strip_gps: true,
        strip_serial: true,
        strip_private_xmp: false,
        keep_copyright: true,
        keep_icc_cicp: true,
    };
    let scrubbed = scrub_xmp(xmp_rdf_attrs.as_bytes(), policy, &budget)
        .unwrap()
        .unwrap();
    let s = std::str::from_utf8(&scrubbed).unwrap();
    assert!(!s.contains("37,46N") && !s.contains("GPSLatitude"), "{s}");
    assert!(
        !s.contains("SECRET-SN") && !s.contains("SerialNumber"),
        "{s}"
    );
    assert!(s.contains("vendor:keep=\"yes\""), "{s}");
    assert!(s.contains("vendor:note=\"ok\""), "{s}");

    // 2. metadata.rs P3: `update_gcontainer_gain_map_length` pops `xmlns:*`
    //    bindings on closing tags, handles shadowed prefixes, ignores trailing
    //    `other:Length` / `other:Semantic`, and handles `xmlns:it` declared
    //    after `it:Length` on the same element.
    // Minimal secondary JPEG with a GPS-bearing EXIF APP1 segment so
    // `scrub_gain_map` shrinks `image_data.len()` even with
    // `strip_private_xmp = false` (keeping `other:*` and shadowed `Item:*`
    // in `primary_xmp` to exercise `update_gcontainer_gain_map_length`).
    let mut sec_jpg = Vec::new();
    sec_jpg.extend_from_slice(&[0xFF, 0xD8]);
    let mut app1 = b"Exif\0\0".to_vec();
    app1.extend_from_slice(&build_rich_exif(false));
    sec_jpg.extend_from_slice(&[0xFF, 0xE1]);
    sec_jpg.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
    sec_jpg.extend_from_slice(&app1);
    sec_jpg.extend_from_slice(&[0xFF, 0xD9]);
    let orig_sec_len = sec_jpg.len();

    let primary_xmp = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description rdf:about=\"\"",
        " xmlns:Container=\"http://ns.google.com/photos/1.0/container/\"",
        " xmlns:other=\"https://example.invalid/other/\">",
        "<Container:Directory><rdf:Seq>",
        // Sibling 1 binds `Item` to GContainer Item NS then closes.
        "<rdf:li xmlns:Item=\"http://ns.google.com/photos/1.0/container/item/\">",
        "<Container:Item Item:Semantic=\"Primary\" Item:Length=\"0\"/>",
        // Inner element shadows `Item` to a non-Item NS: must NOT be rewritten!
        "<Container:Item xmlns:Item=\"https://example.invalid/fake/\" Item:Semantic=\"GainMap\" Item:Length=\"111\"/>",
        "</rdf:li>",
        // Sibling 2 has NO `Item` binding (must NOT inherit popped sibling 1 binding!).
        "<rdf:li>",
        "<Container:Item Item:Semantic=\"GainMap\" Item:Length=\"222\"/>",
        "</rdf:li>",
        // Sibling 3 declares `xmlns:it` AFTER `it:Length` and has trailing `other:Length`.
        "<rdf:li>",
        "<Container:Item it:Semantic=\"GainMap\" it:Length=\"999\" other:Semantic=\"GainMap\" other:Length=\"777\" xmlns:it=\"http://ns.google.com/photos/1.0/container/item/\"/>",
        "</rdf:li>",
        "</rdf:Seq></Container:Directory>",
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    );
    let gm = GainMap {
        kind: GainMapKind::UltraHdrXmp,
        image_format: GainMapImageFormat::Jpeg,
        image_data: Arc::from(sec_jpg),
        width: None,
        height: None,
        iso_21496: None,
        xmp: None,
        primary_xmp: Some(Arc::from(primary_xmp.as_bytes())),
        av1c: None,
    };
    let out_gm = scrub_gain_map(&gm, policy, &budget).unwrap();
    let expected_new_len = out_gm.image_data.len();
    assert!(expected_new_len < orig_sec_len);
    let px = std::str::from_utf8(out_gm.primary_xmp.as_ref().unwrap()).unwrap();
    assert!(
        px.contains("Item:Length=\"111\""),
        "shadowed rewritten: {px}"
    );
    assert!(
        px.contains("Item:Length=\"222\""),
        "popped sibling rewritten: {px}"
    );
    assert!(
        px.contains("other:Length=\"777\""),
        "other:Length rewritten: {px}"
    );
    assert!(
        px.contains(&format!("it:Length=\"{expected_new_len}\"")),
        "real it:Length not rewritten: {px}"
    );
}

#[test]
fn r1_review_regressions_xmp_zip_and_probe_meta() {
    let budget = ResourceBudget::default();

    // P2-3: duplicate expanded `(ns, local)` foreign attr under two prefix
    // aliases must spill onto a separate `rdf:Description` (XML NS 1.0 §6.3).
    let base = XmpDocument::parse(
        br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""/></rdf:RDF></x:xmpmeta>"#,
        &budget,
    )
    .unwrap();
    let ours = XmpDocument::parse(
        br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:a="urn:1" a:k="1"/><rdf:Description rdf:about="" xmlns:b="urn:1" b:k="2"/></rdf:RDF></x:xmpmeta>"#,
        &budget,
    )
    .unwrap();
    let merged = merge_xmp_disjoint(&base, &ours, &base, &budget).unwrap();
    assert!(merged.is_clean());
    let xml = merged.document.to_xml_with_budget(&budget).unwrap();
    assert_eq!(xml.matches("<rdf:Description").count(), 2, "{xml}");
    for chunk in xml.split("<rdf:Description").skip(1) {
        let tag = chunk.split('>').next().unwrap();
        assert!(
            !(tag.contains("a:k=\"1\"") && tag.contains("b:k=\"2\"")),
            "duplicate expanded attr on same element: {tag}"
        );
    }

    // P2-4: WinZip AES method 99 (even with flags == 0) treated as encrypted.
    let mut aes = ZipSpec::stored("aes.bin", b"0123456789abcdef");
    aes.method = 99;
    aes.flags = 0;
    aes.uncomp_size = 4;
    let aes_zip = build_zip(&[aes], b"");
    assert!(inspect_zip_bytes(&aes_zip, &budget).is_err());
    let allow_enc = ZipInspectOptions {
        reject_encrypted: false,
        ..ZipInspectOptions::default()
    };
    let aes_idx =
        inspect_zip_source_with_options(&SliceSource::new(&aes_zip), allow_enc, &budget).unwrap();
    assert!(aes_idx.entries[0].is_encrypted);

    // P3-4: ZipCrypto Stored (+12 B header) allowed when reject_encrypted == false;
    // compressed < uncompressed still rejected.
    let mut zc = ZipSpec::stored("zc.bin", &[0u8; 16]);
    zc.flags = 1;
    zc.uncomp_size = 4;
    let zc_zip = build_zip(&[zc], b"");
    assert!(
        inspect_zip_source_with_options(&SliceSource::new(&zc_zip), allow_enc, &budget).is_ok()
    );
    let mut zc_bad = ZipSpec::stored("zc_bad.bin", &[0u8; 4]);
    zc_bad.flags = 1;
    zc_bad.uncomp_size = 16;
    assert!(
        inspect_zip_source_with_options(
            &SliceSource::new(&build_zip(&[zc_bad], b"")),
            allow_enc,
            &budget,
        )
        .is_err()
    );

    // P2-4: cumulative LFH extra-field bytes charged against max_metadata_bytes.
    let mut big_extra = Vec::new();
    big_extra.extend_from_slice(&0x9999u16.to_le_bytes());
    big_extra.extend_from_slice(&400u16.to_le_bytes());
    big_extra.resize(404, 0);
    let mut ez = Vec::new();
    let mut eoffs = Vec::new();
    for name in [b"e0.bin", b"e1.bin", b"e2.bin"] {
        eoffs.push(ez.len() as u32);
        push_lfh(&mut ez, name, 0, 0, 1, 1, &big_extra);
        ez.push(b'x');
    }
    let ecd_off = ez.len() as u32;
    for (name, off) in ["e0.bin", "e1.bin", "e2.bin"].into_iter().zip(eoffs) {
        push_cdfh(&mut ez, &ZipSpec::stored(name, b"x"), 1, off, &[]);
    }
    let ecd_size = ez.len() as u32 - ecd_off;
    push_eocd(&mut ez, 3, ecd_size, ecd_off, b"");
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 1024,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        inspect_zip_bytes(&ez, &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // P3-4: LFH ZIP64 with `comp == u32::MAX, uncomp < u32::MAX` includes both
    // 64-bit sizes per APPNOTE §4.5.3.
    let mut z64 = Vec::new();
    let mut lfh_ex = Vec::new();
    lfh_ex.extend_from_slice(&0x0001u16.to_le_bytes());
    lfh_ex.extend_from_slice(&16u16.to_le_bytes());
    lfh_ex.extend_from_slice(&4u64.to_le_bytes()); // uncomp
    lfh_ex.extend_from_slice(&6u64.to_le_bytes()); // comp
    push_lfh(&mut z64, b"f.bin", 8, 0, u32::MAX, 4, &lfh_ex);
    z64.extend_from_slice(b"123456");
    let cd_off = z64.len() as u32;
    let mut cd_spec = ZipSpec::stored("f.bin", b"123456");
    cd_spec.method = 8;
    cd_spec.uncomp_size = 4;
    push_cdfh(&mut z64, &cd_spec, 6, 0, &[]);
    let cd_sz = z64.len() as u32 - cd_off;
    push_eocd(&mut z64, 1, cd_sz, cd_off, b"");
    let z64_idx = inspect_zip_bytes(&z64, &budget).unwrap();
    assert!(z64_idx.is_zip64);
    assert_eq!(z64_idx.entries[0].compressed_size, 6);
    assert_eq!(z64_idx.entries[0].uncompressed_size, 4);

    // P3-2: EXIF 2.3+ ISO > 65535 (0x8827 == 65535 falls back to 0x8833 ISOSpeed).
    let mut hi_iso = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    // IFD0 at 8: 1 entry (0x8769 -> ExifIFD at 26)
    hi_iso.extend_from_slice(&1u16.to_le_bytes());
    hi_iso.extend_from_slice(&0x8769u16.to_le_bytes());
    hi_iso.extend_from_slice(&4u16.to_le_bytes());
    hi_iso.extend_from_slice(&1u32.to_le_bytes());
    hi_iso.extend_from_slice(&26u32.to_le_bytes());
    hi_iso.extend_from_slice(&0u32.to_le_bytes());
    // ExifIFD at 26: 0x8827 = 65535 (SHORT), 0x8833 = 102400 (LONG)
    hi_iso.extend_from_slice(&2u16.to_le_bytes());
    hi_iso.extend_from_slice(&0x8827u16.to_le_bytes());
    hi_iso.extend_from_slice(&3u16.to_le_bytes());
    hi_iso.extend_from_slice(&1u32.to_le_bytes());
    hi_iso.extend_from_slice(&[0xFF, 0xFF, 0, 0]);
    hi_iso.extend_from_slice(&0x8833u16.to_le_bytes());
    hi_iso.extend_from_slice(&4u16.to_le_bytes());
    hi_iso.extend_from_slice(&1u32.to_le_bytes());
    hi_iso.extend_from_slice(&102_400u32.to_le_bytes());
    hi_iso.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        parse_exif_summary(&hi_iso, &budget).unwrap().iso,
        Some(102_400)
    );

    // P3-2: truncated JPEG ending in 0xFF 0xFF fill bytes still returns collected ICC.
    let p3_icc = ColorProfile::display_p3().to_icc_bytes().unwrap();
    let mut trunc_jpg = vec![0xFF, 0xD8, 0xFF, 0xE2];
    trunc_jpg.extend_from_slice(&((2 + 14 + p3_icc.len()) as u16).to_be_bytes());
    trunc_jpg.extend_from_slice(b"ICC_PROFILE\0\x01\x01");
    trunc_jpg.extend_from_slice(&p3_icc);
    trunc_jpg.extend_from_slice(&[0xFF, 0xFF, 0xFF]);
    let cm = probe_container_metadata_bytes(
        &trunc_jpg,
        MetadataProbeOptions {
            exif: false,
            icc: true,
            xmp: false,
        },
        &budget,
    )
    .unwrap();
    assert_eq!(cm.icc_profile.as_deref(), Some(p3_icc.as_ref()));
}
