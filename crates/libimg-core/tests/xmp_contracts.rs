#![forbid(unsafe_code)]

//! Behavioral contract tests for `libimg-core::xmp` (XML parser, validation
//! boundaries, serialization/splicing, redaction policies, and 3-way disjoint
//! merge) and `libimg-core::sidecar`.

use libimg_core::metadata::{MetadataPolicy, scrub_xmp_preserving_gain_map};
use libimg_core::sidecar::{
    ColorLabelEntry, ColorLabelMap, KeywordDelimiter, KeywordDiagnosticKind, KeywordEscapeMode,
    convert_hierarchical_keywords, join_hierarchical_keyword, split_hierarchical_keyword,
};
use libimg_core::xmp::{
    CrsSettings, MAX_CRS_TONE_CURVE_POINTS, XmpConflictKind, XmpDocument, XmpMetadata,
    merge_xmp_disjoint,
};
use libimg_core::{BudgetKind, ImgError, Orientation, ResourceBudget};

fn wrap_desc(extra_ns: &str, attrs: &str, body: &str) -> String {
    format!(
        r#"<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="test">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="uuid:secret-about"
   xmlns:xmp="http://ns.adobe.com/xap/1.0/"
   xmlns:xmpRights="http://ns.adobe.com/xap/1.0/rights/"
   xmlns:dc="http://purl.org/dc/elements/1.1/"
   xmlns:lr="http://ns.adobe.com/lightroom/1.0/"
   xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"
   xmlns:Iptc4xmpCore="http://iptc.org/std/Iptc4xmpCore/1.0/xmlns/"
   xmlns:tiff="http://ns.adobe.com/tiff/1.0/"
   xmlns:exif="http://ns.adobe.com/exif/1.0/"
   xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   {extra_ns} {attrs}>{body}</rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#
    )
}

#[test]
fn xmp_metadata_and_crs_validation_exact_boundaries() {
    for (r, ok) in [(-2, false), (-1, true), (0, true), (5, true), (6, false)] {
        let m = XmpMetadata {
            rating: Some(r),
            ..Default::default()
        };
        assert_eq!(m.validate().is_ok(), ok, "rating={r}");
    }
    for (u, ok) in [(0, false), (1, true), (8, true), (9, false)] {
        let m = XmpMetadata {
            urgency: Some(u),
            ..Default::default()
        };
        assert_eq!(m.validate().is_ok(), ok, "urgency={u}");
    }
    // Illegal XML 1.0 control chars rejected in scalars and lists; tab/LF/CR accepted.
    assert!(
        XmpMetadata {
            label: Some("ok\t\n\r".into()),
            ..Default::default()
        }
        .validate()
        .is_ok()
    );
    assert!(
        XmpMetadata {
            label: Some("bad\x00".into()),
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        XmpMetadata {
            title: Some("bad\x0b".into()),
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        XmpMetadata {
            keywords: vec!["bad\u{FFFE}".into()],
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        XmpMetadata {
            creators: vec!["bad\x01".into()],
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        XmpMetadata {
            hierarchical_keywords: vec!["a\x1fb".into()],
            ..Default::default()
        }
        .validate()
        .is_err()
    );

    // CrsSettings exact [lo, hi], non-finite, white_balance, and tone curve limit.
    assert!(
        CrsSettings {
            white_balance: Some("bad\x00".into()),
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    for (t, ok) in [
        (1499.9, false),
        (1500.0, true),
        (50_000.0, true),
        (50_000.1, false),
        (f32::NAN, false),
        (f32::INFINITY, false),
        (f32::NEG_INFINITY, false),
    ] {
        assert_eq!(
            CrsSettings {
                temperature: Some(t),
                ..Default::default()
            }
            .validate()
            .is_ok(),
            ok,
            "temp={t}"
        );
    }
    assert!(
        CrsSettings {
            tint: Some(-150.0),
            exposure_2012: Some(20.0),
            contrast_2012: Some(-100.0),
            crop_top: Some(0.0),
            crop_bottom: Some(1.0),
            crop_angle: Some(-180.0),
            defringe_purple_amount: Some(20.0),
            ..Default::default()
        }
        .validate()
        .is_ok()
    );
    assert!(
        CrsSettings {
            tint: Some(-150.1),
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CrsSettings {
            exposure_2012: Some(20.1),
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CrsSettings {
            crop_angle: Some(180.1),
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CrsSettings {
            tone_curve_pv2012: vec![(0, 0); MAX_CRS_TONE_CURVE_POINTS],
            ..Default::default()
        }
        .validate()
        .is_ok()
    );
    assert!(
        CrsSettings {
            tone_curve_pv2012: vec![(0, 0); MAX_CRS_TONE_CURVE_POINTS + 1],
            ..Default::default()
        }
        .validate()
        .is_err()
    );
}

#[test]
fn xmp_full_roundtrip_escaping_entities_cdata_and_splicing() {
    let budget = ResourceBudget::default();
    let mut doc = XmpDocument::new();
    assert!(!doc.has_source_packet());
    doc.metadata = XmpMetadata {
        rating: Some(4),
        label: Some("A&B<\"'>\t\r\n".into()),
        create_date: Some("2026-01-02T03:04:05Z".into()),
        modify_date: Some("2026-01-02T04:05:06Z".into()),
        creator_tool: Some("libimg".into()),
        title: Some("Title & <tag>".into()),
        description: Some("Desc 'quoted' \"dbl\"".into()),
        rights: Some("(c) 2026 Test".into()),
        creators: vec!["Alice".into(), "Bob".into()],
        keywords: vec!["sky".into(), "sea".into()],
        hierarchical_keywords: vec!["Nature|Sky".into()],
        marked: Some(true),
        urgency: Some(3),
        headline: Some("Head".into()),
        credit: Some("Cred".into()),
        source: Some("Src".into()),
        city: Some("SF".into()),
        state: Some("CA".into()),
        country: Some("USA".into()),
        location: Some("Pier".into()),
        country_code: Some("US".into()),
        intellectual_genre: Some("Feature".into()),
        orientation: Some(Orientation::Rotate90),
        date_time_original: Some("2026-01-02T03:00:00Z".into()),
    };
    doc.crs = CrsSettings {
        white_balance: Some("Custom".into()),
        temperature: Some(5500.0),
        tint: Some(12.0),
        exposure_2012: Some(0.75),
        contrast_2012: Some(-10.0),
        highlights_2012: Some(-25.0),
        shadows_2012: Some(30.0),
        whites_2012: Some(5.0),
        blacks_2012: Some(-5.0),
        clarity_2012: Some(15.0),
        vibrance: Some(20.0),
        saturation: Some(-2.0),
        luminance_smoothing: Some(10.0),
        luminance_noise_reduction_detail: Some(50.0),
        color_noise_reduction: Some(25.0),
        auto_lateral_ca: Some(true),
        defringe_purple_amount: Some(4.0),
        has_crop: Some(true),
        crop_top: Some(0.1),
        crop_left: Some(0.2),
        crop_bottom: Some(0.9),
        crop_right: Some(0.8),
        crop_angle: Some(-1.5),
        has_settings: Some(true),
        tone_curve_pv2012: vec![(0, 0), (128, 140), (255, 255)],
    };
    let xml = doc.to_xml().unwrap();
    assert!(xml.contains("&amp;") && xml.contains("&lt;") && xml.contains("&quot;"));
    assert!(xml.contains("&#x9;") || xml.contains("&#9;"));
    assert!(xml.contains("&#xA;") || xml.contains("&#10;"));
    assert!(xml.contains("&#xD;") || xml.contains("&#13;"));
    let parsed = XmpDocument::parse(xml.as_bytes(), &budget).unwrap();
    assert!(parsed.has_source_packet());
    assert_eq!(parsed.metadata, doc.metadata);
    assert_eq!(parsed.crs, doc.crs);
    // Unchanged source packet returns byte-identical XML, and enforces output budget.
    assert_eq!(parsed.to_xml().unwrap(), xml);
    let tight = ResourceBudget {
        max_metadata_bytes: 16,
        ..budget.clone()
    };
    assert!(matches!(
        parsed.to_xml_with_budget(&tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    assert!(XmpDocument::parse(xml.as_bytes(), &tight).is_err());

    // Splice: modify, remove, and add fields while preserving foreign namespace, comments, CDATA, PIs.
    let src = wrap_desc(
        r#"xmlns:vendor="https://example.invalid/vendor/1.0/""#,
        r#"xmp:Rating='2' xmp:Label="&#65;&#x42;&apos;&gt;&lt;&amp;&quot;" xmpRights:Marked="false" crs:AutoLateralCA="1" crs:HasCrop="False" vendor:Keep_1.a-b="yes""#,
        r#"<!-- keep comment --><?pi data?>
   <dc:title><rdf:Alt><rdf:li xml:lang="fr">Bonjour</rdf:li><rdf:li xml:lang="x-default"><![CDATA[Hello <world>]]></rdf:li></rdf:Alt></dc:title>
   <dc:subject><rdf:Bag><rdf:li>one</rdf:li><rdf:li>two</rdf:li></rdf:Bag></dc:subject>
   <xmp:CreatorTool>OldTool</xmp:CreatorTool>
   <vendor:Blob><vendor:Sub>opaque</vendor:Sub></vendor:Blob>"#,
    );
    let mut sdoc = XmpDocument::parse(src.as_bytes(), &budget).unwrap();
    assert_eq!(sdoc.metadata.rating, Some(2));
    assert_eq!(sdoc.metadata.label.as_deref(), Some("AB'><&\""));
    assert_eq!(sdoc.metadata.marked, Some(false));
    assert_eq!(sdoc.crs.auto_lateral_ca, Some(true));
    assert_eq!(
        XmpDocument::parse(
            wrap_desc("", r#"crs:AutoLateralCA="0""#, "").as_bytes(),
            &budget
        )
        .unwrap()
        .crs
        .auto_lateral_ca,
        Some(false)
    );
    assert_eq!(sdoc.crs.has_crop, Some(false));
    assert_eq!(sdoc.metadata.title.as_deref(), Some("Hello <world>"));
    assert_eq!(sdoc.metadata.creator_tool.as_deref(), Some("OldTool"));

    // Mutate: clear rating & creator_tool & keywords, change title, add exposure & tone curve.
    sdoc.metadata.rating = None;
    sdoc.metadata.creator_tool = None;
    sdoc.metadata.keywords.clear();
    sdoc.metadata.title = Some("Updated".into());
    sdoc.metadata.city = Some("NYC".into());
    sdoc.crs.exposure_2012 = Some(-1.25);
    sdoc.crs.tone_curve_pv2012 = vec![(0, 10), (255, 245)];
    let spliced = sdoc.to_xml().unwrap();
    assert!(spliced.contains("vendor:Keep_1.a-b=\"yes\""));
    assert!(spliced.contains("<vendor:Sub>opaque</vendor:Sub>"));
    let reparsed = XmpDocument::parse(spliced.as_bytes(), &budget).unwrap();
    assert_eq!(reparsed.metadata.rating, None);
    assert_eq!(reparsed.metadata.creator_tool, None);
    assert!(reparsed.metadata.keywords.is_empty());
    assert_eq!(reparsed.metadata.title.as_deref(), Some("Updated"));
    assert_eq!(reparsed.metadata.city.as_deref(), Some("NYC"));
    assert_eq!(reparsed.crs.exposure_2012, Some(-1.25));
    assert_eq!(reparsed.crs.tone_curve_pv2012, vec![(0, 10), (255, 245)]);

    // Self-closing rdf:Description with minimal namespaces + bare rdf:RDF root + UTF-8 BOM.
    let minimal = "\u{FEFF}<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description rdf:about=\"\"/></rdf:RDF>";
    let mut mdoc = XmpDocument::parse(minimal.as_bytes(), &budget).unwrap();
    mdoc.metadata.rating = Some(5);
    mdoc.metadata.keywords = vec!["added".into()];
    let mxml = mdoc.to_xml().unwrap();
    let m2 = XmpDocument::parse(mxml.as_bytes(), &budget).unwrap();
    assert_eq!(m2.metadata.rating, Some(5));
    assert_eq!(m2.metadata.keywords, vec!["added"]);
}

#[test]
fn xmp_parser_rejects_malformed_xml_entities_and_scalars() {
    let budget = ResourceBudget::default();
    let bad_inputs: Vec<String> = vec![
        "".into(),
        "not xml".into(),
        "<!DOCTYPE foo><rdf:RDF/>".into(),
        "<a></a>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"></wrong>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"/><extra/>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><!-- bad -- comment --></rdf:RDF>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><!-- unclosed".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><![CDATA[unclosed".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><?unclosed".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" a=\"1\" a=\"2\"/>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" a=unquoted/>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" a=\"1\"b=\"2\"/>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" a=\"<bad\"/>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" a:b:c=\"1\"/>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" :bad=\"1\"/>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" bad:=\"1\"/>".into(),
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" 1bad=\"1\"/>".into(),
        wrap_desc("", r#"xmp:Label="&unknown;""#, ""),
        wrap_desc("", r#"xmp:Label="&#0;""#, ""),
        wrap_desc("", r#"xmp:Label="&#xD800;""#, ""),
        wrap_desc("", r#"xmp:Label="&#x110000;""#, ""),
        wrap_desc("", r#"xmp:Label="&#x;""#, ""),
        wrap_desc("", r#"xmp:Label="&#;""#, ""),
        wrap_desc("", r#"xmp:Label="&amp""#, ""),
        wrap_desc("", r#"xmp:Label="&#xZZ;""#, ""),
        wrap_desc("", r#"xmp:Rating="99""#, ""),
        wrap_desc("", r#"xmp:Rating="abc""#, ""),
        wrap_desc("", r#"photoshop:Urgency="0""#, ""),
        wrap_desc("", r#"photoshop:Urgency="9""#, ""),
        wrap_desc("", r#"tiff:Orientation="9""#, ""),
        wrap_desc("", r#"xmpRights:Marked="1""#, ""), // allow_01=false
        wrap_desc("", r#"xmpRights:Marked="0""#, ""),
        wrap_desc("", r#"xmpRights:Marked="maybe""#, ""),
        wrap_desc("", r#"crs:Exposure2012="NaN""#, ""),
        wrap_desc("", r#"crs:Exposure2012="inf""#, ""),
        wrap_desc("", r#"crs:Exposure2012="nope""#, ""),
        wrap_desc("", r#"crs:Exposure2012="999""#, ""),
        wrap_desc("", "", "<crs:ToneCurvePV2012><rdf:Seq><rdf:li>bad</rdf:li></rdf:Seq></crs:ToneCurvePV2012>"),
        wrap_desc("", "", "<crs:ToneCurvePV2012><rdf:Seq><rdf:li>300, 0</rdf:li></rdf:Seq></crs:ToneCurvePV2012>"),
        wrap_desc("", r#"crs:HasCrop="0""#, ""),
    ];
    for (i, s) in bad_inputs.iter().enumerate() {
        assert!(
            XmpDocument::parse(s.as_bytes(), &budget).is_err(),
            "expected error for bad_inputs[{i}]: {s:?}"
        );
    }
    // Invalid UTF-8 and raw NUL byte.
    assert!(XmpDocument::parse(&[0xFF, 0xFE], &budget).is_err());
    assert!(XmpDocument::parse(b"<rdf:RDF\x00/>", &budget).is_err());

    // Boolean True/False/true/false and recursion depth limit.
    for (lit, want) in [
        ("True", true),
        ("true", true),
        ("False", false),
        ("false", false),
    ] {
        let d = XmpDocument::parse(
            wrap_desc("", &format!(r#"xmpRights:Marked=" {lit} ""#), "").as_bytes(),
            &budget,
        )
        .unwrap();
        assert_eq!(d.metadata.marked, Some(want));
    }
    let shallow = ResourceBudget {
        max_recursion_depth: 2,
        ..budget.clone()
    };
    assert!(XmpDocument::parse(wrap_desc("", "", "").as_bytes(), &shallow).is_err());
}

#[test]
fn xmp_redaction_policies_and_gain_map_preservation() {
    let budget = ResourceBudget::default();
    let pkt = wrap_desc(
        r#"xmlns:aux="http://ns.adobe.com/exif/1.0/aux/"
           xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
           xmlns:plus="http://ns.useplus.org/ldf/xmp/1.0/"
           xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"
           xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"
           xmlns:priv="https://example.invalid/priv/1.0/""#,
        r#"exif:GPSLatitude="37,46N"
           exif:MakerNote="secret-mn"
           exif:SerialNumber="SN123"
           aux:LensID="L42"
           aux:Lens="50mm"
           xmpMM:DocumentID="doc-uuid"
           photoshop:City="SF"
           photoshop:Headline="PublicHead"
           photoshop:Credit="PhotoCredit"
           Iptc4xmpCore:Location="Pier"
           Iptc4xmpCore:IntellectualGenre="News"
           tiff:Orientation="1"
           tiff:Make="CamCo"
           tiff:Copyright="TiffCopy"
           xmpRights:Marked="True"
           plus:CopyrightStatus="Protected"
           hdrgm:Version="1.0"
           priv:Token="topsecret""#,
        r#"<!-- private comment -->
           <dc:title><rdf:Alt><rdf:li xml:lang="x-default">PubTitle</rdf:li></rdf:Alt></dc:title>
           <dc:rights><rdf:Alt><rdf:li xml:lang="x-default">PubRights</rdf:li></rdf:Alt></dc:rights>
           <dc:creator><rdf:Seq><rdf:li>Alice</rdf:li></rdf:Seq></dc:creator>
           <Iptc4xmpExt:LocationShown><rdf:Bag><rdf:li>SecretPlace</rdf:li></rdf:Bag></Iptc4xmpExt:LocationShown>
           <priv:Nested><priv:K>v</priv:K></priv:Nested>"#,
    );
    let doc = XmpDocument::parse(pkt.as_bytes(), &budget).unwrap();

    // KeepAll preserves everything.
    let kept = doc
        .redact(MetadataPolicy::KeepAll, &budget)
        .unwrap()
        .unwrap()
        .to_xml()
        .unwrap();
    assert!(kept.contains("SN123") && kept.contains("topsecret") && kept.contains("37,46N"));

    // WebSafe (keep_copyright=true) strips GPS, serials, private XMP, comments, about; keeps public + copyright.
    let ws = doc
        .redact(MetadataPolicy::web_safe(), &budget)
        .unwrap()
        .unwrap()
        .to_xml()
        .unwrap();
    for forbidden in [
        "37,46N",
        "secret-mn",
        "SN123",
        "L42",
        "doc-uuid",
        "SF",
        "Pier",
        "SecretPlace",
        "topsecret",
        "private comment",
        "secret-about",
    ] {
        assert!(!ws.contains(forbidden), "WebSafe leaked {forbidden}: {ws}");
    }
    for kept_tok in [
        "PublicHead",
        "PhotoCredit",
        "News",
        "CamCo",
        "TiffCopy",
        "Protected",
        "PubTitle",
        "PubRights",
        "Alice",
    ] {
        assert!(ws.contains(kept_tok), "WebSafe dropped {kept_tok}: {ws}");
    }

    // WebSafe with keep_copyright=false, strip_gps=false, strip_serial=false, strip_private_xmp=false.
    let no_copy = doc
        .redact(
            MetadataPolicy::WebSafe {
                strip_gps: false,
                strip_serial: false,
                strip_private_xmp: false,
                keep_copyright: false,
                keep_icc_cicp: true,
            },
            &budget,
        )
        .unwrap()
        .unwrap()
        .to_xml()
        .unwrap();
    assert!(
        !no_copy.contains("PubRights")
            && !no_copy.contains("Alice")
            && !no_copy.contains("PhotoCredit")
            && !no_copy.contains("TiffCopy")
            && !no_copy.contains("Protected")
    );
    assert!(
        no_copy.contains("37,46N") && no_copy.contains("SN123") && no_copy.contains("topsecret")
    );

    // StripAllExceptColor strips all normal XMP, but scrub_xmp_preserving_gain_map keeps hdrgm:Version.
    assert!(
        doc.redact(MetadataPolicy::StripAllExceptColor, &budget)
            .unwrap()
            .is_none()
    );
    let gm =
        scrub_xmp_preserving_gain_map(pkt.as_bytes(), MetadataPolicy::StripAllExceptColor, &budget)
            .unwrap()
            .unwrap();
    let gm_s = std::str::from_utf8(&gm).unwrap();
    assert!(
        gm_s.contains("hdrgm:Version") && !gm_s.contains("SN123") && !gm_s.contains("PubTitle")
    );
}

#[test]
fn xmp_three_way_merge_disjoint_and_conflicts_and_sidecar() {
    let budget = ResourceBudget::default();
    let base_xml = wrap_desc(
        r#"xmlns:v="https://example.invalid/v/1.0/""#,
        r#"xmp:Rating="2" xmp:Label="Red" v:A="1" v:B="1""#,
        r#"<dc:subject><rdf:Bag><rdf:li>shared</rdf:li></rdf:Bag></dc:subject>
           <v:Elem>base</v:Elem>"#,
    );
    let ours_xml = wrap_desc(
        r#"xmlns:v="https://example.invalid/v/1.0/""#,
        r#"xmp:Rating="4" xmp:Label="Red" v:A="2" v:B="1""#,
        r#"<dc:subject><rdf:Bag><rdf:li>shared</rdf:li><rdf:li>ours</rdf:li></rdf:Bag></dc:subject>
           <v:Elem>base</v:Elem>"#,
    );
    let theirs_xml = wrap_desc(
        r#"xmlns:v="https://example.invalid/v/1.0/""#,
        r#"xmp:Rating="2" xmp:Label="Blue" v:A="1" v:B="3""#,
        r#"<dc:subject><rdf:Bag><rdf:li>shared</rdf:li></rdf:Bag></dc:subject><dc:creator><rdf:Seq><rdf:li>Theirs</rdf:li></rdf:Seq></dc:creator>
           <v:Elem>theirs</v:Elem>"#,
    );
    let base = XmpDocument::parse(base_xml.as_bytes(), &budget).unwrap();
    let ours = XmpDocument::parse(ours_xml.as_bytes(), &budget).unwrap();
    let theirs = XmpDocument::parse(theirs_xml.as_bytes(), &budget).unwrap();
    let clean = merge_xmp_disjoint(&base, &ours, &theirs, &budget).unwrap();
    assert!(
        clean.is_clean() && !clean.has_conflicts(),
        "{:?}",
        clean.conflicts
    );
    assert_eq!(clean.document.metadata.rating, Some(4));
    assert_eq!(clean.document.metadata.label.as_deref(), Some("Blue"));
    assert!(clean.document.metadata.keywords.contains(&"ours".into()));
    assert_eq!(clean.document.metadata.creators, vec!["Theirs"]);
    let merged_xml = clean.document.to_xml().unwrap();
    assert!(merged_xml.contains("v:A=\"2\"") && merged_xml.contains("v:B=\"3\""));

    // Conflicting scalar, CRS, and foreign edits preserve base and record conflicts.
    let mut theirs_c = XmpDocument::parse(
        wrap_desc(
            r#"xmlns:v="https://example.invalid/v/1.0/""#,
            r#"xmp:Rating="5" v:A="9""#,
            "",
        )
        .as_bytes(),
        &budget,
    )
    .unwrap();
    let mut ours_c = ours.clone();
    ours_c.crs.exposure_2012 = Some(1.0);
    theirs_c.crs.exposure_2012 = Some(2.0);
    let res = merge_xmp_disjoint(&base, &ours_c, &theirs_c, &budget).unwrap();
    assert!(res.has_conflicts() && !res.is_clean());
    assert_eq!(res.document.metadata.rating, Some(2));
    assert_eq!(res.document.crs.exposure_2012, None);
    assert!(
        res.conflicts
            .iter()
            .any(|c| c.kind == XmpConflictKind::BothModified)
    );
    assert!(
        res.conflicts
            .iter()
            .any(|c| c.kind == XmpConflictKind::BothAdded)
    );

    // Sidecar keyword escaping, invalid escapes, literal backslash, and ColorLabelMap conversions.
    let parts =
        split_hierarchical_keyword(r"a\xb|c", KeywordDelimiter::Pipe, KeywordEscapeMode::Escape);
    assert_eq!(parts, vec![r"a\xb", "c"]);
    assert_eq!(
        join_hierarchical_keyword(
            &["a/b", "c"],
            KeywordDelimiter::Slash,
            KeywordEscapeMode::WarnOnly
        ),
        "a/b/c"
    );
    let rep = convert_hierarchical_keywords(
        &[r"a\xb|c\\d|e\|f"],
        KeywordDelimiter::Pipe,
        KeywordDelimiter::Slash,
        KeywordEscapeMode::Escape,
        &budget,
    )
    .unwrap();
    assert!(rep.has_warnings());
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.kind == KeywordDiagnosticKind::InvalidEscape)
    );
    let rep_warn = convert_hierarchical_keywords(
        &[r"a\b|c"],
        KeywordDelimiter::Pipe,
        KeywordDelimiter::Slash,
        KeywordEscapeMode::WarnOnly,
        &budget,
    )
    .unwrap();
    let _ = rep_warn.has_collisions();
    let map = ColorLabelMap::default();
    let entries: Vec<ColorLabelEntry> = map.clone().into();
    let round = ColorLabelMap::try_from(entries).unwrap();
    assert_eq!(round.entries(), map.entries());
}

#[test]
fn xmp_entity_offsets_quote_escaping_and_selective_redaction_contracts() {
    let budget = ResourceBudget::default();

    // Exact escaping of '>' in text & attr, and quote-dependent '"' vs '\'' escaping.
    let sq_src = wrap_desc("", r#"xmp:Label='old' xmp:CreatorTool="old""#, "");
    let mut sq = XmpDocument::parse(sq_src.as_bytes(), &budget).unwrap();
    sq.metadata.label = Some("a'b\"c>d".into());
    sq.metadata.creator_tool = Some("a'b\"c>d".into());
    sq.metadata.title = Some("t>u".into());
    let sq_xml = sq.to_xml().unwrap();
    assert!(sq_xml.contains("xmp:Label='a&apos;b\"c&gt;d'"), "{sq_xml}");
    assert!(
        sq_xml.contains("xmp:CreatorTool=\"a'b&quot;c&gt;d\""),
        "{sq_xml}"
    );
    assert!(sq_xml.contains("t&gt;u"), "{sq_xml}");

    // Mutating ONLY crs triggers splice (not cached source return).
    let mut crs_only = XmpDocument::parse(sq_src.as_bytes(), &budget).unwrap();
    crs_only.crs.exposure_2012 = Some(1.5);
    assert!(crs_only.to_xml().unwrap().contains("1.5"));

    // Exact parse max_metadata_bytes and max_recursion_depth boundaries.
    let raw = wrap_desc("", "", "");
    assert!(
        XmpDocument::parse(
            raw.as_bytes(),
            &ResourceBudget {
                max_metadata_bytes: raw.len() as u64,
                ..budget.clone()
            }
        )
        .is_ok()
    );
    assert!(
        XmpDocument::parse(
            raw.as_bytes(),
            &ResourceBudget {
                max_metadata_bytes: (raw.len() - 1) as u64,
                ..budget.clone()
            }
        )
        .is_err()
    );
    assert!(
        XmpDocument::parse(
            raw.as_bytes(),
            &ResourceBudget {
                max_recursion_depth: 3,
                ..budget.clone()
            }
        )
        .is_ok()
    );
    assert!(
        XmpDocument::parse(
            raw.as_bytes(),
            &ResourceBudget {
                max_recursion_depth: 2,
                ..budget.clone()
            }
        )
        .is_err()
    );

    // Exact byte offsets reported for every decode_entities failure branch (amp > 0, base_off > 0).
    for (val, msg_part) in [
        ("xx&amp", ""),
        ("xx&#x;", "hex"),
        ("xx&#xZZ;", "hex"),
        ("xx&#x100000000;", "overflow"),
        ("xx&#x0;", "legal"),
        ("xx&#;", "decimal"),
        ("xx&#ab;", "decimal"),
        ("xx&#999999999999;", "overflow"),
        ("xx&#0;", "legal"),
        ("xx&unknown;", "unknown"),
    ] {
        let s = wrap_desc("", &format!(r#"xmp:Label="{val}""#), "");
        let want_off = s.find('&').unwrap() as u64;
        match XmpDocument::parse(s.as_bytes(), &budget).unwrap_err() {
            ImgError::MalformedContainer {
                offset, message, ..
            } => {
                assert_eq!(offset, Some(want_off), "val={val} msg={message}");
                if !msg_part.is_empty() {
                    assert!(message.contains(msg_part), "val={val} msg={message}");
                }
            }
            other => panic!("expected MalformedContainer for {val}, got {other:?}"),
        }
    }
    // Exact offset for '<' inside attribute value.
    let lt_s = wrap_desc("", r#"xmp:Label="xx<yy""#, "");
    let lt_off = lt_s.find("xx<yy").unwrap() as u64 + 2;
    assert!(matches!(
        XmpDocument::parse(lt_s.as_bytes(), &budget).unwrap_err(),
        ImgError::MalformedContainer { offset: Some(o), .. } if o == lt_off
    ));

    // Selective redaction with strip_private_xmp=false isolates is_xmp_serial_prop & is_xmp_sensitive.
    let pkt = wrap_desc(
        r#"xmlns:aux="http://ns.adobe.com/exif/1.0/aux/"
           xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
           xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"
           xmlns:priv="https://example.invalid/priv/1.0/""#,
        r#"exif:GPSLatitude="37,46N"
           exif:DateTimeOriginal="2026-01-01T00:00:00Z"
           exif:MakerNote="MN_SEC"
           aux:LensID="LID_SEC"
           xmpMM:DocumentID="DOC_SEC"
           crs:RawFileName="RAW_SEC.DNG"
           crs:Exposure2012="0.5"
           xmp:CreateDate="2026-01-01T00:00:00Z"
           xmpRights:Marked="True""#,
        r#"<Iptc4xmpExt:LocationShown><rdf:Bag><rdf:li>LOC_SHOWN</rdf:li></rdf:Bag></Iptc4xmpExt:LocationShown>
           <priv:Box priv:Safe="SAFE_V" exif:GPSLongitude="NEST_GPS" exif:SerialNumber="NEST_SN" dc:rights="NEST_CR"/>"#,
    );
    let doc = XmpDocument::parse(pkt.as_bytes(), &budget).unwrap();

    // Only strip_serial=true.
    let s_only = doc
        .redact(
            MetadataPolicy::WebSafe {
                strip_gps: false,
                strip_serial: true,
                strip_private_xmp: false,
                keep_copyright: true,
                keep_icc_cicp: true,
            },
            &budget,
        )
        .unwrap()
        .unwrap()
        .to_xml()
        .unwrap();
    for bad in ["MN_SEC", "LID_SEC", "DOC_SEC", "RAW_SEC.DNG", "NEST_SN"] {
        assert!(!s_only.contains(bad), "strip_serial leaked {bad}");
    }
    for ok in [
        "37,46N",
        "DateTimeOriginal",
        "Exposure2012",
        "SAFE_V",
        "NEST_GPS",
        "NEST_CR",
        "xmpRights:Marked",
    ] {
        assert!(s_only.contains(ok), "strip_serial dropped {ok}");
    }

    // Only strip_gps=true.
    let g_only = doc
        .redact(
            MetadataPolicy::WebSafe {
                strip_gps: true,
                strip_serial: false,
                strip_private_xmp: false,
                keep_copyright: true,
                keep_icc_cicp: true,
            },
            &budget,
        )
        .unwrap()
        .unwrap()
        .to_xml()
        .unwrap();
    assert!(
        !g_only.contains("NEST_GPS")
            && g_only.contains("NEST_SN")
            && g_only.contains("NEST_CR")
            && g_only.contains("SAFE_V")
    );

    // Only keep_copyright=false.
    let c_only = doc
        .redact(
            MetadataPolicy::WebSafe {
                strip_gps: false,
                strip_serial: false,
                strip_private_xmp: false,
                keep_copyright: false,
                keep_icc_cicp: true,
            },
            &budget,
        )
        .unwrap()
        .unwrap()
        .to_xml()
        .unwrap();
    assert!(
        !c_only.contains("NEST_CR")
            && !c_only.contains("xmpRights:Marked")
            && c_only.contains("NEST_GPS")
            && c_only.contains("NEST_SN")
    );

    // Only strip_private_xmp=true keeps public GPS, EXIF, XMP CreateDate, and Iptc4xmpExt:LocationShown.
    let p_only = doc
        .redact(
            MetadataPolicy::WebSafe {
                strip_gps: false,
                strip_serial: false,
                strip_private_xmp: true,
                keep_copyright: true,
                keep_icc_cicp: true,
            },
            &budget,
        )
        .unwrap()
        .unwrap()
        .to_xml()
        .unwrap();
    for ok in [
        "37,46N",
        "DateTimeOriginal",
        "CreateDate",
        "LOC_SHOWN",
        "xmpRights:Marked",
    ] {
        assert!(p_only.contains(ok), "strip_private_xmp dropped {ok}");
    }
    assert!(!p_only.contains("SAFE_V"));
}
