//! Pure-Rust, zero-dependency XMP / IPTC / `crs:` sidecar XML codec with
//! strict adversarial-input rejection and byte-clean lossless passthrough of
//! unmapped foreign namespaces, attributes, elements, comments, and wrappers.
//!
//! Security & safety invariants:
//! - Rejects every `<!...` declaration except `<!--` comments and `<![CDATA[`
//!   (blocking `<!DOCTYPE`, `<!ENTITY`, `<!ELEMENT`, `<!ATTLIST`, `<!NOTATION`,
//!   XXE, and entity-expansion bombs).
//! - Resolves only the five predefined XML 1.0 entities (`amp`, `lt`, `gt`,
//!   `quot`, `apos`) and numeric character references (`&#...;`, `&#x...;`)
//!   that yield legal XML 1.0 `Char` scalar values.
//! - Enforces [`ResourceBudget::max_metadata_bytes`],
//!   [`ResourceBudget::max_recursion_depth`], [`ResourceBudget::max_live_bytes`],
//!   plus hard node, attribute, and entity-reference caps.
//! - Preserves the original UTF-8 packet verbatim when unmodified; when fields
//!   change, splices only the modified mapped spans so every foreign namespace
//!   and untouched property remains byte-for-byte identical.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::budget::ResourceBudget;
use crate::error::{BudgetKind, ImgError, ImgResult};
use crate::spec::Orientation;

/// Hard upper bound on XMP packet byte length (`16 MiB`).
pub const MAX_XMP_BYTES: usize = 16 * 1024 * 1024;
/// Hard upper bound on XML element nesting depth.
pub const MAX_XMP_DEPTH: u32 = 64;
/// Hard upper bound on total parsed XML elements.
pub const MAX_XMP_NODES: u32 = 65_536;
/// Hard upper bound on attributes per XML element.
pub const MAX_XMP_ATTRS_PER_ELEM: u32 = 4_096;
/// Hard upper bound on entity/character references per packet.
pub const MAX_XMP_ENTITY_REFS: u32 = 262_144;
/// Hard upper bound on `crs:ToneCurvePV2012` control points.
pub const MAX_CRS_TONE_CURVE_POINTS: usize = 4_096;

pub const NS_X: &str = "adobe:ns:meta/";
pub const NS_RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
pub const NS_XMP: &str = "http://ns.adobe.com/xap/1.0/";
pub const NS_XMP_RIGHTS: &str = "http://ns.adobe.com/xap/1.0/rights/";
pub const NS_DC: &str = "http://purl.org/dc/elements/1.1/";
pub const NS_LR: &str = "http://ns.adobe.com/lightroom/1.0/";
pub const NS_PHOTOSHOP: &str = "http://ns.adobe.com/photoshop/1.0/";
pub const NS_IPTC_CORE: &str = "http://iptc.org/std/Iptc4xmpCore/1.0/xmlns/";
pub const NS_TIFF: &str = "http://ns.adobe.com/tiff/1.0/";
pub const NS_EXIF: &str = "http://ns.adobe.com/exif/1.0/";
pub const NS_CRS: &str = "http://ns.adobe.com/camera-raw-settings/1.0/";

/// Standard XMP, Dublin Core, IPTC Core, Photoshop, Lightroom keyword, TIFF,
/// and EXIF metadata fields (pure metadata; zero catalog/database state).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XmpMetadata {
    /// `xmp:Rating` in `-1..=5` (`-1` = rejected, `0` = unrated, `1..=5` stars).
    pub rating: Option<i8>,
    /// `xmp:Label` color label text (e.g. `"Red"`, `"Green"`).
    pub label: Option<String>,
    /// `xmp:CreateDate` ISO-8601 timestamp string (preserved verbatim).
    pub create_date: Option<String>,
    /// `xmp:ModifyDate` ISO-8601 timestamp string (preserved verbatim).
    pub modify_date: Option<String>,
    /// `xmp:CreatorTool`.
    pub creator_tool: Option<String>,
    /// `dc:title` (`rdf:Alt`, `xml:lang="x-default"`).
    pub title: Option<String>,
    /// `dc:description` (`rdf:Alt`, `xml:lang="x-default"`).
    pub description: Option<String>,
    /// `dc:rights` (`rdf:Alt`, `xml:lang="x-default"`).
    pub rights: Option<String>,
    /// `dc:creator` (`rdf:Seq`).
    pub creators: Vec<String>,
    /// `dc:subject` flat keywords (`rdf:Bag`).
    pub keywords: Vec<String>,
    /// `lr:hierarchicalSubject` pipe-delimited keywords (`rdf:Bag`).
    pub hierarchical_keywords: Vec<String>,
    /// `xmpRights:Marked` (`True` / `False`).
    pub marked: Option<bool>,
    /// `photoshop:Urgency` in `1..=8`.
    pub urgency: Option<u8>,
    /// `photoshop:Headline`.
    pub headline: Option<String>,
    /// `photoshop:Credit`.
    pub credit: Option<String>,
    /// `photoshop:Source`.
    pub source: Option<String>,
    /// `photoshop:City`.
    pub city: Option<String>,
    /// `photoshop:State`.
    pub state: Option<String>,
    /// `photoshop:Country`.
    pub country: Option<String>,
    /// `Iptc4xmpCore:Location` (sublocation).
    pub location: Option<String>,
    /// `Iptc4xmpCore:CountryCode` (ISO 3166 code).
    pub country_code: Option<String>,
    /// `Iptc4xmpCore:IntellectualGenre`.
    pub intellectual_genre: Option<String>,
    /// `tiff:Orientation` (`1..=8`).
    pub orientation: Option<Orientation>,
    /// `exif:DateTimeOriginal` ISO-8601 timestamp string (preserved verbatim).
    pub date_time_original: Option<String>,
}

impl XmpMetadata {
    /// Validate numeric ranges and ensure all strings contain only legal XML 1.0 chars.
    pub fn validate(&self) -> ImgResult<()> {
        if let Some(r) = self.rating
            && !(-1..=5).contains(&r)
        {
            return Err(ImgError::malformed(
                format!("xmp:Rating {r} out of range -1..=5"),
                None,
            ));
        }
        if let Some(u) = self.urgency
            && !(1..=8).contains(&u)
        {
            return Err(ImgError::malformed(
                format!("photoshop:Urgency {u} out of range 1..=8"),
                None,
            ));
        }
        let scalars = [
            ("xmp:Label", self.label.as_deref()),
            ("xmp:CreateDate", self.create_date.as_deref()),
            ("xmp:ModifyDate", self.modify_date.as_deref()),
            ("xmp:CreatorTool", self.creator_tool.as_deref()),
            ("dc:title", self.title.as_deref()),
            ("dc:description", self.description.as_deref()),
            ("dc:rights", self.rights.as_deref()),
            ("photoshop:Headline", self.headline.as_deref()),
            ("photoshop:Credit", self.credit.as_deref()),
            ("photoshop:Source", self.source.as_deref()),
            ("photoshop:City", self.city.as_deref()),
            ("photoshop:State", self.state.as_deref()),
            ("photoshop:Country", self.country.as_deref()),
            ("Iptc4xmpCore:Location", self.location.as_deref()),
            ("Iptc4xmpCore:CountryCode", self.country_code.as_deref()),
            (
                "Iptc4xmpCore:IntellectualGenre",
                self.intellectual_genre.as_deref(),
            ),
            ("exif:DateTimeOriginal", self.date_time_original.as_deref()),
        ];
        for (name, val) in scalars {
            if let Some(s) = val {
                validate_xml_text(s, name)?;
            }
        }
        for (name, list) in [
            ("dc:creator", &self.creators),
            ("dc:subject", &self.keywords),
            ("lr:hierarchicalSubject", &self.hierarchical_keywords),
        ] {
            for s in list {
                validate_xml_text(s, name)?;
            }
        }
        Ok(())
    }
}

/// Mapped subset of Camera Raw Settings (`crs:`) parametric fields.
///
/// Any other `crs:*` attributes or subtrees (e.g. masks, retouch areas, lens
/// blur, per-channel curves, proprietary looks) are preserved byte-for-byte by
/// [`XmpDocument`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CrsSettings {
    pub white_balance: Option<String>,
    /// Correlated color temperature in Kelvin (`1500..=50000`).
    pub temperature: Option<f32>,
    /// Green/magenta tint (`-150..=150`).
    pub tint: Option<f32>,
    /// Exposure in EV stops (`-20..=20`).
    pub exposure_2012: Option<f32>,
    pub contrast_2012: Option<f32>,
    pub highlights_2012: Option<f32>,
    pub shadows_2012: Option<f32>,
    pub whites_2012: Option<f32>,
    pub blacks_2012: Option<f32>,
    pub clarity_2012: Option<f32>,
    pub vibrance: Option<f32>,
    pub saturation: Option<f32>,
    pub luminance_smoothing: Option<f32>,
    pub luminance_noise_reduction_detail: Option<f32>,
    pub color_noise_reduction: Option<f32>,
    pub auto_lateral_ca: Option<bool>,
    pub defringe_purple_amount: Option<f32>,
    pub has_crop: Option<bool>,
    pub crop_top: Option<f32>,
    pub crop_left: Option<f32>,
    pub crop_bottom: Option<f32>,
    pub crop_right: Option<f32>,
    pub crop_angle: Option<f32>,
    pub has_settings: Option<bool>,
    /// `crs:ToneCurvePV2012` (`rdf:Seq` of `"x, y"` pairs in `0..=255`).
    pub tone_curve_pv2012: Vec<(u8, u8)>,
}

impl CrsSettings {
    /// Validate finiteness, slider bounds, and XML-safe strings.
    pub fn validate(&self) -> ImgResult<()> {
        if let Some(ref wb) = self.white_balance {
            validate_xml_text(wb, "crs:WhiteBalance")?;
        }
        let ranges = [
            ("crs:Temperature", self.temperature, 1500.0, 50_000.0),
            ("crs:Tint", self.tint, -150.0, 150.0),
            ("crs:Exposure2012", self.exposure_2012, -20.0, 20.0),
            ("crs:Contrast2012", self.contrast_2012, -100.0, 100.0),
            ("crs:Highlights2012", self.highlights_2012, -100.0, 100.0),
            ("crs:Shadows2012", self.shadows_2012, -100.0, 100.0),
            ("crs:Whites2012", self.whites_2012, -100.0, 100.0),
            ("crs:Blacks2012", self.blacks_2012, -100.0, 100.0),
            ("crs:Clarity2012", self.clarity_2012, -100.0, 100.0),
            ("crs:Vibrance", self.vibrance, -100.0, 100.0),
            ("crs:Saturation", self.saturation, -100.0, 100.0),
            (
                "crs:LuminanceSmoothing",
                self.luminance_smoothing,
                0.0,
                100.0,
            ),
            (
                "crs:LuminanceNoiseReductionDetail",
                self.luminance_noise_reduction_detail,
                0.0,
                100.0,
            ),
            (
                "crs:ColorNoiseReduction",
                self.color_noise_reduction,
                0.0,
                100.0,
            ),
            (
                "crs:DefringePurpleAmount",
                self.defringe_purple_amount,
                0.0,
                20.0,
            ),
            ("crs:CropTop", self.crop_top, 0.0, 1.0),
            ("crs:CropLeft", self.crop_left, 0.0, 1.0),
            ("crs:CropBottom", self.crop_bottom, 0.0, 1.0),
            ("crs:CropRight", self.crop_right, 0.0, 1.0),
            ("crs:CropAngle", self.crop_angle, -180.0, 180.0),
        ];
        for (name, val, lo, hi) in ranges {
            if let Some(v) = val
                && (!v.is_finite() || v < lo || v > hi)
            {
                return Err(ImgError::malformed(
                    format!("{name} must be finite and in [{lo}, {hi}]"),
                    None,
                ));
            }
        }
        if self.tone_curve_pv2012.len() > MAX_CRS_TONE_CURVE_POINTS {
            return Err(ImgError::malformed_bounds(
                "crs:ToneCurvePV2012 exceeds maximum control points",
                None,
                MAX_CRS_TONE_CURVE_POINTS as u64,
                self.tone_curve_pv2012.len() as u64,
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum FieldKey {
    Rating,
    Label,
    CreateDate,
    ModifyDate,
    CreatorTool,
    Title,
    Description,
    Rights,
    Creators,
    Keywords,
    HierarchicalKeywords,
    Marked,
    Urgency,
    Headline,
    Credit,
    Source,
    City,
    State,
    Country,
    Location,
    CountryCode,
    IntellectualGenre,
    Orientation,
    DateTimeOriginal,
    CrsWhiteBalance,
    CrsTemperature,
    CrsTint,
    CrsExposure2012,
    CrsContrast2012,
    CrsHighlights2012,
    CrsShadows2012,
    CrsWhites2012,
    CrsBlacks2012,
    CrsClarity2012,
    CrsVibrance,
    CrsSaturation,
    CrsLuminanceSmoothing,
    CrsLuminanceNrDetail,
    CrsColorNr,
    CrsAutoLateralCa,
    CrsDefringePurple,
    CrsHasCrop,
    CrsCropTop,
    CrsCropLeft,
    CrsCropBottom,
    CrsCropRight,
    CrsCropAngle,
    CrsHasSettings,
    CrsToneCurvePv2012,
}

const ALL_FIELDS: &[FieldKey] = &[
    FieldKey::Rating,
    FieldKey::Label,
    FieldKey::CreateDate,
    FieldKey::ModifyDate,
    FieldKey::CreatorTool,
    FieldKey::Marked,
    FieldKey::Urgency,
    FieldKey::Headline,
    FieldKey::Credit,
    FieldKey::Source,
    FieldKey::City,
    FieldKey::State,
    FieldKey::Country,
    FieldKey::Location,
    FieldKey::CountryCode,
    FieldKey::IntellectualGenre,
    FieldKey::Orientation,
    FieldKey::DateTimeOriginal,
    FieldKey::CrsWhiteBalance,
    FieldKey::CrsTemperature,
    FieldKey::CrsTint,
    FieldKey::CrsExposure2012,
    FieldKey::CrsContrast2012,
    FieldKey::CrsHighlights2012,
    FieldKey::CrsShadows2012,
    FieldKey::CrsWhites2012,
    FieldKey::CrsBlacks2012,
    FieldKey::CrsClarity2012,
    FieldKey::CrsVibrance,
    FieldKey::CrsSaturation,
    FieldKey::CrsLuminanceSmoothing,
    FieldKey::CrsLuminanceNrDetail,
    FieldKey::CrsColorNr,
    FieldKey::CrsAutoLateralCa,
    FieldKey::CrsDefringePurple,
    FieldKey::CrsHasCrop,
    FieldKey::CrsCropTop,
    FieldKey::CrsCropLeft,
    FieldKey::CrsCropBottom,
    FieldKey::CrsCropRight,
    FieldKey::CrsCropAngle,
    FieldKey::CrsHasSettings,
    FieldKey::Title,
    FieldKey::Description,
    FieldKey::Rights,
    FieldKey::Creators,
    FieldKey::Keywords,
    FieldKey::HierarchicalKeywords,
    FieldKey::CrsToneCurvePv2012,
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum FieldShape {
    Attr,
    Alt,
    Seq,
    Bag,
}

impl FieldKey {
    fn spec(self) -> (&'static str, &'static str, &'static str, FieldShape) {
        use FieldShape::{Alt, Attr, Bag, Seq};
        match self {
            Self::Rating => (NS_XMP, "xmp", "Rating", Attr),
            Self::Label => (NS_XMP, "xmp", "Label", Attr),
            Self::CreateDate => (NS_XMP, "xmp", "CreateDate", Attr),
            Self::ModifyDate => (NS_XMP, "xmp", "ModifyDate", Attr),
            Self::CreatorTool => (NS_XMP, "xmp", "CreatorTool", Attr),
            Self::Title => (NS_DC, "dc", "title", Alt),
            Self::Description => (NS_DC, "dc", "description", Alt),
            Self::Rights => (NS_DC, "dc", "rights", Alt),
            Self::Creators => (NS_DC, "dc", "creator", Seq),
            Self::Keywords => (NS_DC, "dc", "subject", Bag),
            Self::HierarchicalKeywords => (NS_LR, "lr", "hierarchicalSubject", Bag),
            Self::Marked => (NS_XMP_RIGHTS, "xmpRights", "Marked", Attr),
            Self::Urgency => (NS_PHOTOSHOP, "photoshop", "Urgency", Attr),
            Self::Headline => (NS_PHOTOSHOP, "photoshop", "Headline", Attr),
            Self::Credit => (NS_PHOTOSHOP, "photoshop", "Credit", Attr),
            Self::Source => (NS_PHOTOSHOP, "photoshop", "Source", Attr),
            Self::City => (NS_PHOTOSHOP, "photoshop", "City", Attr),
            Self::State => (NS_PHOTOSHOP, "photoshop", "State", Attr),
            Self::Country => (NS_PHOTOSHOP, "photoshop", "Country", Attr),
            Self::Location => (NS_IPTC_CORE, "Iptc4xmpCore", "Location", Attr),
            Self::CountryCode => (NS_IPTC_CORE, "Iptc4xmpCore", "CountryCode", Attr),
            Self::IntellectualGenre => (NS_IPTC_CORE, "Iptc4xmpCore", "IntellectualGenre", Attr),
            Self::Orientation => (NS_TIFF, "tiff", "Orientation", Attr),
            Self::DateTimeOriginal => (NS_EXIF, "exif", "DateTimeOriginal", Attr),
            Self::CrsWhiteBalance => (NS_CRS, "crs", "WhiteBalance", Attr),
            Self::CrsTemperature => (NS_CRS, "crs", "Temperature", Attr),
            Self::CrsTint => (NS_CRS, "crs", "Tint", Attr),
            Self::CrsExposure2012 => (NS_CRS, "crs", "Exposure2012", Attr),
            Self::CrsContrast2012 => (NS_CRS, "crs", "Contrast2012", Attr),
            Self::CrsHighlights2012 => (NS_CRS, "crs", "Highlights2012", Attr),
            Self::CrsShadows2012 => (NS_CRS, "crs", "Shadows2012", Attr),
            Self::CrsWhites2012 => (NS_CRS, "crs", "Whites2012", Attr),
            Self::CrsBlacks2012 => (NS_CRS, "crs", "Blacks2012", Attr),
            Self::CrsClarity2012 => (NS_CRS, "crs", "Clarity2012", Attr),
            Self::CrsVibrance => (NS_CRS, "crs", "Vibrance", Attr),
            Self::CrsSaturation => (NS_CRS, "crs", "Saturation", Attr),
            Self::CrsLuminanceSmoothing => (NS_CRS, "crs", "LuminanceSmoothing", Attr),
            Self::CrsLuminanceNrDetail => (NS_CRS, "crs", "LuminanceNoiseReductionDetail", Attr),
            Self::CrsColorNr => (NS_CRS, "crs", "ColorNoiseReduction", Attr),
            Self::CrsAutoLateralCa => (NS_CRS, "crs", "AutoLateralCA", Attr),
            Self::CrsDefringePurple => (NS_CRS, "crs", "DefringePurpleAmount", Attr),
            Self::CrsHasCrop => (NS_CRS, "crs", "HasCrop", Attr),
            Self::CrsCropTop => (NS_CRS, "crs", "CropTop", Attr),
            Self::CrsCropLeft => (NS_CRS, "crs", "CropLeft", Attr),
            Self::CrsCropBottom => (NS_CRS, "crs", "CropBottom", Attr),
            Self::CrsCropRight => (NS_CRS, "crs", "CropRight", Attr),
            Self::CrsCropAngle => (NS_CRS, "crs", "CropAngle", Attr),
            Self::CrsHasSettings => (NS_CRS, "crs", "HasSettings", Attr),
            Self::CrsToneCurvePv2012 => (NS_CRS, "crs", "ToneCurvePV2012", Seq),
        }
    }

    fn local_name(self) -> &'static str {
        self.spec().2
    }

    fn from_ns_local(ns: &str, local: &str) -> Option<Self> {
        ALL_FIELDS.iter().copied().find(|k| {
            let (kns, _, _, _) = k.spec();
            kns == ns && k.local_name() == local
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum EncodedField {
    Absent,
    Scalar(String),
    List(Vec<String>),
}

fn fmt_f32(v: f32) -> String {
    let v = if v == 0.0 { 0.0 } else { v };
    format!("{v}")
}

fn fmt_bool(b: bool) -> String {
    if b { "True" } else { "False" }.to_owned()
}

fn encode_field(key: FieldKey, m: &XmpMetadata, c: &CrsSettings) -> EncodedField {
    let opt_s = |o: &Option<String>| {
        o.as_ref()
            .map_or(EncodedField::Absent, |s| EncodedField::Scalar(s.clone()))
    };
    let opt_f =
        |o: Option<f32>| o.map_or(EncodedField::Absent, |v| EncodedField::Scalar(fmt_f32(v)));
    let opt_b =
        |o: Option<bool>| o.map_or(EncodedField::Absent, |b| EncodedField::Scalar(fmt_bool(b)));
    let list_s = |v: &[String]| {
        if v.is_empty() {
            EncodedField::Absent
        } else {
            EncodedField::List(v.to_vec())
        }
    };
    match key {
        FieldKey::Rating => m.rating.map_or(EncodedField::Absent, |r| {
            EncodedField::Scalar(r.to_string())
        }),
        FieldKey::Label => opt_s(&m.label),
        FieldKey::CreateDate => opt_s(&m.create_date),
        FieldKey::ModifyDate => opt_s(&m.modify_date),
        FieldKey::CreatorTool => opt_s(&m.creator_tool),
        FieldKey::Title => opt_s(&m.title),
        FieldKey::Description => opt_s(&m.description),
        FieldKey::Rights => opt_s(&m.rights),
        FieldKey::Creators => list_s(&m.creators),
        FieldKey::Keywords => list_s(&m.keywords),
        FieldKey::HierarchicalKeywords => list_s(&m.hierarchical_keywords),
        FieldKey::Marked => opt_b(m.marked),
        FieldKey::Urgency => m.urgency.map_or(EncodedField::Absent, |u| {
            EncodedField::Scalar(u.to_string())
        }),
        FieldKey::Headline => opt_s(&m.headline),
        FieldKey::Credit => opt_s(&m.credit),
        FieldKey::Source => opt_s(&m.source),
        FieldKey::City => opt_s(&m.city),
        FieldKey::State => opt_s(&m.state),
        FieldKey::Country => opt_s(&m.country),
        FieldKey::Location => opt_s(&m.location),
        FieldKey::CountryCode => opt_s(&m.country_code),
        FieldKey::IntellectualGenre => opt_s(&m.intellectual_genre),
        FieldKey::Orientation => m.orientation.map_or(EncodedField::Absent, |o| {
            EncodedField::Scalar((o as u16).to_string())
        }),
        FieldKey::DateTimeOriginal => opt_s(&m.date_time_original),
        FieldKey::CrsWhiteBalance => opt_s(&c.white_balance),
        FieldKey::CrsTemperature => opt_f(c.temperature),
        FieldKey::CrsTint => opt_f(c.tint),
        FieldKey::CrsExposure2012 => opt_f(c.exposure_2012),
        FieldKey::CrsContrast2012 => opt_f(c.contrast_2012),
        FieldKey::CrsHighlights2012 => opt_f(c.highlights_2012),
        FieldKey::CrsShadows2012 => opt_f(c.shadows_2012),
        FieldKey::CrsWhites2012 => opt_f(c.whites_2012),
        FieldKey::CrsBlacks2012 => opt_f(c.blacks_2012),
        FieldKey::CrsClarity2012 => opt_f(c.clarity_2012),
        FieldKey::CrsVibrance => opt_f(c.vibrance),
        FieldKey::CrsSaturation => opt_f(c.saturation),
        FieldKey::CrsLuminanceSmoothing => opt_f(c.luminance_smoothing),
        FieldKey::CrsLuminanceNrDetail => opt_f(c.luminance_noise_reduction_detail),
        FieldKey::CrsColorNr => opt_f(c.color_noise_reduction),
        FieldKey::CrsAutoLateralCa => c.auto_lateral_ca.map_or(EncodedField::Absent, |b| {
            EncodedField::Scalar(if b { "1" } else { "0" }.to_owned())
        }),
        FieldKey::CrsDefringePurple => opt_f(c.defringe_purple_amount),
        FieldKey::CrsHasCrop => opt_b(c.has_crop),
        FieldKey::CrsCropTop => opt_f(c.crop_top),
        FieldKey::CrsCropLeft => opt_f(c.crop_left),
        FieldKey::CrsCropBottom => opt_f(c.crop_bottom),
        FieldKey::CrsCropRight => opt_f(c.crop_right),
        FieldKey::CrsCropAngle => opt_f(c.crop_angle),
        FieldKey::CrsHasSettings => opt_b(c.has_settings),
        FieldKey::CrsToneCurvePv2012 => {
            if c.tone_curve_pv2012.is_empty() {
                EncodedField::Absent
            } else {
                EncodedField::List(
                    c.tone_curve_pv2012
                        .iter()
                        .map(|(x, y)| format!("{x}, {y}"))
                        .collect(),
                )
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AnchorElem {
    qname: String,
    /// Byte offset immediately before `>` or `/>` of the opening tag.
    attr_insert_pos: usize,
    /// `Some(range)` of `/>` when self-closing; `None` when paired with a closing tag.
    self_close_range: Option<Range<usize>>,
    /// Byte offset immediately before `</qname>` when not self-closing.
    close_tag_start: Option<usize>,
    /// Active `prefix -> uri` namespace bindings in scope on this element.
    ns_in_scope: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum AltDefaultSpan {
    /// Inner text range between `>` and `</rdf:li>`.
    Inner(Range<usize>),
    /// Self-closing `/>` range and element QName for `<rdf:li xml:lang="x-default"/>`.
    SelfClose { range: Range<usize>, qname: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FieldSpan {
    /// Span to remove (includes leading whitespace for clean deletion).
    remove_range: Range<usize>,
    /// For attributes, the exact `value` span (excluding quotes) and quote char
    /// so in-place scalar updates keep original prefix, position, and whitespace.
    attr_value: Option<(Range<usize>, u8)>,
    /// For `rdf:Alt` elements with multiple languages, the `x-default` `rdf:li`
    /// splice target so updating `x-default` preserves sibling translations.
    alt_default: Option<AltDefaultSpan>,
}

#[derive(Debug, Clone, PartialEq)]
struct ParsedPacket {
    source: String,
    initial_meta: XmpMetadata,
    initial_crs: CrsSettings,
    primary_desc: Option<AnchorElem>,
    rdf_anchor: AnchorElem,
    rdf_prefix: String,
    spans: BTreeMap<FieldKey, Vec<FieldSpan>>,
}

/// Parsed or freshly constructed XMP sidecar document.
///
/// Mutate [`Self::metadata`] and [`Self::crs`] directly, then call
/// [`Self::to_xml`] or [`Self::to_xml_with_budget`]. Any unmapped foreign XML
/// namespaces, attributes, elements, comments, and `<?xpacket?>` wrappers from
/// [`Self::parse`] are preserved byte-for-byte.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct XmpDocument {
    /// Standard XMP / Dublin Core / IPTC / Photoshop / TIFF / EXIF fields.
    pub metadata: XmpMetadata,
    /// Mapped Camera Raw Settings (`crs:`) sliders.
    pub crs: CrsSettings,
    original: Option<ParsedPacket>,
}

impl XmpDocument {
    /// Create an empty XMP document that serializes as a canonical XMP packet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when this document carries an original parsed XML packet
    /// for byte-clean passthrough splicing.
    #[inline]
    pub const fn has_source_packet(&self) -> bool {
        self.original.is_some()
    }

    /// Parse and strictly validate an XMP sidecar packet from UTF-8 bytes under
    /// `budget`.
    pub fn parse(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let len_u64 = bytes.len() as u64;
        budget.check_metadata_bytes(len_u64)?;
        if bytes.len() > MAX_XMP_BYTES {
            return Err(ImgError::budget_exceeded(
                BudgetKind::MetadataBytes,
                MAX_XMP_BYTES as u64,
                len_u64,
            ));
        }
        budget.check_alloc_bytes(len_u64)?;
        let src = std::str::from_utf8(bytes).map_err(|e| {
            ImgError::malformed(
                format!("XMP is not valid UTF-8: {e}"),
                Some(e.valid_up_to() as u64),
            )
        })?;
        if let Some((idx, ch)) = src.char_indices().find(|&(_, c)| !is_xml_char(c)) {
            return Err(ImgError::malformed(
                format!("illegal XML 1.0 character U+{:04X}", ch as u32),
                Some(idx as u64),
            ));
        }

        let max_depth = budget.max_recursion_depth.min(MAX_XMP_DEPTH);
        let mut parser = XmlParser {
            src,
            bytes: src.as_bytes(),
            pos: if src.starts_with('\u{feff}') { 3 } else { 0 },
            max_depth,
            nodes: 0,
            entity_refs: 0,
            comments: None,
            retain_all_children: false,
        };
        let root = parser.parse_document()?;

        let base_ns = NsScope::root();
        let Some((rdf_elem, rdf_ns_map)) = find_rdf_root(&root, &base_ns) else {
            return Err(ImgError::malformed(
                "XMP packet missing rdf:RDF element",
                None,
            ));
        };
        let rdf_prefix = split_qname(&rdf_elem.qname)
            .and_then(|(p, _)| p)
            .unwrap_or("rdf")
            .to_owned();
        let rdf_anchor = make_anchor(rdf_elem, rdf_ns_map);
        let rdf_ns = NsScope::from_owned(&rdf_anchor.ns_in_scope);

        let mut metadata = XmpMetadata::default();
        let mut crs = CrsSettings::default();
        let mut spans: BTreeMap<FieldKey, Vec<FieldSpan>> = BTreeMap::new();
        let mut primary_desc: Option<AnchorElem> = None;

        for child in &rdf_elem.children {
            let desc_ns = rdf_ns.extend(child);
            if !is_ns_elem(&child.qname, &desc_ns, NS_RDF, "Description") {
                continue;
            }
            if primary_desc.is_none() {
                primary_desc = Some(make_anchor(child, desc_ns.to_owned_map()));
            }
            extract_description(src, child, &desc_ns, &mut metadata, &mut crs, &mut spans)?;
        }

        metadata.validate()?;
        crs.validate()?;

        Ok(Self {
            metadata: metadata.clone(),
            crs: crs.clone(),
            original: Some(ParsedPacket {
                source: src.to_owned(),
                initial_meta: metadata,
                initial_crs: crs,
                primary_desc,
                rdf_anchor,
                rdf_prefix,
                spans,
            }),
        })
    }

    /// Serialize this document to a UTF-8 XMP XML packet using
    /// [`ResourceBudget::default()`].
    pub fn to_xml(&self) -> ImgResult<String> {
        self.to_xml_with_budget(&ResourceBudget::default())
    }

    /// Return a redacted copy of this XMP document under `policy` and `budget`,
    /// or `Ok(None)` when all properties are stripped.
    pub fn redact(
        &self,
        policy: crate::metadata::MetadataPolicy,
        budget: &ResourceBudget,
    ) -> ImgResult<Option<Self>> {
        let xml = self.to_xml_with_budget(budget)?;
        let Some(scrubbed) = scrub_xmp_packet(xml.as_bytes(), policy, false, budget)? else {
            return Ok(None);
        };
        Self::parse(&scrubbed, budget).map(Some)
    }

    /// Serialize this document to a UTF-8 XMP XML packet, validating all fields
    /// and enforcing `budget.max_metadata_bytes`, [`MAX_XMP_BYTES`], and
    /// allocation limits before allocating the output buffer.
    pub fn to_xml_with_budget(&self, budget: &ResourceBudget) -> ImgResult<String> {
        budget.validate()?;
        self.metadata.validate()?;
        self.crs.validate()?;

        let out = match &self.original {
            None => serialize_fresh(&self.metadata, &self.crs, budget)?,
            Some(orig) => {
                if self.metadata == orig.initial_meta && self.crs == orig.initial_crs {
                    check_xmp_output_bytes(budget, orig.source.len() as u64)?;
                    orig.source.clone()
                } else {
                    splice_packet(orig, &self.metadata, &self.crs, budget)?
                }
            }
        };
        check_xmp_output_bytes(budget, out.len() as u64)?;
        Ok(out)
    }
}

fn check_xmp_output_bytes(budget: &ResourceBudget, len: u64) -> ImgResult<()> {
    budget.check_metadata_bytes(len)?;
    if len > MAX_XMP_BYTES as u64 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::MetadataBytes,
            MAX_XMP_BYTES as u64,
            len,
        ));
    }
    budget.check_alloc_bytes(len)?;
    Ok(())
}

fn err_preview(s: &str) -> String {
    const MAX_CHARS: usize = 64;
    let mut chars = s.chars();
    let mut out: String = chars.by_ref().take(MAX_CHARS).collect();
    if chars.next().is_some() {
        out.push_str("...");
    }
    out
}

#[inline]
fn is_xml_char(c: char) -> bool {
    matches!(
        c as u32,
        0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF
    )
}

#[inline]
fn is_xml_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic()
        || c == '_'
        || matches!(
            c as u32,
            0xC0..=0xD6
                | 0xD8..=0xF6
                | 0xF8..=0x2FF
                | 0x370..=0x37D
                | 0x37F..=0x1FFF
                | 0x200C..=0x200D
                | 0x2070..=0x218F
                | 0x2C00..=0x2FEF
                | 0x3001..=0xD7FF
                | 0xF900..=0xFDCF
                | 0xFDF0..=0xFFFD
                | 0x10000..=0xEFFFF
        )
}

#[inline]
fn is_name_char(c: char) -> bool {
    is_name_start(c)
        || c.is_ascii_digit()
        || c == ':'
        || c == '-'
        || c == '.'
        || matches!(c as u32, 0xB7 | 0x0300..=0x036F | 0x203F..=0x2040)
}

pub(crate) fn validate_xml_text(s: &str, field: &str) -> ImgResult<()> {
    if let Some((_, ch)) = s.char_indices().find(|&(_, c)| !is_xml_char(c)) {
        return Err(ImgError::malformed(
            format!(
                "{field} contains illegal XML 1.0 character U+{:04X}",
                ch as u32
            ),
            None,
        ));
    }
    Ok(())
}

fn escape_xml_text(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
}

fn escape_xml_attr(s: &str, quote: u8, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' if quote == b'"' => out.push_str("&quot;"),
            '\'' if quote == b'\'' => out.push_str("&apos;"),
            '\t' => out.push_str("&#x9;"),
            '\n' => out.push_str("&#xA;"),
            '\r' => out.push_str("&#xD;"),
            _ => out.push(ch),
        }
    }
}

fn escaped_xml_text_len(s: &str) -> u64 {
    let mut n = 0u64;
    for b in s.bytes() {
        n = n.saturating_add(match b {
            b'&' => 5,
            b'<' | b'>' => 4,
            _ => 1,
        });
    }
    n
}

fn escaped_xml_attr_len(s: &str, quote: u8) -> u64 {
    let mut n = 0u64;
    for b in s.bytes() {
        n = n.saturating_add(match b {
            b'&' | b'\t' | b'\n' | b'\r' => 5,
            b'<' | b'>' => 4,
            b'"' if quote == b'"' => 6,
            b'\'' if quote == b'\'' => 6,
            _ => 1,
        });
    }
    n
}

fn split_qname(qname: &str) -> Option<(Option<&str>, &str)> {
    match qname.split_once(':') {
        Some((p, l)) if !p.is_empty() && !l.is_empty() && !l.contains(':') => Some((Some(p), l)),
        Some(_) => None,
        None if !qname.is_empty() => Some((None, qname)),
        None => None,
    }
}

struct XmlAttr {
    qname: String,
    value: String,
    /// Includes leading whitespace before `qname` through closing quote.
    remove_range: Range<usize>,
    /// Inside quotes (exclusive of quote bytes).
    value_range: Range<usize>,
    quote: u8,
}

struct XmlElem {
    qname: String,
    attrs: Vec<XmlAttr>,
    /// Full span `<tag ...>...</tag>` or `<tag .../>`.
    full_range: Range<usize>,
    attr_insert_pos: usize,
    self_close_range: Option<Range<usize>>,
    inner_range: Option<Range<usize>>,
    text: String,
    children: Vec<XmlElem>,
}

struct XmlParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    max_depth: u32,
    nodes: u32,
    entity_refs: u32,
    comments: Option<Vec<Range<usize>>>,
    retain_all_children: bool,
}

impl<'a> XmlParser<'a> {
    fn err(&self, msg: impl Into<String>) -> ImgError {
        ImgError::malformed(msg, Some(self.pos as u64))
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && is_xml_ws(self.bytes[self.pos]) {
            self.pos += 1;
        }
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.bytes[self.pos..].starts_with(pat)
    }

    fn read_name(&mut self) -> ImgResult<&'a str> {
        let start = self.pos;
        let mut iter = self.src[start..].char_indices();
        let Some((_, first)) = iter.next() else {
            return Err(self.err("expected XML name, found EOF"));
        };
        if !is_name_start(first) {
            return Err(self.err("invalid XML name start character"));
        }
        let mut end = start + first.len_utf8();
        for (rel, ch) in iter {
            if is_name_char(ch) {
                end = start + rel + ch.len_utf8();
            } else {
                break;
            }
        }
        let name = &self.src[start..end];
        if split_qname(name).is_none() {
            return Err(self.err("invalid XML QName"));
        }
        self.pos = end;
        Ok(name)
    }

    fn skip_comment(&mut self) -> ImgResult<()> {
        let start = self.pos;
        self.pos += 4; // `<!--`
        let rest = &self.src[self.pos..];
        let Some(idx) = rest.find("--") else {
            return Err(self.err("unterminated XML comment"));
        };
        if !rest[idx..].starts_with("-->") {
            return Err(self.err("illegal '--' inside XML comment"));
        }
        self.pos += idx + 3;
        if let Some(ref mut comments) = self.comments {
            if comments.len() >= MAX_XMP_NODES as usize {
                return Err(self.err("XMP packet exceeds maximum comment count"));
            }
            comments.push(start..self.pos);
        }
        Ok(())
    }

    fn skip_pi(&mut self) -> ImgResult<()> {
        self.pos += 2; // `<?`
        let _target = self.read_name()?;
        let rest = &self.src[self.pos..];
        if !rest.starts_with("?>") && !rest.as_bytes().first().is_some_and(|&b| is_xml_ws(b)) {
            return Err(self.err("malformed XML processing instruction"));
        }
        let Some(idx) = rest.find("?>") else {
            return Err(self.err("unterminated XML processing instruction"));
        };
        self.pos += idx + 2;
        Ok(())
    }

    fn skip_misc(&mut self) -> ImgResult<()> {
        loop {
            self.skip_ws();
            if self.starts_with(b"<!--") {
                self.skip_comment()?;
            } else if self.starts_with(b"<?") {
                self.skip_pi()?;
            } else if self.starts_with(b"<!") {
                return Err(self.err("DTD/DOCTYPE/ENTITY declarations are forbidden in XMP"));
            } else {
                return Ok(());
            }
        }
    }

    fn decode_entities(&mut self, raw: &str, base_off: usize, in_attr: bool) -> ImgResult<String> {
        if !in_attr && raw.contains("]]>") {
            return Err(ImgError::malformed(
                "illegal ']]>' sequence in XML character data",
                Some(base_off as u64),
            ));
        }
        if !raw.contains('&') {
            return Ok(raw.to_owned());
        }
        let mut out = String::with_capacity(raw.len());
        let mut i = 0usize;
        while let Some(rel) = raw[i..].find('&') {
            out.push_str(&raw[i..i + rel]);
            let amp = i + rel;
            self.entity_refs = self.entity_refs.saturating_add(1);
            if self.entity_refs > MAX_XMP_ENTITY_REFS {
                return Err(ImgError::malformed_bounds(
                    "XMP exceeds maximum entity reference count",
                    Some((base_off + amp) as u64),
                    u64::from(MAX_XMP_ENTITY_REFS),
                    u64::from(self.entity_refs),
                ));
            }
            let Some(semi_rel) = raw[amp + 1..].find(';') else {
                return Err(ImgError::malformed(
                    "unterminated XML entity reference",
                    Some((base_off + amp) as u64),
                ));
            };
            let ent = &raw[amp + 1..amp + 1 + semi_rel];
            let ch = match ent {
                "amp" => '&',
                "lt" => '<',
                "gt" => '>',
                "quot" => '"',
                "apos" => '\'',
                _ if ent.starts_with("#x") => {
                    let hex = &ent[2..];
                    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return Err(ImgError::malformed(
                            "invalid XML hex character reference",
                            Some((base_off + amp) as u64),
                        ));
                    }
                    let code = u32::from_str_radix(hex, 16).map_err(|_| {
                        ImgError::malformed(
                            "XML character reference overflow",
                            Some((base_off + amp) as u64),
                        )
                    })?;
                    char::from_u32(code)
                        .filter(|&c| is_xml_char(c))
                        .ok_or_else(|| {
                            ImgError::malformed(
                                "XML character reference is not a legal XML 1.0 character",
                                Some((base_off + amp) as u64),
                            )
                        })?
                }
                _ if ent.starts_with('#') => {
                    let dec = &ent[1..];
                    if dec.is_empty() || !dec.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(ImgError::malformed(
                            "invalid XML decimal character reference",
                            Some((base_off + amp) as u64),
                        ));
                    }
                    let code = dec.parse::<u32>().map_err(|_| {
                        ImgError::malformed(
                            "XML character reference overflow",
                            Some((base_off + amp) as u64),
                        )
                    })?;
                    char::from_u32(code)
                        .filter(|&c| is_xml_char(c))
                        .ok_or_else(|| {
                            ImgError::malformed(
                                "XML character reference is not a legal XML 1.0 character",
                                Some((base_off + amp) as u64),
                            )
                        })?
                }
                _ => {
                    return Err(ImgError::malformed(
                        format!(
                            "unknown or external XML entity '&{};' is forbidden",
                            err_preview(ent)
                        ),
                        Some((base_off + amp) as u64),
                    ));
                }
            };
            out.push(ch);
            i = amp + 1 + semi_rel + 1;
        }
        out.push_str(&raw[i..]);
        Ok(out)
    }

    fn parse_document(&mut self) -> ImgResult<XmlElem> {
        self.skip_misc()?;
        if !self.starts_with(b"<") || self.starts_with(b"</") {
            return Err(self.err("expected XML root element"));
        }
        let root = self.parse_element_iterative()?;
        self.skip_misc()?;
        if self.pos != self.bytes.len() {
            return Err(self.err("unexpected trailing content after XML root element"));
        }
        Ok(root)
    }

    fn parse_open_tag(&mut self, depth: u32) -> ImgResult<XmlElem> {
        if depth > self.max_depth {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::RecursionDepth,
                u64::from(self.max_depth),
                u64::from(depth),
                self.pos as u64,
                "XMP XML nesting depth exceeded",
            ));
        }
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > MAX_XMP_NODES {
            return Err(ImgError::malformed_bounds(
                "XMP exceeds maximum XML element count",
                Some(self.pos as u64),
                u64::from(MAX_XMP_NODES),
                u64::from(self.nodes),
            ));
        }
        let start = self.pos;
        self.pos += 1; // `<`
        let qname = self.read_name()?.to_owned();
        let mut attrs = Vec::new();
        let mut seen = BTreeSet::new();

        loop {
            let ws_start = self.pos;
            self.skip_ws();
            let had_ws = self.pos > ws_start;
            if self.starts_with(b"/>") {
                let sc = self.pos..self.pos + 2;
                self.pos += 2;
                return Ok(XmlElem {
                    qname,
                    attrs,
                    full_range: start..self.pos,
                    attr_insert_pos: sc.start,
                    self_close_range: Some(sc),
                    inner_range: None,
                    text: String::new(),
                    children: Vec::new(),
                });
            }
            if self.starts_with(b">") {
                let insert_pos = self.pos;
                self.pos += 1;
                return Ok(XmlElem {
                    qname,
                    attrs,
                    full_range: start..self.pos,
                    attr_insert_pos: insert_pos,
                    self_close_range: None,
                    inner_range: Some(self.pos..self.pos),
                    text: String::new(),
                    children: Vec::new(),
                });
            }
            if !had_ws {
                return Err(self.err("expected whitespace before XML attribute"));
            }
            if attrs.len() as u32 >= MAX_XMP_ATTRS_PER_ELEM {
                return Err(ImgError::malformed_bounds(
                    "XML element exceeds maximum attribute count",
                    Some(self.pos as u64),
                    u64::from(MAX_XMP_ATTRS_PER_ELEM),
                    (attrs.len() + 1) as u64,
                ));
            }
            let aname = self.read_name()?.to_owned();
            if !seen.insert(aname.clone()) {
                return Err(self.err(format!("duplicate XML attribute '{}'", err_preview(&aname))));
            }
            self.skip_ws();
            if !self.starts_with(b"=") {
                return Err(self.err("expected '=' after XML attribute name"));
            }
            self.pos += 1;
            self.skip_ws();
            let Some(&quote) = self.bytes.get(self.pos) else {
                return Err(self.err("expected quoted XML attribute value"));
            };
            if quote != b'"' && quote != b'\'' {
                return Err(self.err("XML attribute value must be quoted"));
            }
            self.pos += 1;
            let val_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos] != quote {
                if self.bytes[self.pos] == b'<' {
                    return Err(self.err("unescaped '<' inside XML attribute value"));
                }
                self.pos += 1;
            }
            if self.pos >= self.bytes.len() {
                return Err(self.err("unterminated XML attribute value"));
            }
            let val_end = self.pos;
            self.pos += 1;
            let value = self.decode_entities(&self.src[val_start..val_end], val_start, true)?;
            attrs.push(XmlAttr {
                qname: aname,
                value,
                remove_range: ws_start..self.pos,
                value_range: val_start..val_end,
                quote,
            });
        }
    }

    fn parse_element_iterative(&mut self) -> ImgResult<XmlElem> {
        let first = self.parse_open_tag(1)?;
        if first.self_close_range.is_some() {
            return Ok(first);
        }
        let mut stack = vec![first];
        while !stack.is_empty() {
            if self.pos >= self.bytes.len() {
                return Err(self.err("unclosed XML element at EOF"));
            }
            if self.bytes[self.pos] != b'<' {
                let start = self.pos;
                let rel = self.bytes[start..]
                    .iter()
                    .position(|&b| b == b'<')
                    .unwrap_or(self.bytes.len() - start);
                self.pos = start + rel;
                let decoded = self.decode_entities(&self.src[start..self.pos], start, false)?;
                // Only retain decoded text for shallow XMP nodes (depth <= 6) to bound memory.
                if stack.len() <= 6 {
                    stack.last_mut().unwrap().text.push_str(&decoded);
                }
                continue;
            }
            if self.starts_with(b"</") {
                let close_start = self.pos;
                self.pos += 2;
                let cname = self.read_name()?;
                self.skip_ws();
                if !self.starts_with(b">") {
                    return Err(self.err("expected '>' to close XML end tag"));
                }
                self.pos += 1;
                let mut elem = stack.pop().unwrap();
                if elem.qname != cname {
                    return Err(self.err(format!(
                        "mismatched XML closing tag </{}> for <{}>",
                        err_preview(cname),
                        err_preview(&elem.qname)
                    )));
                }
                elem.full_range.end = self.pos;
                if let Some(ref mut inner) = elem.inner_range {
                    inner.end = close_start;
                }
                let keep = self.retain_all_children || stack.len() <= 6;
                if let Some(parent) = stack.last_mut() {
                    if keep {
                        parent.children.push(elem);
                    }
                } else {
                    return Ok(elem);
                }
            } else if self.starts_with(b"<!--") {
                self.skip_comment()?;
            } else if self.starts_with(b"<![CDATA[") {
                self.pos += 9;
                let rest = &self.src[self.pos..];
                let Some(idx) = rest.find("]]>") else {
                    return Err(self.err("unterminated XML CDATA section"));
                };
                if stack.len() <= 6 {
                    stack.last_mut().unwrap().text.push_str(&rest[..idx]);
                }
                self.pos += idx + 3;
            } else if self.starts_with(b"<!") {
                return Err(self.err("DTD/DOCTYPE/ENTITY declarations are forbidden in XMP"));
            } else if self.starts_with(b"<?") {
                self.skip_pi()?;
            } else {
                let depth = (stack.len() as u32).saturating_add(1);
                let child = self.parse_open_tag(depth)?;
                if child.self_close_range.is_some() {
                    if (self.retain_all_children || stack.len() <= 6)
                        && let Some(parent) = stack.last_mut()
                    {
                        parent.children.push(child);
                    }
                } else {
                    stack.push(child);
                }
            }
        }
        Err(self.err("unexpected end of XML parse"))
    }
}

/// Zero-clone parent-linked XML namespace scope so inspecting up to
/// [`MAX_XMP_NODES`] elements stays linear in total `xmlns*` declarations
/// rather than `O(nodes * ns_bytes)`.
struct NsScope<'a> {
    parent: Option<&'a NsScope<'a>>,
    base: Option<&'a BTreeMap<String, String>>,
    local: BTreeMap<&'a str, &'a str>,
}

impl<'a> NsScope<'a> {
    fn root() -> Self {
        let mut local = BTreeMap::new();
        local.insert("xml", "http://www.w3.org/XML/1998/namespace");
        Self {
            parent: None,
            base: None,
            local,
        }
    }

    fn from_owned(base: &'a BTreeMap<String, String>) -> Self {
        Self {
            parent: None,
            base: Some(base),
            local: BTreeMap::new(),
        }
    }

    fn extend(&'a self, elem: &'a XmlElem) -> Self {
        let mut local = BTreeMap::new();
        for a in &elem.attrs {
            if let Some(prefix) = a.qname.strip_prefix("xmlns:") {
                if !prefix.is_empty() {
                    local.insert(prefix, a.value.as_str());
                }
            } else if a.qname == "xmlns" {
                local.insert("", a.value.as_str());
            }
        }
        Self {
            parent: Some(self),
            base: None,
            local,
        }
    }

    fn get(&self, prefix: &str) -> Option<&'a str> {
        let mut cur = Some(self);
        while let Some(scope) = cur {
            if let Some(&uri) = scope.local.get(prefix) {
                return Some(uri);
            }
            if let Some(base) = scope.base
                && let Some(uri) = base.get(prefix)
            {
                return Some(uri.as_str());
            }
            cur = scope.parent;
        }
        None
    }

    fn to_owned_map(&self) -> BTreeMap<String, String> {
        let mut chain = Vec::new();
        let mut cur = Some(self);
        while let Some(scope) = cur {
            chain.push(scope);
            cur = scope.parent;
        }
        let mut out = BTreeMap::new();
        for scope in chain.into_iter().rev() {
            if let Some(base) = scope.base {
                for (k, v) in base {
                    out.insert(k.clone(), v.clone());
                }
            }
            for (&k, &v) in &scope.local {
                out.insert(k.to_owned(), v.to_owned());
            }
        }
        out
    }
}

fn resolve_elem_ns<'a>(qname: &'a str, ns: &'a NsScope<'_>) -> (Option<&'a str>, &'a str) {
    let Some((prefix, local)) = split_qname(qname) else {
        return (None, qname);
    };
    let uri = ns.get(prefix.unwrap_or(""));
    (uri, local)
}

fn is_ns_elem(qname: &str, ns: &NsScope<'_>, want_ns: &str, want_local: &str) -> bool {
    let (uri, local) = resolve_elem_ns(qname, ns);
    uri == Some(want_ns) && local == want_local
}

fn find_rdf_root<'a>(
    root: &'a XmlElem,
    base_ns: &NsScope<'_>,
) -> Option<(&'a XmlElem, BTreeMap<String, String>)> {
    let rns = base_ns.extend(root);
    if is_ns_elem(&root.qname, &rns, NS_RDF, "RDF") {
        return Some((root, rns.to_owned_map()));
    }
    if is_ns_elem(&root.qname, &rns, NS_X, "xmpmeta")
        || is_ns_elem(&root.qname, &rns, NS_X, "xapmeta")
    {
        for child in &root.children {
            let cns = rns.extend(child);
            if is_ns_elem(&child.qname, &cns, NS_RDF, "RDF") {
                return Some((child, cns.to_owned_map()));
            }
        }
    }
    None
}

fn make_anchor(elem: &XmlElem, ns_in_scope: BTreeMap<String, String>) -> AnchorElem {
    AnchorElem {
        qname: elem.qname.clone(),
        attr_insert_pos: elem.attr_insert_pos,
        self_close_range: elem.self_close_range.clone(),
        close_tag_start: elem.inner_range.as_ref().map(|r| r.end),
        ns_in_scope,
    }
}

fn element_remove_range(src: &str, full: &Range<usize>, floor: usize) -> Range<usize> {
    let b = src.as_bytes();
    let mut start = full.start;
    while start > floor && matches!(b[start - 1], b' ' | b'\t') {
        start -= 1;
    }
    if start > floor && b[start - 1] == b'\n' {
        start -= 1;
        if start > floor && b[start - 1] == b'\r' {
            start -= 1;
        }
        start..full.end
    } else {
        full.clone()
    }
}

fn parse_xmp_bool(s: &str, name: &str, allow_01: bool) -> ImgResult<bool> {
    match s.trim() {
        "True" | "true" => Ok(true),
        "False" | "false" => Ok(false),
        "1" if allow_01 => Ok(true),
        "0" if allow_01 => Ok(false),
        _ => Err(ImgError::malformed(
            format!("invalid boolean value for {name}: '{}'", err_preview(s)),
            None,
        )),
    }
}

fn parse_xmp_f32(s: &str, name: &str) -> ImgResult<f32> {
    let v = s.trim().parse::<f32>().map_err(|_| {
        ImgError::malformed(
            format!("invalid numeric value for {name}: '{}'", err_preview(s)),
            None,
        )
    })?;
    if !v.is_finite() {
        return Err(ImgError::malformed(
            format!("non-finite numeric value for {name}"),
            None,
        ));
    }
    Ok(v)
}

fn assign_scalar(
    key: FieldKey,
    val: &str,
    m: &mut XmpMetadata,
    c: &mut CrsSettings,
) -> ImgResult<()> {
    let name = key.local_name();
    match key {
        FieldKey::Rating => {
            let r = val.trim().parse::<i8>().map_err(|_| {
                ImgError::malformed(format!("invalid xmp:Rating '{}'", err_preview(val)), None)
            })?;
            m.rating = Some(r);
        }
        FieldKey::Label => m.label = Some(val.to_owned()),
        FieldKey::CreateDate => m.create_date = Some(val.to_owned()),
        FieldKey::ModifyDate => m.modify_date = Some(val.to_owned()),
        FieldKey::CreatorTool => m.creator_tool = Some(val.to_owned()),
        FieldKey::Marked => m.marked = Some(parse_xmp_bool(val, "xmpRights:Marked", false)?),
        FieldKey::Urgency => {
            let u = val.trim().parse::<u8>().map_err(|_| {
                ImgError::malformed(
                    format!("invalid photoshop:Urgency '{}'", err_preview(val)),
                    None,
                )
            })?;
            m.urgency = Some(u);
        }
        FieldKey::Headline => m.headline = Some(val.to_owned()),
        FieldKey::Credit => m.credit = Some(val.to_owned()),
        FieldKey::Source => m.source = Some(val.to_owned()),
        FieldKey::City => m.city = Some(val.to_owned()),
        FieldKey::State => m.state = Some(val.to_owned()),
        FieldKey::Country => m.country = Some(val.to_owned()),
        FieldKey::Location => m.location = Some(val.to_owned()),
        FieldKey::CountryCode => m.country_code = Some(val.to_owned()),
        FieldKey::IntellectualGenre => m.intellectual_genre = Some(val.to_owned()),
        FieldKey::Orientation => {
            let raw = val.trim().parse::<u16>().map_err(|_| {
                ImgError::malformed(
                    format!("invalid tiff:Orientation '{}'", err_preview(val)),
                    None,
                )
            })?;
            let o = Orientation::from_exif(raw).ok_or_else(|| {
                ImgError::malformed(format!("tiff:Orientation {raw} out of range 1..=8"), None)
            })?;
            m.orientation = Some(o);
        }
        FieldKey::DateTimeOriginal => m.date_time_original = Some(val.to_owned()),
        FieldKey::CrsWhiteBalance => c.white_balance = Some(val.to_owned()),
        FieldKey::CrsTemperature => c.temperature = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsTint => c.tint = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsExposure2012 => c.exposure_2012 = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsContrast2012 => c.contrast_2012 = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsHighlights2012 => c.highlights_2012 = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsShadows2012 => c.shadows_2012 = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsWhites2012 => c.whites_2012 = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsBlacks2012 => c.blacks_2012 = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsClarity2012 => c.clarity_2012 = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsVibrance => c.vibrance = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsSaturation => c.saturation = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsLuminanceSmoothing => c.luminance_smoothing = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsLuminanceNrDetail => {
            c.luminance_noise_reduction_detail = Some(parse_xmp_f32(val, name)?)
        }
        FieldKey::CrsColorNr => c.color_noise_reduction = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsAutoLateralCa => {
            c.auto_lateral_ca = Some(parse_xmp_bool(val, "crs:AutoLateralCA", true)?)
        }
        FieldKey::CrsDefringePurple => c.defringe_purple_amount = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsHasCrop => c.has_crop = Some(parse_xmp_bool(val, "crs:HasCrop", false)?),
        FieldKey::CrsCropTop => c.crop_top = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsCropLeft => c.crop_left = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsCropBottom => c.crop_bottom = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsCropRight => c.crop_right = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsCropAngle => c.crop_angle = Some(parse_xmp_f32(val, name)?),
        FieldKey::CrsHasSettings => {
            c.has_settings = Some(parse_xmp_bool(val, "crs:HasSettings", false)?)
        }
        FieldKey::Title
        | FieldKey::Description
        | FieldKey::Rights
        | FieldKey::Creators
        | FieldKey::Keywords
        | FieldKey::HierarchicalKeywords
        | FieldKey::CrsToneCurvePv2012 => {}
    }
    Ok(())
}

fn extract_description(
    src: &str,
    desc: &XmlElem,
    desc_ns: &NsScope<'_>,
    meta: &mut XmpMetadata,
    crs: &mut CrsSettings,
    spans: &mut BTreeMap<FieldKey, Vec<FieldSpan>>,
) -> ImgResult<()> {
    for attr in &desc.attrs {
        let Some((Some(prefix), local)) = split_qname(&attr.qname) else {
            continue;
        };
        if prefix == "xmlns" {
            continue;
        }
        let Some(uri) = desc_ns.get(prefix) else {
            continue;
        };
        let Some(key) = FieldKey::from_ns_local(uri, local) else {
            continue;
        };
        if key.spec().3 != FieldShape::Attr {
            continue;
        }
        assign_scalar(key, &attr.value, meta, crs)?;
        spans.entry(key).or_default().push(FieldSpan {
            remove_range: attr.remove_range.clone(),
            attr_value: Some((attr.value_range.clone(), attr.quote)),
            alt_default: None,
        });
    }

    let floor = desc
        .inner_range
        .as_ref()
        .map_or(desc.full_range.start, |r| r.start);
    let mut prev_end = floor;
    for child in &desc.children {
        let cns = desc_ns.extend(child);
        let (Some(uri), local) = resolve_elem_ns(&child.qname, &cns) else {
            prev_end = child.full_range.end;
            continue;
        };
        let Some(key) = FieldKey::from_ns_local(uri, local) else {
            prev_end = child.full_range.end;
            continue;
        };
        let remove_range = element_remove_range(src, &child.full_range, prev_end);
        prev_end = child.full_range.end;
        match key.spec().3 {
            FieldShape::Attr => {
                if child.children.is_empty() {
                    assign_scalar(key, &child.text, meta, crs)?;
                    spans.entry(key).or_default().push(FieldSpan {
                        remove_range,
                        attr_value: None,
                        alt_default: None,
                    });
                }
            }
            FieldShape::Alt => {
                let mut picked: Option<(String, Option<AltDefaultSpan>)> = None;
                for cont in &child.children {
                    let kns = cns.extend(cont);
                    if !is_ns_elem(&cont.qname, &kns, NS_RDF, "Alt") {
                        continue;
                    }
                    let lis: Vec<&XmlElem> = cont
                        .children
                        .iter()
                        .filter(|li| {
                            let lns = kns.extend(li);
                            is_ns_elem(&li.qname, &lns, NS_RDF, "li")
                        })
                        .collect();
                    let default_li = lis
                        .iter()
                        .copied()
                        .find(|li| {
                            li.attrs
                                .iter()
                                .any(|a| a.qname == "xml:lang" && a.value == "x-default")
                        })
                        .or_else(|| lis.first().copied());
                    if let Some(li) = default_li {
                        let target = if lis.len() > 1 {
                            if let Some(ref inner) = li.inner_range {
                                Some(AltDefaultSpan::Inner(inner.clone()))
                            } else {
                                li.self_close_range
                                    .as_ref()
                                    .map(|sc| AltDefaultSpan::SelfClose {
                                        range: sc.clone(),
                                        qname: li.qname.clone(),
                                    })
                            }
                        } else {
                            None
                        };
                        picked = Some((li.text.clone(), target));
                        break;
                    }
                }
                let alt_default = if let Some((text, target)) = picked {
                    match key {
                        FieldKey::Title => meta.title = Some(text),
                        FieldKey::Description => meta.description = Some(text),
                        FieldKey::Rights => meta.rights = Some(text),
                        _ => {}
                    }
                    target
                } else {
                    None
                };
                spans.entry(key).or_default().push(FieldSpan {
                    remove_range,
                    attr_value: None,
                    alt_default,
                });
            }
            FieldShape::Seq | FieldShape::Bag => {
                let want = if key.spec().3 == FieldShape::Seq {
                    "Seq"
                } else {
                    "Bag"
                };
                let mut items = Vec::new();
                for cont in &child.children {
                    let kns = cns.extend(cont);
                    if !is_ns_elem(&cont.qname, &kns, NS_RDF, want) {
                        continue;
                    }
                    for li in &cont.children {
                        let lns = kns.extend(li);
                        if is_ns_elem(&li.qname, &lns, NS_RDF, "li") {
                            items.push(li.text.clone());
                        }
                    }
                }
                match key {
                    FieldKey::Creators => meta.creators = items,
                    FieldKey::Keywords => meta.keywords = items,
                    FieldKey::HierarchicalKeywords => meta.hierarchical_keywords = items,
                    FieldKey::CrsToneCurvePv2012 => {
                        let mut pts = Vec::with_capacity(items.len());
                        for item in items {
                            let Some((xs, ys)) = item.split_once(',') else {
                                return Err(ImgError::malformed(
                                    format!(
                                        "invalid crs:ToneCurvePV2012 point '{}'",
                                        err_preview(&item)
                                    ),
                                    None,
                                ));
                            };
                            let x = xs.trim().parse::<u8>().map_err(|_| {
                                ImgError::malformed(
                                    format!("invalid crs:ToneCurvePV2012 x '{}'", err_preview(xs)),
                                    None,
                                )
                            })?;
                            let y = ys.trim().parse::<u8>().map_err(|_| {
                                ImgError::malformed(
                                    format!("invalid crs:ToneCurvePV2012 y '{}'", err_preview(ys)),
                                    None,
                                )
                            })?;
                            pts.push((x, y));
                        }
                        crs.tone_curve_pv2012 = pts;
                    }
                    _ => {}
                }
                spans.entry(key).or_default().push(FieldSpan {
                    remove_range,
                    attr_value: None,
                    alt_default: None,
                });
            }
        }
    }
    Ok(())
}

fn ensure_prefix(
    ns_in_scope: &mut BTreeMap<String, String>,
    added_ns: &mut Vec<(String, &'static str)>,
    uri: &'static str,
    preferred: &'static str,
) -> String {
    if ns_in_scope.get(preferred).is_some_and(|u| u == uri) {
        return preferred.to_owned();
    }
    if let Some((existing, _)) = ns_in_scope
        .iter()
        .find(|(p, u)| !p.is_empty() && u.as_str() == uri)
    {
        return existing.clone();
    }
    let mut candidate = preferred.to_owned();
    let mut n = 1u32;
    while ns_in_scope.contains_key(&candidate) {
        candidate = format!("{preferred}{n}");
        n += 1;
    }
    ns_in_scope.insert(candidate.clone(), uri.to_owned());
    added_ns.push((candidate.clone(), uri));
    candidate
}

fn render_child_element(
    key: FieldKey,
    prefix: &str,
    rdf_prefix: &str,
    enc: &EncodedField,
    out: &mut String,
) {
    let local = key.local_name();
    match (key.spec().3, enc) {
        (FieldShape::Alt, EncodedField::Scalar(val)) => {
            let _ = write!(
                out,
                "\n   <{prefix}:{local}>\n    <{rdf_prefix}:Alt>\n     <{rdf_prefix}:li xml:lang=\"x-default\">"
            );
            escape_xml_text(val, out);
            let _ = write!(
                out,
                "</{rdf_prefix}:li>\n    </{rdf_prefix}:Alt>\n   </{prefix}:{local}>"
            );
        }
        (FieldShape::Seq | FieldShape::Bag, EncodedField::List(items)) => {
            let cont = if key.spec().3 == FieldShape::Seq {
                "Seq"
            } else {
                "Bag"
            };
            let _ = write!(out, "\n   <{prefix}:{local}>\n    <{rdf_prefix}:{cont}>");
            for item in items {
                let _ = write!(out, "\n     <{rdf_prefix}:li>");
                escape_xml_text(item, out);
                let _ = write!(out, "</{rdf_prefix}:li>");
            }
            let _ = write!(out, "\n    </{rdf_prefix}:{cont}>\n   </{prefix}:{local}>");
        }
        _ => {}
    }
}

fn raw_field_bytes(meta: &XmpMetadata, crs: &CrsSettings) -> u64 {
    let mut total = 0u64;
    for s in [
        meta.label.as_deref(),
        meta.create_date.as_deref(),
        meta.modify_date.as_deref(),
        meta.creator_tool.as_deref(),
        meta.title.as_deref(),
        meta.description.as_deref(),
        meta.rights.as_deref(),
        meta.headline.as_deref(),
        meta.credit.as_deref(),
        meta.source.as_deref(),
        meta.city.as_deref(),
        meta.state.as_deref(),
        meta.country.as_deref(),
        meta.location.as_deref(),
        meta.country_code.as_deref(),
        meta.intellectual_genre.as_deref(),
        meta.date_time_original.as_deref(),
        crs.white_balance.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        total = total.saturating_add(s.len() as u64);
    }
    for list in [&meta.creators, &meta.keywords, &meta.hierarchical_keywords] {
        for s in list {
            total = total.saturating_add(s.len() as u64);
        }
    }
    total
}

fn child_element_len(key: FieldKey, prefix: &str, rdf_prefix: &str, enc: &EncodedField) -> u64 {
    let p = prefix.len() as u64;
    let l = key.local_name().len() as u64;
    let r = rdf_prefix.len() as u64;
    match (key.spec().3, enc) {
        (FieldShape::Alt, EncodedField::Scalar(val)) => {
            // "\n   <p:l>\n    <r:Alt>\n     <r:li xml:lang=\"x-default\">" + val + "</r:li>\n    </r:Alt>\n   </p:l>"
            (7 + p + l)
                .saturating_add(11 + r)
                .saturating_add(32 + r)
                .saturating_add(escaped_xml_text_len(val))
                .saturating_add(6 + r)
                .saturating_add(12 + r)
                .saturating_add(8 + p + l)
        }
        (FieldShape::Seq | FieldShape::Bag, EncodedField::List(items)) => {
            let mut n = (7 + p + l)
                .saturating_add(11 + r)
                .saturating_add(12 + r)
                .saturating_add(8 + p + l);
            for item in items {
                // "\n     <r:li>" + item + "</r:li>"
                n = n
                    .saturating_add(11 + r)
                    .saturating_add(escaped_xml_text_len(item))
                    .saturating_add(6 + r);
            }
            n
        }
        _ => 0,
    }
}

fn serialize_fresh(
    meta: &XmpMetadata,
    crs: &CrsSettings,
    budget: &ResourceBudget,
) -> ImgResult<String> {
    const HEADER: &str = "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
         <x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n\
         \x20<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
         \x20\x20<rdf:Description rdf:about=\"\"";
    const FOOTER: &str = " </rdf:RDF>\n</x:xmpmeta>\n<?xpacket end=\"w\"?>\n";

    check_xmp_output_bytes(
        budget,
        (HEADER.len() as u64)
            .saturating_add(FOOTER.len() as u64)
            .saturating_add(raw_field_bytes(meta, crs)),
    )?;

    let mut ns = BTreeMap::new();
    let mut added_ns = Vec::new();
    let mut attrs = String::new();
    let mut children = String::new();

    for &key in ALL_FIELDS {
        let enc = encode_field(key, meta, crs);
        if enc == EncodedField::Absent {
            continue;
        }
        let (uri, pref, _, shape) = key.spec();
        let prefix = ensure_prefix(&mut ns, &mut added_ns, uri, pref);
        match (shape, &enc) {
            (FieldShape::Attr, EncodedField::Scalar(val)) => {
                let add = (8 + prefix.len() + key.local_name().len()) as u64
                    + escaped_xml_attr_len(val, b'"');
                check_xmp_output_bytes(
                    budget,
                    (attrs.len() as u64)
                        .saturating_add(children.len() as u64)
                        .saturating_add(add),
                )?;
                let _ = write!(attrs, "\n   {prefix}:{}=\"", key.local_name());
                escape_xml_attr(val, b'"', &mut attrs);
                attrs.push('"');
            }
            _ => {
                let add = child_element_len(key, &prefix, "rdf", &enc);
                check_xmp_output_bytes(
                    budget,
                    (attrs.len() as u64)
                        .saturating_add(children.len() as u64)
                        .saturating_add(add),
                )?;
                render_child_element(key, &prefix, "rdf", &enc, &mut children);
            }
        }
    }

    let ns_bytes: u64 = added_ns
        .iter()
        .map(|(p, uri)| (14 + p.len() + uri.len()) as u64)
        .sum();
    let desc_close: u64 = if children.is_empty() { 3 } else { 1 + 22 };
    let total_len = (HEADER.len() as u64)
        .saturating_add(ns_bytes)
        .saturating_add(attrs.len() as u64)
        .saturating_add(children.len() as u64)
        .saturating_add(desc_close)
        .saturating_add(FOOTER.len() as u64);
    check_xmp_output_bytes(budget, total_len)?;

    let mut out = String::with_capacity(total_len as usize);
    out.push_str(HEADER);
    for (p, uri) in added_ns {
        let _ = write!(out, "\n    xmlns:{p}=\"{uri}\"");
    }
    out.push_str(&attrs);
    if children.is_empty() {
        out.push_str("/>\n");
    } else {
        out.push('>');
        out.push_str(&children);
        out.push_str("\n  </rdf:Description>\n");
    }
    out.push_str(FOOTER);
    Ok(out)
}

struct Edit {
    range: Range<usize>,
    order: usize,
    replacement: String,
}

fn splice_packet(
    orig: &ParsedPacket,
    meta: &XmpMetadata,
    crs: &CrsSettings,
    budget: &ResourceBudget,
) -> ImgResult<String> {
    check_xmp_output_bytes(budget, raw_field_bytes(meta, crs))?;
    let mut edits: Vec<Edit> = Vec::new();
    let mut next_order = 0usize;
    let mut added_bytes = 0u64;
    let mut push_edit = |range: Range<usize>, replacement: String| {
        edits.push(Edit {
            range,
            order: next_order,
            replacement,
        });
        next_order += 1;
    };

    let mut ns_in_scope = orig
        .primary_desc
        .as_ref()
        .unwrap_or(&orig.rdf_anchor)
        .ns_in_scope
        .clone();
    let mut added_ns = Vec::new();
    let mut new_attrs = String::new();
    let mut new_children = String::new();
    let rdf_prefix = if ns_in_scope
        .get(&orig.rdf_prefix)
        .is_some_and(|u| u == NS_RDF)
    {
        orig.rdf_prefix.clone()
    } else {
        ensure_prefix(&mut ns_in_scope, &mut added_ns, NS_RDF, "rdf")
    };
    let rdf_prefix = &rdf_prefix;

    for &key in ALL_FIELDS {
        let old_enc = encode_field(key, &orig.initial_meta, &orig.initial_crs);
        let new_enc = encode_field(key, meta, crs);
        if old_enc == new_enc {
            continue;
        }
        let existing = orig.spans.get(&key).map_or(&[][..], Vec::as_slice);
        let (uri, pref, _, shape) = key.spec();

        match (shape, &new_enc) {
            (_, EncodedField::Absent) => {
                for sp in existing {
                    push_edit(sp.remove_range.clone(), String::new());
                }
            }
            (FieldShape::Attr, EncodedField::Scalar(val)) => {
                if let Some((first, rest)) = existing.split_first()
                    && let Some((ref vrange, quote)) = first.attr_value
                {
                    let esc_len = escaped_xml_attr_len(val, quote);
                    added_bytes = added_bytes.saturating_add(esc_len);
                    check_xmp_output_bytes(budget, added_bytes)?;
                    let mut escaped = String::with_capacity(esc_len as usize);
                    escape_xml_attr(val, quote, &mut escaped);
                    push_edit(vrange.clone(), escaped);
                    for sp in rest {
                        push_edit(sp.remove_range.clone(), String::new());
                    }
                } else {
                    for sp in existing {
                        push_edit(sp.remove_range.clone(), String::new());
                    }
                    let prefix = ensure_prefix(&mut ns_in_scope, &mut added_ns, uri, pref);
                    let add = ((8 + prefix.len() + key.local_name().len()) as u64)
                        .saturating_add(escaped_xml_attr_len(val, b'"'));
                    added_bytes = added_bytes.saturating_add(add);
                    check_xmp_output_bytes(budget, added_bytes)?;
                    let _ = write!(new_attrs, "\n   {prefix}:{}=\"", key.local_name());
                    escape_xml_attr(val, b'"', &mut new_attrs);
                    new_attrs.push('"');
                }
            }
            (FieldShape::Alt, EncodedField::Scalar(val)) => {
                if let Some((first, rest)) = existing.split_first()
                    && let Some(ref target) = first.alt_default
                {
                    let esc_len = escaped_xml_text_len(val);
                    match target {
                        AltDefaultSpan::Inner(inner) => {
                            added_bytes = added_bytes.saturating_add(esc_len);
                            check_xmp_output_bytes(budget, added_bytes)?;
                            let mut escaped = String::with_capacity(esc_len as usize);
                            escape_xml_text(val, &mut escaped);
                            push_edit(inner.clone(), escaped);
                        }
                        AltDefaultSpan::SelfClose { range, qname } => {
                            let repl_len = esc_len.saturating_add((4 + qname.len()) as u64);
                            added_bytes = added_bytes.saturating_add(repl_len);
                            check_xmp_output_bytes(budget, added_bytes)?;
                            let mut repl = String::with_capacity(repl_len as usize);
                            repl.push('>');
                            escape_xml_text(val, &mut repl);
                            let _ = write!(repl, "</{qname}>");
                            push_edit(range.clone(), repl);
                        }
                    }
                    for sp in rest {
                        push_edit(sp.remove_range.clone(), String::new());
                    }
                } else {
                    for sp in existing {
                        push_edit(sp.remove_range.clone(), String::new());
                    }
                    let prefix = ensure_prefix(&mut ns_in_scope, &mut added_ns, uri, pref);
                    let add = child_element_len(key, &prefix, rdf_prefix, &new_enc);
                    added_bytes = added_bytes.saturating_add(add);
                    check_xmp_output_bytes(budget, added_bytes)?;
                    render_child_element(key, &prefix, rdf_prefix, &new_enc, &mut new_children);
                }
            }
            _ => {
                for sp in existing {
                    push_edit(sp.remove_range.clone(), String::new());
                }
                let prefix = ensure_prefix(&mut ns_in_scope, &mut added_ns, uri, pref);
                let add = child_element_len(key, &prefix, rdf_prefix, &new_enc);
                added_bytes = added_bytes.saturating_add(add);
                check_xmp_output_bytes(budget, added_bytes)?;
                render_child_element(key, &prefix, rdf_prefix, &new_enc, &mut new_children);
            }
        }
    }

    let mut attr_blob = String::new();
    for (p, uri) in added_ns {
        let _ = write!(attr_blob, "\n    xmlns:{p}=\"{uri}\"");
    }
    attr_blob.push_str(&new_attrs);

    if !attr_blob.is_empty() || !new_children.is_empty() {
        if let Some(ref desc) = orig.primary_desc {
            if let Some(ref sc) = desc.self_close_range {
                let mut repl = attr_blob;
                if new_children.is_empty() {
                    repl.push_str("/>");
                } else {
                    repl.push('>');
                    repl.push_str(&new_children);
                    let _ = write!(repl, "\n  </{}>", desc.qname);
                }
                push_edit(sc.clone(), repl);
            } else {
                if !attr_blob.is_empty() {
                    push_edit(desc.attr_insert_pos..desc.attr_insert_pos, attr_blob);
                }
                if !new_children.is_empty()
                    && let Some(close_pos) = desc.close_tag_start
                {
                    let mut insert = new_children;
                    insert.push('\n');
                    push_edit(close_pos..close_pos, insert);
                }
            }
        } else {
            let mut block =
                format!("\n  <{rdf_prefix}:Description {rdf_prefix}:about=\"\"{attr_blob}");
            if new_children.is_empty() {
                block.push_str("/>");
            } else {
                block.push('>');
                block.push_str(&new_children);
                let _ = write!(block, "\n  </{rdf_prefix}:Description>");
            }
            if let Some(ref sc) = orig.rdf_anchor.self_close_range {
                push_edit(
                    sc.clone(),
                    format!(">{block}\n </{}>", orig.rdf_anchor.qname),
                );
            } else if let Some(close_pos) = orig.rdf_anchor.close_tag_start {
                block.push('\n');
                push_edit(close_pos..close_pos, block);
            }
        }
    }

    edits.sort_by_key(|e| (e.range.start, e.range.end, e.order));
    let mut removed = 0u64;
    let mut inserted = 0u64;
    for edit in &edits {
        removed = removed.saturating_add((edit.range.end - edit.range.start) as u64);
        inserted = inserted.saturating_add(edit.replacement.len() as u64);
    }
    let final_len = (orig.source.len() as u64)
        .saturating_sub(removed)
        .saturating_add(inserted);
    check_xmp_output_bytes(budget, final_len)?;
    let mut out = String::with_capacity(final_len as usize);
    let mut cursor = 0usize;
    for edit in edits {
        debug_assert!(edit.range.start >= cursor, "overlapping XMP splice edits");
        out.push_str(&orig.source[cursor..edit.range.start]);
        out.push_str(&edit.replacement);
        cursor = edit.range.end;
    }
    out.push_str(&orig.source[cursor..]);
    Ok(out)
}

const NS_XML: &str = "http://www.w3.org/XML/1998/namespace";
const NS_EXIF_EX: &str = "http://cipa.jp/exif/1.0/";
const NS_AUX: &str = "http://ns.adobe.com/exif/1.0/aux/";
const NS_IPTC_EXT: &str = "http://iptc.org/std/Iptc4xmpExt/2008-02-29/";
const NS_XMP_MM: &str = "http://ns.adobe.com/xap/1.0/mm/";
const NS_PLUS: &str = "http://ns.useplus.org/ldf/xmp/1.0/";
const NS_HDRGM: &str = "http://ns.adobe.com/hdr-gain-map/1.0/";
const NS_GCONTAINER: &str = "http://ns.google.com/photos/1.0/container/";
const NS_GCONTAINER_ITEM: &str = "http://ns.google.com/photos/1.0/container/item/";

#[derive(Clone, Copy)]
struct XmpScrubMode {
    strip_gps: bool,
    strip_serial: bool,
    strip_private: bool,
    keep_copyright: bool,
    gain_map_only: bool,
    preserve_gain_map: bool,
}

fn is_gain_map_ns(uri: Option<&str>) -> bool {
    matches!(uri, Some(NS_HDRGM | NS_GCONTAINER | NS_GCONTAINER_ITEM))
}

fn is_xmp_gps_prop(uri: Option<&str>, local: &str) -> bool {
    match uri {
        Some(NS_EXIF | NS_EXIF_EX) => local.starts_with("GPS"),
        Some(NS_IPTC_CORE) => matches!(local, "Location" | "CountryCode"),
        Some(NS_IPTC_EXT) => matches!(local, "LocationCreated" | "LocationShown"),
        Some(NS_PHOTOSHOP) => matches!(local, "City" | "State" | "Country"),
        _ => false,
    }
}

fn is_xmp_serial_prop(uri: Option<&str>, local: &str) -> bool {
    if matches!(
        local,
        "SerialNumber"
            | "BodySerialNumber"
            | "LensSerialNumber"
            | "CameraSerialNumber"
            | "InternalSerialNumber"
            | "CameraOwnerName"
            | "OwnerName"
            | "ImageUniqueID"
    ) {
        return true;
    }
    match uri {
        Some(NS_AUX) => matches!(local, "LensID" | "ImageNumber"),
        Some(NS_EXIF) => local == "MakerNote",
        Some(NS_XMP_MM) => matches!(
            local,
            "DocumentID" | "InstanceID" | "OriginalDocumentID" | "DerivedFrom" | "History"
        ),
        Some(NS_CRS) => local == "RawFileName",
        _ => false,
    }
}

fn is_xmp_copyright_prop(uri: Option<&str>, local: &str) -> bool {
    match uri {
        Some(NS_DC) => matches!(local, "rights" | "creator"),
        Some(NS_XMP_RIGHTS) => true,
        Some(NS_PHOTOSHOP) => matches!(local, "Credit" | "Source" | "AuthorsPosition"),
        Some(NS_TIFF) => matches!(local, "Copyright" | "Artist"),
        Some(NS_PLUS) => matches!(
            local,
            "CopyrightOwner" | "Licensor" | "CreditLineRequired" | "CopyrightStatus"
        ),
        _ => false,
    }
}

fn is_xmp_public_prop(uri: Option<&str>, local: &str) -> bool {
    match uri {
        Some(NS_DC) => matches!(
            local,
            "title" | "description" | "subject" | "language" | "format" | "type"
        ),
        Some(NS_PHOTOSHOP) => matches!(local, "Headline" | "City" | "State" | "Country"),
        Some(NS_IPTC_CORE) => matches!(
            local,
            "IntellectualGenre" | "SubjectCode" | "Scene" | "Location" | "CountryCode"
        ),
        Some(NS_IPTC_EXT) => matches!(local, "LocationCreated" | "LocationShown"),
        Some(NS_TIFF) => matches!(
            local,
            "Orientation"
                | "Make"
                | "Model"
                | "ImageDescription"
                | "XResolution"
                | "YResolution"
                | "ResolutionUnit"
        ),
        Some(NS_EXIF) => {
            local.starts_with("GPS")
                || matches!(
                    local,
                    "ColorSpace"
                        | "DateTimeOriginal"
                        | "ExposureTime"
                        | "FNumber"
                        | "ISOSpeedRatings"
                        | "FocalLength"
                        | "FocalLengthIn35mmFilm"
                        | "WhiteBalance"
                        | "Flash"
                        | "PixelXDimension"
                        | "PixelYDimension"
                        | "ExifVersion"
                )
        }
        Some(NS_XMP) => matches!(local, "CreateDate" | "ModifyDate" | "MetadataDate"),
        _ => false,
    }
}

fn keep_xmp_property(uri: Option<&str>, local: &str, mode: XmpScrubMode) -> bool {
    if mode.preserve_gain_map && is_gain_map_ns(uri) {
        return true;
    }
    if mode.gain_map_only {
        return false;
    }
    if mode.strip_gps && is_xmp_gps_prop(uri, local) {
        return false;
    }
    if mode.strip_serial && is_xmp_serial_prop(uri, local) {
        return false;
    }
    if is_xmp_copyright_prop(uri, local) {
        return mode.keep_copyright;
    }
    if mode.strip_private {
        return is_xmp_public_prop(uri, local);
    }
    true
}

fn resolve_attr_ns<'a>(qname: &'a str, ns: &'a NsScope<'_>) -> (Option<&'a str>, &'a str) {
    match split_qname(qname) {
        Some((Some(pfx), local)) => (ns.get(pfx), local),
        Some((None, local)) => (None, local),
        None => (None, qname),
    }
}

fn record_qname_prefix<'a>(qname: &'a str, used: &mut std::collections::BTreeSet<&'a str>) {
    if let Some((Some(pfx), _)) = split_qname(qname) {
        used.insert(pfx);
    }
}

#[derive(Clone, Copy)]
enum NestedNs<'a> {
    Any,
    GainMap,
    Owner(Option<&'a str>),
}

fn is_xmp_sensitive(uri: Option<&str>, local: &str, mode: XmpScrubMode) -> bool {
    (mode.strip_gps && is_xmp_gps_prop(uri, local))
        || (mode.strip_serial && is_xmp_serial_prop(uri, local))
        || (!mode.keep_copyright && is_xmp_copyright_prop(uri, local))
}

fn keep_nested_node(
    uri: Option<&str>,
    local: &str,
    owner_ns: NestedNs<'_>,
    mode: XmpScrubMode,
) -> bool {
    if is_xmp_sensitive(uri, local, mode) {
        return false;
    }
    match owner_ns {
        NestedNs::Any => true,
        NestedNs::GainMap => is_gain_map_ns(uri),
        NestedNs::Owner(Some(own)) => {
            if uri != Some(own) {
                return false;
            }
            !(uri == Some(NS_EXIF) && matches!(local, "UserComment" | "MakerNote"))
        }
        NestedNs::Owner(None) => false,
    }
}

fn scrub_nested_subtree<'a>(
    elem: &'a XmlElem,
    parent_ns: &NsScope<'_>,
    owner_ns: NestedNs<'_>,
    mode: XmpScrubMode,
    removals: &mut Vec<Range<usize>>,
    parent_used: &mut std::collections::BTreeSet<&'a str>,
) {
    let ns = parent_ns.extend(elem);
    let has_local_xmlns = mode.strip_private
        && elem
            .attrs
            .iter()
            .any(|a| a.qname == "xmlns" || a.qname.starts_with("xmlns:"));
    let mut local_used = std::collections::BTreeSet::new();
    let used = if has_local_xmlns {
        &mut local_used
    } else {
        &mut *parent_used
    };

    if mode.strip_private {
        match split_qname(&elem.qname) {
            Some((Some(pfx), _)) => {
                used.insert(pfx);
            }
            Some((None, _)) => {
                used.insert("");
            }
            None => {}
        }
    }

    for a in &elem.attrs {
        if a.qname == "xmlns" || a.qname.starts_with("xmlns:") {
            continue;
        }
        let (uri, local) = resolve_attr_ns(&a.qname, &ns);
        if uri == Some(NS_RDF) && local == "about" {
            if mode.strip_private {
                if !a.value.is_empty() {
                    removals.push(a.value_range.clone());
                }
                record_qname_prefix(&a.qname, used);
            }
            continue;
        }
        if matches!(uri, Some(NS_RDF | NS_XML)) {
            if mode.strip_private {
                record_qname_prefix(&a.qname, used);
            }
            continue;
        }
        if keep_nested_node(uri, local, owner_ns, mode) {
            if mode.strip_private {
                record_qname_prefix(&a.qname, used);
            }
        } else {
            removals.push(a.remove_range.clone());
        }
    }

    for ch in &elem.children {
        let cns = ns.extend(ch);
        let (uri, local) = resolve_elem_ns(&ch.qname, &cns);
        if matches!(uri, Some(NS_RDF | NS_XML)) || keep_nested_node(uri, local, owner_ns, mode) {
            scrub_nested_subtree(ch, &ns, owner_ns, mode, removals, used);
        } else {
            removals.push(ch.full_range.clone());
        }
    }

    if has_local_xmlns {
        prune_unused_xmlns(elem, &local_used, removals);
        for a in &elem.attrs {
            if a.qname == "xmlns" {
                local_used.remove("");
            } else if let Some(pfx) = a.qname.strip_prefix("xmlns:") {
                local_used.remove(pfx);
            }
        }
        parent_used.extend(local_used);
    }
}

fn prune_unused_xmlns(
    elem: &XmlElem,
    used: &std::collections::BTreeSet<&str>,
    removals: &mut Vec<Range<usize>>,
) {
    for a in &elem.attrs {
        if a.qname == "xmlns" {
            if !used.contains("") {
                removals.push(a.remove_range.clone());
            }
        } else if let Some(pfx) = a.qname.strip_prefix("xmlns:")
            && !used.contains(pfx)
        {
            removals.push(a.remove_range.clone());
        }
    }
}

pub(crate) fn scrub_xmp_packet(
    bytes: &[u8],
    policy: crate::metadata::MetadataPolicy,
    preserve_gain_map: bool,
    budget: &ResourceBudget,
) -> ImgResult<Option<Vec<u8>>> {
    use crate::metadata::MetadataPolicy;

    budget.validate()?;
    if bytes.is_empty() {
        return Ok(None);
    }
    let len_u64 = bytes.len() as u64;
    budget.check_metadata_bytes(len_u64)?;
    if bytes.len() > MAX_XMP_BYTES {
        return Err(ImgError::budget_exceeded(
            BudgetKind::MetadataBytes,
            MAX_XMP_BYTES as u64,
            len_u64,
        ));
    }

    let mode = match policy {
        MetadataPolicy::KeepAll => {
            budget.check_alloc_bytes(len_u64)?;
            let mut out = Vec::new();
            out.try_reserve_exact(bytes.len()).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, len_u64)
            })?;
            out.extend_from_slice(bytes);
            return Ok(Some(out));
        }
        MetadataPolicy::StripAllExceptColor => {
            if !preserve_gain_map {
                return Ok(None);
            }
            XmpScrubMode {
                strip_gps: true,
                strip_serial: true,
                strip_private: true,
                keep_copyright: false,
                gain_map_only: true,
                preserve_gain_map: true,
            }
        }
        MetadataPolicy::WebSafe {
            strip_gps,
            strip_serial,
            strip_private_xmp,
            keep_copyright,
            ..
        } => XmpScrubMode {
            strip_gps,
            strip_serial,
            strip_private: strip_private_xmp,
            keep_copyright,
            gain_map_only: false,
            preserve_gain_map,
        },
    };

    budget.check_alloc_bytes(len_u64)?;
    let src = std::str::from_utf8(bytes).map_err(|e| {
        ImgError::malformed(
            format!("XMP is not valid UTF-8: {e}"),
            Some(e.valid_up_to() as u64),
        )
    })?;
    if let Some((idx, ch)) = src.char_indices().find(|&(_, c)| !is_xml_char(c)) {
        return Err(ImgError::malformed(
            format!("illegal XML 1.0 character U+{:04X}", ch as u32),
            Some(idx as u64),
        ));
    }

    let max_depth = budget.max_recursion_depth.min(MAX_XMP_DEPTH);
    let mut parser = XmlParser {
        src,
        bytes: src.as_bytes(),
        pos: if src.starts_with('\u{feff}') { 3 } else { 0 },
        max_depth,
        nodes: 0,
        entity_refs: 0,
        comments: mode.strip_private.then(Vec::new),
        retain_all_children: true,
    };
    let root = parser.parse_document()?;

    let base_ns = NsScope::root();
    let Some((rdf_elem, rdf_ns_map)) = find_rdf_root(&root, &base_ns) else {
        return Err(ImgError::malformed(
            "XMP packet missing rdf:RDF element",
            None,
        ));
    };
    let rdf_ns = NsScope::from_owned(&rdf_ns_map);
    let root_is_rdf = root.full_range == rdf_elem.full_range;

    let mut removals: Vec<Range<usize>> = Vec::new();
    let mut used_prefixes: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    let mut kept_descs: Vec<&XmlElem> = Vec::new();
    let mut kept_props = 0usize;

    if mode.strip_private {
        for qn in [&root.qname, &rdf_elem.qname] {
            match split_qname(qn) {
                Some((Some(pfx), _)) => {
                    used_prefixes.insert(pfx);
                }
                Some((None, _)) => {
                    used_prefixes.insert("");
                }
                None => {}
            }
        }
        if !root_is_rdf {
            for a in &root.attrs {
                if a.qname != "xmlns" && !a.qname.starts_with("xmlns:") {
                    removals.push(a.remove_range.clone());
                }
            }
            for ch in &root.children {
                if ch.full_range != rdf_elem.full_range {
                    removals.push(ch.full_range.clone());
                }
            }
        }
        for a in &rdf_elem.attrs {
            if a.qname != "xmlns" && !a.qname.starts_with("xmlns:") {
                let (uri, _) = resolve_attr_ns(&a.qname, &rdf_ns);
                if matches!(uri, Some(NS_RDF | NS_XML)) {
                    record_qname_prefix(&a.qname, &mut used_prefixes);
                } else {
                    removals.push(a.remove_range.clone());
                }
            }
        }
    } else {
        if !root_is_rdf {
            let root_ns = base_ns.extend(&root);
            for a in &root.attrs {
                if a.qname != "xmlns" && !a.qname.starts_with("xmlns:") {
                    let (uri, local) = resolve_attr_ns(&a.qname, &root_ns);
                    if !matches!(uri, Some(NS_RDF | NS_XML)) && is_xmp_sensitive(uri, local, mode) {
                        removals.push(a.remove_range.clone());
                    }
                }
            }
            for ch in &root.children {
                if ch.full_range != rdf_elem.full_range {
                    let cns = root_ns.extend(ch);
                    let (uri, local) = resolve_elem_ns(&ch.qname, &cns);
                    if !matches!(uri, Some(NS_RDF | NS_XML)) && is_xmp_sensitive(uri, local, mode) {
                        removals.push(ch.full_range.clone());
                    } else {
                        scrub_nested_subtree(
                            ch,
                            &root_ns,
                            NestedNs::Any,
                            mode,
                            &mut removals,
                            &mut used_prefixes,
                        );
                    }
                }
            }
        }
        for a in &rdf_elem.attrs {
            if a.qname != "xmlns" && !a.qname.starts_with("xmlns:") {
                let (uri, local) = resolve_attr_ns(&a.qname, &rdf_ns);
                if !matches!(uri, Some(NS_RDF | NS_XML)) && is_xmp_sensitive(uri, local, mode) {
                    removals.push(a.remove_range.clone());
                }
            }
        }
    }

    for child in &rdf_elem.children {
        let desc_ns = rdf_ns.extend(child);
        if !is_ns_elem(&child.qname, &desc_ns, NS_RDF, "Description") {
            if mode.strip_private {
                removals.push(child.full_range.clone());
            } else {
                scrub_nested_subtree(
                    child,
                    &rdf_ns,
                    NestedNs::Any,
                    mode,
                    &mut removals,
                    &mut used_prefixes,
                );
                kept_props += 1;
            }
            continue;
        }

        let mut desc_kept = 0usize;
        for a in &child.attrs {
            if a.qname == "xmlns" || a.qname.starts_with("xmlns:") {
                continue;
            }
            let (uri, local) = resolve_attr_ns(&a.qname, &desc_ns);
            if uri == Some(NS_RDF) && local == "about" {
                if mode.strip_private && !a.value.is_empty() {
                    removals.push(a.value_range.clone());
                }
                if mode.strip_private {
                    record_qname_prefix(&a.qname, &mut used_prefixes);
                }
                continue;
            }
            if matches!(uri, Some(NS_RDF | NS_XML)) {
                if mode.strip_private {
                    record_qname_prefix(&a.qname, &mut used_prefixes);
                }
                continue;
            }
            if keep_xmp_property(uri, local, mode) {
                desc_kept += 1;
                if mode.strip_private {
                    record_qname_prefix(&a.qname, &mut used_prefixes);
                }
            } else {
                removals.push(a.remove_range.clone());
            }
        }

        for prop in &child.children {
            let prop_ns = desc_ns.extend(prop);
            let (uri, local) = resolve_elem_ns(&prop.qname, &prop_ns);
            if keep_xmp_property(uri, local, mode) {
                desc_kept += 1;
                let owner_ns = if !mode.strip_private {
                    NestedNs::Any
                } else if mode.preserve_gain_map && is_gain_map_ns(uri) {
                    NestedNs::GainMap
                } else {
                    NestedNs::Owner(uri)
                };
                scrub_nested_subtree(
                    prop,
                    &desc_ns,
                    owner_ns,
                    mode,
                    &mut removals,
                    &mut used_prefixes,
                );
            } else {
                removals.push(prop.full_range.clone());
            }
        }

        if desc_kept > 0 {
            kept_props += desc_kept;
            if mode.strip_private {
                match split_qname(&child.qname) {
                    Some((Some(pfx), _)) => {
                        used_prefixes.insert(pfx);
                    }
                    Some((None, _)) => {
                        used_prefixes.insert("");
                    }
                    None => {}
                }
                kept_descs.push(child);
            }
        } else if mode.strip_private {
            removals.push(child.full_range.clone());
        }
    }

    if kept_props == 0 {
        return Ok(None);
    }

    if mode.strip_private {
        if !root_is_rdf {
            prune_unused_xmlns(&root, &used_prefixes, &mut removals);
        }
        prune_unused_xmlns(rdf_elem, &used_prefixes, &mut removals);
        for desc in kept_descs {
            prune_unused_xmlns(desc, &used_prefixes, &mut removals);
        }
        if let Some(comments) = parser.comments {
            removals.extend(comments);
        }
    }

    removals.sort_unstable_by_key(|r| (r.start, r.end));
    let mut merged: Vec<Range<usize>> = Vec::new();
    let mut removed_bytes = 0usize;
    for r in removals {
        if r.start >= r.end || r.end > src.len() {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && r.start <= last.end
        {
            if r.end > last.end {
                removed_bytes += r.end - last.end;
                last.end = r.end;
            }
        } else {
            removed_bytes += r.end - r.start;
            merged.push(r);
        }
    }

    let out_len = src.len() - removed_bytes;
    let out_u64 = out_len as u64;
    budget.check_alloc_bytes(out_u64)?;
    let mut out = Vec::new();
    out.try_reserve_exact(out_len).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, out_u64)
    })?;
    let mut cursor = 0usize;
    for r in merged {
        out.extend_from_slice(&bytes[cursor..r.start]);
        cursor = r.end;
    }
    out.extend_from_slice(&bytes[cursor..]);
    Ok(Some(out))
}

/// Snapshot of a single XMP property value recorded in an [`XmpMergeConflict`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum XmpFieldValue {
    /// Property is absent (or an empty list for mapped `rdf:Seq`/`rdf:Bag` fields).
    Absent,
    /// Scalar attribute or `rdf:Alt` (`x-default`) string value.
    Scalar(String),
    /// Ordered list of mapped `rdf:Seq` / `rdf:Bag` items.
    List(Vec<String>),
    /// Verbatim XML fragment(s) for an unmapped foreign element or multi-node property.
    RawXml(String),
}

/// Classification of a true 3-way same-field collision in [`merge_xmp_disjoint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum XmpConflictKind {
    /// Both `ours` and `theirs` modified a field present in `base` to different values.
    BothModified,
    /// Both `ours` and `theirs` added a field absent in `base` with different values.
    BothAdded,
    /// `ours` modified a field present in `base` while `theirs` removed it.
    OursModifiedTheirsDeleted,
    /// `ours` removed a field present in `base` while `theirs` modified it.
    OursDeletedTheirsModified,
}

/// Explicit diagnostic for a conflicting same-field edit in [`merge_xmp_disjoint`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XmpMergeConflict {
    /// Human-readable field label (e.g. `"xmp:Rating"`, `"crs:Exposure2012"`,
    /// or `"{uri}local"` / `"prefix:local"` for foreign properties).
    pub field: String,
    /// Resolved XML namespace URI (empty string when unnamespaced).
    pub namespace: String,
    /// XML local name (or `"*"` for non-`rdf:Description` children of `rdf:RDF`).
    pub local_name: String,
    /// Conflict classification.
    pub kind: XmpConflictKind,
    /// `true` when this property is outside [`XmpMetadata`] / [`CrsSettings`].
    pub is_foreign: bool,
    /// Value in `base` (retained in [`XmpMergeResult::document`] without clobbering).
    pub base: XmpFieldValue,
    /// Value in `ours`.
    pub ours: XmpFieldValue,
    /// Value in `theirs`.
    pub theirs: XmpFieldValue,
}

/// Outcome of [`merge_xmp_disjoint`].
///
/// All disjoint (and identically convergent) edits from `ours` and `theirs` are
/// applied to [`Self::document`]. For every conflicting field, [`Self::document`]
/// retains the `base` value so neither side silently clobbers the other; callers
/// must check [`Self::is_clean`] before persisting.
#[derive(Debug, Clone, PartialEq)]
pub struct XmpMergeResult {
    /// Merged XMP document with foreign namespaces preserved verbatim.
    pub document: XmpDocument,
    /// True same-field conflicts in deterministic order.
    pub conflicts: Vec<XmpMergeConflict>,
    /// Labels of fields cleanly updated from `ours` and/or `theirs` relative to `base`.
    pub merged_fields: Vec<String>,
}

impl XmpMergeResult {
    /// Returns `true` when zero conflicts were detected.
    #[inline]
    pub fn is_clean(&self) -> bool {
        self.conflicts.is_empty()
    }

    /// Returns `true` when one or more conflicts require caller resolution.
    #[inline]
    pub fn has_conflicts(&self) -> bool {
        !self.conflicts.is_empty()
    }
}

fn encoded_to_field_value(enc: &EncodedField) -> XmpFieldValue {
    match enc {
        EncodedField::Absent => XmpFieldValue::Absent,
        EncodedField::Scalar(s) => XmpFieldValue::Scalar(s.clone()),
        EncodedField::List(v) => XmpFieldValue::List(v.clone()),
    }
}

fn classify_conflict(
    base_present: bool,
    ours_present: bool,
    theirs_present: bool,
) -> XmpConflictKind {
    match (base_present, ours_present, theirs_present) {
        (false, _, _) => XmpConflictKind::BothAdded,
        (true, true, false) => XmpConflictKind::OursModifiedTheirsDeleted,
        (true, false, true) => XmpConflictKind::OursDeletedTheirsModified,
        (true, _, _) => XmpConflictKind::BothModified,
    }
}

fn copy_mapped_field(
    key: FieldKey,
    src_m: &XmpMetadata,
    src_c: &CrsSettings,
    dst_m: &mut XmpMetadata,
    dst_c: &mut CrsSettings,
) {
    match key {
        FieldKey::Rating => dst_m.rating = src_m.rating,
        FieldKey::Label => dst_m.label = src_m.label.clone(),
        FieldKey::CreateDate => dst_m.create_date = src_m.create_date.clone(),
        FieldKey::ModifyDate => dst_m.modify_date = src_m.modify_date.clone(),
        FieldKey::CreatorTool => dst_m.creator_tool = src_m.creator_tool.clone(),
        FieldKey::Title => dst_m.title = src_m.title.clone(),
        FieldKey::Description => dst_m.description = src_m.description.clone(),
        FieldKey::Rights => dst_m.rights = src_m.rights.clone(),
        FieldKey::Creators => dst_m.creators = src_m.creators.clone(),
        FieldKey::Keywords => dst_m.keywords = src_m.keywords.clone(),
        FieldKey::HierarchicalKeywords => {
            dst_m.hierarchical_keywords = src_m.hierarchical_keywords.clone();
        }
        FieldKey::Marked => dst_m.marked = src_m.marked,
        FieldKey::Urgency => dst_m.urgency = src_m.urgency,
        FieldKey::Headline => dst_m.headline = src_m.headline.clone(),
        FieldKey::Credit => dst_m.credit = src_m.credit.clone(),
        FieldKey::Source => dst_m.source = src_m.source.clone(),
        FieldKey::City => dst_m.city = src_m.city.clone(),
        FieldKey::State => dst_m.state = src_m.state.clone(),
        FieldKey::Country => dst_m.country = src_m.country.clone(),
        FieldKey::Location => dst_m.location = src_m.location.clone(),
        FieldKey::CountryCode => dst_m.country_code = src_m.country_code.clone(),
        FieldKey::IntellectualGenre => dst_m.intellectual_genre = src_m.intellectual_genre.clone(),
        FieldKey::Orientation => dst_m.orientation = src_m.orientation,
        FieldKey::DateTimeOriginal => dst_m.date_time_original = src_m.date_time_original.clone(),
        FieldKey::CrsWhiteBalance => dst_c.white_balance = src_c.white_balance.clone(),
        FieldKey::CrsTemperature => dst_c.temperature = src_c.temperature,
        FieldKey::CrsTint => dst_c.tint = src_c.tint,
        FieldKey::CrsExposure2012 => dst_c.exposure_2012 = src_c.exposure_2012,
        FieldKey::CrsContrast2012 => dst_c.contrast_2012 = src_c.contrast_2012,
        FieldKey::CrsHighlights2012 => dst_c.highlights_2012 = src_c.highlights_2012,
        FieldKey::CrsShadows2012 => dst_c.shadows_2012 = src_c.shadows_2012,
        FieldKey::CrsWhites2012 => dst_c.whites_2012 = src_c.whites_2012,
        FieldKey::CrsBlacks2012 => dst_c.blacks_2012 = src_c.blacks_2012,
        FieldKey::CrsClarity2012 => dst_c.clarity_2012 = src_c.clarity_2012,
        FieldKey::CrsVibrance => dst_c.vibrance = src_c.vibrance,
        FieldKey::CrsSaturation => dst_c.saturation = src_c.saturation,
        FieldKey::CrsLuminanceSmoothing => dst_c.luminance_smoothing = src_c.luminance_smoothing,
        FieldKey::CrsLuminanceNrDetail => {
            dst_c.luminance_noise_reduction_detail = src_c.luminance_noise_reduction_detail;
        }
        FieldKey::CrsColorNr => dst_c.color_noise_reduction = src_c.color_noise_reduction,
        FieldKey::CrsAutoLateralCa => dst_c.auto_lateral_ca = src_c.auto_lateral_ca,
        FieldKey::CrsDefringePurple => {
            dst_c.defringe_purple_amount = src_c.defringe_purple_amount;
        }
        FieldKey::CrsHasCrop => dst_c.has_crop = src_c.has_crop,
        FieldKey::CrsCropTop => dst_c.crop_top = src_c.crop_top,
        FieldKey::CrsCropLeft => dst_c.crop_left = src_c.crop_left,
        FieldKey::CrsCropBottom => dst_c.crop_bottom = src_c.crop_bottom,
        FieldKey::CrsCropRight => dst_c.crop_right = src_c.crop_right,
        FieldKey::CrsCropAngle => dst_c.crop_angle = src_c.crop_angle,
        FieldKey::CrsHasSettings => dst_c.has_settings = src_c.has_settings,
        FieldKey::CrsToneCurvePv2012 => dst_c.tone_curve_pv2012 = src_c.tone_curve_pv2012.clone(),
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ForeignKey {
    ns: String,
    local: String,
}

enum ForeignKind<'a> {
    Attr { value: &'a str },
    Elem { src: &'a str, elem: &'a XmlElem },
}

struct ForeignItem<'a> {
    qname: &'a str,
    /// Verbatim XML slice (`qname="val"` for attrs, `<tag ...>...</tag>` for elems).
    raw: &'a str,
    remove_range: Range<usize>,
    /// Inherited `prefix -> uri` bindings referenced by this item (not declared
    /// locally within it; excludes `"xml"`). `""` represents default `xmlns`.
    required_ns: BTreeMap<String, String>,
    kind: ForeignKind<'a>,
}

struct ForeignSnapshot<'a> {
    props: BTreeMap<ForeignKey, Vec<ForeignItem<'a>>>,
    extra_rdf_children: Vec<ForeignItem<'a>>,
    primary_desc: Option<AnchorElem>,
    primary_attr_qnames: BTreeSet<String>,
    rdf_anchor: Option<AnchorElem>,
    rdf_prefix: String,
}

impl ForeignSnapshot<'_> {
    fn empty() -> Self {
        Self {
            props: BTreeMap::new(),
            extra_rdf_children: Vec::new(),
            primary_desc: None,
            primary_attr_qnames: BTreeSet::new(),
            rdf_anchor: None,
            rdf_prefix: "rdf".to_owned(),
        }
    }
}

fn parse_full_xml_root(src: &str, budget: &ResourceBudget) -> ImgResult<XmlElem> {
    let max_depth = budget.max_recursion_depth.min(MAX_XMP_DEPTH);
    let mut parser = XmlParser {
        src,
        bytes: src.as_bytes(),
        pos: if src.starts_with('\u{feff}') { 3 } else { 0 },
        max_depth,
        nodes: 0,
        entity_refs: 0,
        comments: None,
        retain_all_children: true,
    };
    parser.parse_document()
}

fn collect_required_ns<'a>(
    elem: &'a XmlElem,
    outer_ns: &NsScope<'_>,
    locally_declared: &BTreeSet<&'a str>,
    required: &mut BTreeMap<String, String>,
) {
    let mut added_local: Option<BTreeSet<&'a str>> = None;
    for a in &elem.attrs {
        if let Some(pfx) = a.qname.strip_prefix("xmlns:") {
            if !pfx.is_empty() {
                added_local
                    .get_or_insert_with(|| locally_declared.clone())
                    .insert(pfx);
            }
        } else if a.qname == "xmlns" {
            added_local
                .get_or_insert_with(|| locally_declared.clone())
                .insert("");
        }
    }
    let declared = added_local.as_ref().unwrap_or(locally_declared);

    if let Some((pfx_opt, _)) = split_qname(&elem.qname) {
        let pfx = pfx_opt.unwrap_or("");
        if pfx != "xml" && !declared.contains(pfx) {
            if let Some(uri) = outer_ns.get(pfx) {
                required
                    .entry(pfx.to_owned())
                    .or_insert_with(|| uri.to_owned());
            } else if pfx.is_empty() {
                // Record empty default namespace so an unprefixed element does
                // not silently inherit a non-empty default `xmlns` from `base`.
                required.entry(String::new()).or_default();
            }
        }
    }
    for a in &elem.attrs {
        if a.qname == "xmlns" || a.qname.starts_with("xmlns:") {
            continue;
        }
        if let Some((Some(pfx), _)) = split_qname(&a.qname)
            && pfx != "xml"
            && !declared.contains(pfx)
            && let Some(uri) = outer_ns.get(pfx)
        {
            required
                .entry(pfx.to_owned())
                .or_insert_with(|| uri.to_owned());
        }
    }
    for ch in &elem.children {
        collect_required_ns(ch, outer_ns, declared, required);
    }
}

fn foreign_key_for(qname: &str, uri: Option<&str>, local: &str) -> ForeignKey {
    match uri {
        Some(u) if !u.is_empty() => ForeignKey {
            ns: u.to_owned(),
            local: local.to_owned(),
        },
        _ => ForeignKey {
            ns: String::new(),
            local: qname.to_owned(),
        },
    }
}

fn extract_foreign_snapshot<'a>(src: &'a str, root: &'a XmlElem) -> ImgResult<ForeignSnapshot<'a>> {
    let base_ns = NsScope::root();
    let Some((rdf_elem, rdf_ns_map)) = find_rdf_root(root, &base_ns) else {
        return Err(ImgError::malformed(
            "XMP packet missing rdf:RDF element",
            None,
        ));
    };
    let rdf_prefix = split_qname(&rdf_elem.qname)
        .and_then(|(p, _)| p)
        .unwrap_or("rdf")
        .to_owned();
    let rdf_anchor = make_anchor(rdf_elem, rdf_ns_map);
    let rdf_ns = NsScope::from_owned(&rdf_anchor.ns_in_scope);
    let rdf_floor = rdf_elem
        .inner_range
        .as_ref()
        .map_or(rdf_elem.full_range.start, |r| r.start);

    let mut snap = ForeignSnapshot {
        props: BTreeMap::new(),
        extra_rdf_children: Vec::new(),
        primary_desc: None,
        primary_attr_qnames: BTreeSet::new(),
        rdf_anchor: Some(rdf_anchor.clone()),
        rdf_prefix,
    };
    let empty_declared = BTreeSet::new();
    let mut prev_rdf_end = rdf_floor;

    for child in &rdf_elem.children {
        let desc_ns = rdf_ns.extend(child);
        if !is_ns_elem(&child.qname, &desc_ns, NS_RDF, "Description") {
            let mut required_ns = BTreeMap::new();
            collect_required_ns(child, &rdf_ns, &empty_declared, &mut required_ns);
            snap.extra_rdf_children.push(ForeignItem {
                qname: &child.qname,
                raw: &src[child.full_range.clone()],
                remove_range: element_remove_range(src, &child.full_range, prev_rdf_end),
                required_ns,
                kind: ForeignKind::Elem { src, elem: child },
            });
            prev_rdf_end = child.full_range.end;
            continue;
        }
        prev_rdf_end = child.full_range.end;

        if snap.primary_desc.is_none() {
            snap.primary_desc = Some(make_anchor(child, desc_ns.to_owned_map()));
            for a in &child.attrs {
                snap.primary_attr_qnames.insert(a.qname.clone());
            }
        }

        for a in &child.attrs {
            if a.qname == "xmlns" || a.qname.starts_with("xmlns:") {
                continue;
            }
            let (uri, local) = resolve_attr_ns(&a.qname, &desc_ns);
            if uri == Some(NS_RDF) && local == "about" {
                continue;
            }
            if uri
                .and_then(|u| FieldKey::from_ns_local(u, local))
                .is_some()
            {
                continue;
            }
            let mut required_ns = BTreeMap::new();
            if let Some((Some(pfx), _)) = split_qname(&a.qname)
                && pfx != "xml"
                && let Some(u) = desc_ns.get(pfx)
            {
                required_ns.insert(pfx.to_owned(), u.to_owned());
            }
            let raw = src[a.remove_range.clone()].trim_start_matches([' ', '\t', '\r', '\n']);
            let key = foreign_key_for(&a.qname, uri, local);
            snap.props.entry(key).or_default().push(ForeignItem {
                qname: &a.qname,
                raw,
                remove_range: a.remove_range.clone(),
                required_ns,
                kind: ForeignKind::Attr { value: &a.value },
            });
        }

        let mut prev_end = child
            .inner_range
            .as_ref()
            .map_or(child.full_range.start, |r| r.start);
        for prop in &child.children {
            let pns = desc_ns.extend(prop);
            let (uri, local) = resolve_elem_ns(&prop.qname, &pns);
            if uri
                .and_then(|u| FieldKey::from_ns_local(u, local))
                .is_some()
            {
                prev_end = prop.full_range.end;
                continue;
            }
            let mut required_ns = BTreeMap::new();
            collect_required_ns(prop, &desc_ns, &empty_declared, &mut required_ns);
            let key = foreign_key_for(&prop.qname, uri, local);
            snap.props.entry(key).or_default().push(ForeignItem {
                qname: &prop.qname,
                raw: &src[prop.full_range.clone()],
                remove_range: element_remove_range(src, &prop.full_range, prev_end),
                required_ns,
                kind: ForeignKind::Elem { src, elem: prop },
            });
            prev_end = prop.full_range.end;
        }
    }

    Ok(snap)
}

fn xml_elems_ns_eq(
    a_src: &str,
    a: &XmlElem,
    a_parent_ns: &NsScope<'_>,
    b_src: &str,
    b: &XmlElem,
    b_parent_ns: &NsScope<'_>,
) -> bool {
    let a_ns = a_parent_ns.extend(a);
    let b_ns = b_parent_ns.extend(b);
    let (au, al) = resolve_elem_ns(&a.qname, &a_ns);
    let (bu, bl) = resolve_elem_ns(&b.qname, &b_ns);
    if foreign_key_for(&a.qname, au, al) != foreign_key_for(&b.qname, bu, bl) {
        return false;
    }

    let collect_attrs = |elem: &XmlElem, ns: &NsScope<'_>| {
        let mut out: Vec<(ForeignKey, String)> = Vec::new();
        for attr in &elem.attrs {
            if attr.qname == "xmlns" || attr.qname.starts_with("xmlns:") {
                continue;
            }
            let (u, l) = resolve_attr_ns(&attr.qname, ns);
            out.push((foreign_key_for(&attr.qname, u, l), attr.value.clone()));
        }
        out.sort();
        out
    };
    if collect_attrs(a, &a_ns) != collect_attrs(b, &b_ns) {
        return false;
    }
    if a.children.len() != b.children.len() {
        return false;
    }
    match (&a.inner_range, &b.inner_range) {
        (None, None) => true,
        (None, Some(r)) => r.is_empty(),
        (Some(r), None) => r.is_empty(),
        (Some(ar), Some(br)) => {
            let mut ac = ar.start;
            let mut bc = br.start;
            for (ach, bch) in a.children.iter().zip(b.children.iter()) {
                if a_src[ac..ach.full_range.start] != b_src[bc..bch.full_range.start] {
                    return false;
                }
                if !xml_elems_ns_eq(a_src, ach, &a_ns, b_src, bch, &b_ns) {
                    return false;
                }
                ac = ach.full_range.end;
                bc = bch.full_range.end;
            }
            a_src[ac..ar.end] == b_src[bc..br.end]
        }
    }
}

fn foreign_item_eq(a: &ForeignItem<'_>, b: &ForeignItem<'_>) -> bool {
    match (&a.kind, &b.kind) {
        (ForeignKind::Attr { value: av }, ForeignKind::Attr { value: bv }) => av == bv,
        (
            ForeignKind::Elem {
                src: a_src,
                elem: ae,
            },
            ForeignKind::Elem {
                src: b_src,
                elem: be,
            },
        ) => {
            if a.raw == b.raw && a.required_ns == b.required_ns {
                return true;
            }
            let xml_root = NsScope::root();
            let a_root = NsScope {
                parent: Some(&xml_root),
                base: Some(&a.required_ns),
                local: BTreeMap::new(),
            };
            let b_root = NsScope {
                parent: Some(&xml_root),
                base: Some(&b.required_ns),
                local: BTreeMap::new(),
            };
            xml_elems_ns_eq(a_src, ae, &a_root, b_src, be, &b_root)
        }
        _ => false,
    }
}

fn foreign_list_eq(a: &[ForeignItem<'_>], b: &[ForeignItem<'_>]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| foreign_item_eq(x, y))
}

fn foreign_list_to_value(items: &[ForeignItem<'_>]) -> XmpFieldValue {
    match items {
        [] => XmpFieldValue::Absent,
        [single] => match single.kind {
            ForeignKind::Attr { value } => XmpFieldValue::Scalar(value.to_owned()),
            ForeignKind::Elem { .. } => XmpFieldValue::RawXml(single.raw.to_owned()),
        },
        many => {
            let mut joined = String::new();
            for (i, item) in many.iter().enumerate() {
                if i > 0 {
                    joined.push('\n');
                }
                joined.push_str(item.raw);
            }
            XmpFieldValue::RawXml(joined)
        }
    }
}

fn write_xmlns_decl(pfx: &str, uri: &str, out: &mut String) {
    if pfx.is_empty() {
        out.push_str(" xmlns=\"");
    } else {
        let _ = write!(out, " xmlns:{pfx}=\"");
    }
    escape_xml_attr(uri, b'"', out);
    out.push('"');
}

fn xmlns_decl_len(pfx: &str, uri: &str) -> u64 {
    let fixed = if pfx.is_empty() { 9 } else { 10 + pfx.len() };
    (fixed as u64).saturating_add(escaped_xml_attr_len(uri, b'"'))
}

fn render_scoped_description(
    item: &ForeignItem<'_>,
    rdf_anchor: &AnchorElem,
    rdf_prefix: &str,
    out: &mut String,
) {
    let rdf_ok = item.required_ns.get(rdf_prefix).is_none_or(|u| u == NS_RDF)
        && rdf_anchor
            .ns_in_scope
            .get(rdf_prefix)
            .is_some_and(|u| u == NS_RDF);
    let (rp, need_rdf_decl) = if rdf_ok {
        (rdf_prefix.to_owned(), false)
    } else {
        let mut idx = 1u32;
        loop {
            let cand = format!("rdf{idx}");
            if !item.required_ns.contains_key(&cand) {
                break (cand, true);
            }
            idx = idx.saturating_add(1);
        }
    };

    let _ = write!(out, "\n  <{rp}:Description {rp}:about=\"\"");
    if need_rdf_decl {
        write_xmlns_decl(&rp, NS_RDF, out);
    }
    for (pfx, uri) in &item.required_ns {
        let inherited = rdf_anchor.ns_in_scope.get(pfx).map(String::as_str);
        if pfx.is_empty() {
            if inherited.unwrap_or("") != uri.as_str() {
                write_xmlns_decl("", uri, out);
            }
        } else if inherited != Some(uri.as_str()) {
            write_xmlns_decl(pfx, uri, out);
        }
    }
    match item.kind {
        ForeignKind::Attr { .. } => {
            out.push(' ');
            out.push_str(item.raw);
            out.push_str("/>");
        }
        ForeignKind::Elem { .. } => {
            out.push_str(">\n   ");
            out.push_str(item.raw);
            let _ = write!(out, "\n  </{rp}:Description>");
        }
    }
}

fn render_extra_rdf_child(item: &ForeignItem<'_>, rdf_anchor: &AnchorElem, out: &mut String) {
    let ForeignKind::Elem { src, elem } = item.kind else {
        return;
    };
    let mut missing = Vec::new();
    for (pfx, uri) in &item.required_ns {
        let inherited = rdf_anchor.ns_in_scope.get(pfx).map(String::as_str);
        let differs = if pfx.is_empty() {
            inherited.unwrap_or("") != uri.as_str()
        } else {
            inherited != Some(uri.as_str())
        };
        if differs {
            missing.push((pfx.as_str(), uri.as_str()));
        }
    }
    out.push_str("\n  ");
    if missing.is_empty() {
        out.push_str(item.raw);
    } else {
        out.push_str(&src[elem.full_range.start..elem.attr_insert_pos]);
        for (pfx, uri) in missing {
            write_xmlns_decl(pfx, uri, out);
        }
        out.push_str(&src[elem.attr_insert_pos..elem.full_range.end]);
    }
}

fn splice_foreign_edits(
    base_src: &str,
    base_snap: &ForeignSnapshot<'_>,
    removals: &[Range<usize>],
    removed_primary_attrs: &BTreeSet<&str>,
    insertions: &[&ForeignItem<'_>],
    extra_insertions: &[&ForeignItem<'_>],
    budget: &ResourceBudget,
) -> ImgResult<String> {
    let Some(ref rdf_anchor) = base_snap.rdf_anchor else {
        return Err(ImgError::malformed(
            "XMP packet missing rdf:RDF element",
            None,
        ));
    };

    let mut edits: Vec<Edit> = Vec::new();
    let mut next_order = 0usize;
    let mut push_edit = |range: Range<usize>, replacement: String| {
        edits.push(Edit {
            range,
            order: next_order,
            replacement,
        });
        next_order += 1;
    };
    for r in removals {
        push_edit(r.clone(), String::new());
    }

    let mut added_bytes = 0u64;
    let mut primary_ns = base_snap
        .primary_desc
        .as_ref()
        .map_or_else(BTreeMap::new, |d| d.ns_in_scope.clone());
    let expand_attr_key = |qname: &str, ns: &BTreeMap<String, String>| -> ForeignKey {
        match split_qname(qname) {
            Some((Some("xml"), local)) => foreign_key_for(qname, Some(NS_XML), local),
            Some((Some(pfx), local)) => {
                foreign_key_for(qname, ns.get(pfx).map(String::as_str), local)
            }
            _ => foreign_key_for(qname, None, qname),
        }
    };
    let mut used_primary_attrs = base_snap.primary_attr_qnames.clone();
    for q in removed_primary_attrs {
        used_primary_attrs.remove(*q);
    }
    let mut used_primary_attr_keys: BTreeSet<ForeignKey> = used_primary_attrs
        .iter()
        .map(|q| expand_attr_key(q, &primary_ns))
        .collect();
    let mut added_ns: Vec<(String, String)> = Vec::new();
    let mut new_attrs = String::new();
    let mut new_children = String::new();
    let mut sibling_blocks = String::new();

    for item in insertions {
        let mut est = (item.raw.len() as u64).saturating_add(128);
        for (pfx, uri) in &item.required_ns {
            est = est.saturating_add(xmlns_decl_len(pfx, uri));
        }
        added_bytes = added_bytes.saturating_add(est);
        check_xmp_output_bytes(budget, added_bytes)?;

        let mut fits_primary = base_snap.primary_desc.is_some();
        if fits_primary {
            for (pfx, uri) in &item.required_ns {
                if pfx.is_empty() {
                    // Never change the primary Description's default namespace,
                    // which could rebind existing unprefixed sibling elements.
                    if primary_ns.get("").map_or("", String::as_str) != uri.as_str() {
                        fits_primary = false;
                        break;
                    }
                } else if let Some(existing) = primary_ns.get(pfx)
                    && existing != uri
                {
                    fits_primary = false;
                    break;
                }
            }
            if matches!(item.kind, ForeignKind::Attr { .. }) {
                let expanded = expand_attr_key(item.qname, &item.required_ns);
                if used_primary_attrs.contains(item.qname)
                    || used_primary_attr_keys.contains(&expanded)
                {
                    fits_primary = false;
                }
            }
        }

        if fits_primary {
            for (pfx, uri) in &item.required_ns {
                if !pfx.is_empty() && !primary_ns.contains_key(pfx) {
                    primary_ns.insert(pfx.clone(), uri.clone());
                    added_ns.push((pfx.clone(), uri.clone()));
                }
            }
            match item.kind {
                ForeignKind::Attr { .. } => {
                    used_primary_attrs.insert(item.qname.to_owned());
                    used_primary_attr_keys.insert(expand_attr_key(item.qname, &item.required_ns));
                    new_attrs.push_str("\n   ");
                    new_attrs.push_str(item.raw);
                }
                ForeignKind::Elem { .. } => {
                    new_children.push_str("\n   ");
                    new_children.push_str(item.raw);
                }
            }
        } else {
            render_scoped_description(item, rdf_anchor, &base_snap.rdf_prefix, &mut sibling_blocks);
        }
    }

    for item in extra_insertions {
        let mut est = (item.raw.len() as u64).saturating_add(16);
        for (pfx, uri) in &item.required_ns {
            est = est.saturating_add(xmlns_decl_len(pfx, uri));
        }
        added_bytes = added_bytes.saturating_add(est);
        check_xmp_output_bytes(budget, added_bytes)?;
        render_extra_rdf_child(item, rdf_anchor, &mut sibling_blocks);
    }

    if let Some(ref desc) = base_snap.primary_desc {
        let mut attr_blob = String::new();
        for (p, uri) in added_ns {
            attr_blob.push_str("\n   ");
            write_xmlns_decl(&p, &uri, &mut attr_blob);
        }
        attr_blob.push_str(&new_attrs);
        if !attr_blob.is_empty() || !new_children.is_empty() {
            if let Some(ref sc) = desc.self_close_range {
                let mut repl = attr_blob;
                if new_children.is_empty() {
                    repl.push_str("/>");
                } else {
                    repl.push('>');
                    repl.push_str(&new_children);
                    let _ = write!(repl, "\n  </{}>", desc.qname);
                }
                push_edit(sc.clone(), repl);
            } else {
                if !attr_blob.is_empty() {
                    push_edit(desc.attr_insert_pos..desc.attr_insert_pos, attr_blob);
                }
                if !new_children.is_empty()
                    && let Some(close_pos) = desc.close_tag_start
                {
                    new_children.push('\n');
                    push_edit(close_pos..close_pos, new_children);
                }
            }
        }
    }

    if !sibling_blocks.is_empty() {
        if let Some(ref sc) = rdf_anchor.self_close_range {
            push_edit(
                sc.clone(),
                format!(">{sibling_blocks}\n </{}>", rdf_anchor.qname),
            );
        } else if let Some(close_pos) = rdf_anchor.close_tag_start {
            sibling_blocks.push('\n');
            push_edit(close_pos..close_pos, sibling_blocks);
        }
    }

    edits.sort_by_key(|e| (e.range.start, e.range.end, e.order));
    let mut removed = 0u64;
    let mut inserted = 0u64;
    for edit in &edits {
        removed = removed.saturating_add((edit.range.end - edit.range.start) as u64);
        inserted = inserted.saturating_add(edit.replacement.len() as u64);
    }
    let final_len = (base_src.len() as u64)
        .saturating_sub(removed)
        .saturating_add(inserted);
    check_xmp_output_bytes(budget, final_len)?;
    let final_usize = usize::try_from(final_len)
        .map_err(|_| ImgError::overflow("xmp_merge_out_len", Some(final_len), None))?;
    let mut out = String::new();
    out.try_reserve_exact(final_usize).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, final_len)
    })?;
    let mut cursor = 0usize;
    for edit in edits {
        if edit.range.start < cursor || edit.range.end > base_src.len() {
            return Err(ImgError::malformed(
                "overlapping XMP foreign-property splice ranges",
                Some(edit.range.start as u64),
            ));
        }
        out.push_str(&base_src[cursor..edit.range.start]);
        out.push_str(&edit.replacement);
        cursor = edit.range.end;
    }
    out.push_str(&base_src[cursor..]);
    Ok(out)
}

/// Perform a deterministic 3-way disjoint merge of `(base, ours, theirs)` XMP
/// documents under `budget`.
///
/// - **Mapped fields** (all [`XmpMetadata`] and [`CrsSettings`] fields,
///   including `xmp:Rating`, `xmp:Label`, `dc:*`, `lr:hierarchicalSubject`,
///   `photoshop:*`, `Iptc4xmpCore:*`, and `crs:*`) merge automatically when
///   only one side changed or both sides converged to the same encoded value.
///   (`rdf:Alt` fields compare their mapped `x-default` value while preserving
///   `base`'s sibling language entries on update.)
/// - **Foreign (unmapped) properties** are keyed by resolved
///   `(namespace_uri, local_name)` across all `rdf:Description` elements so
///   prefix aliases of the same namespace are compared as the same property.
///   Untouched and winning foreign attributes/subtrees are preserved
///   byte-for-byte verbatim; when two sides bind the same prefix to different
///   URIs (or use a different default `xmlns`), the spliced property is placed
///   in a scoped sibling `<rdf:Description>` inside `rdf:RDF` without rewriting
///   prefixes.
/// - **Conflicts:** When both `ours` and `theirs` diverge from `base` on the
///   same field (and from each other), `base`'s value is kept in
///   [`XmpMergeResult::document`] and an explicit [`XmpMergeConflict`] is
///   recorded so neither side is silently clobbered.
pub fn merge_xmp_disjoint(
    base: &XmpDocument,
    ours: &XmpDocument,
    theirs: &XmpDocument,
    budget: &ResourceBudget,
) -> ImgResult<XmpMergeResult> {
    budget.validate()?;
    base.metadata.validate()?;
    base.crs.validate()?;
    ours.metadata.validate()?;
    ours.crs.validate()?;
    theirs.metadata.validate()?;
    theirs.crs.validate()?;

    let src_len = |d: &XmpDocument| {
        d.original
            .as_ref()
            .map_or(0u64, |o| o.source.len() as u64)
            .saturating_add(raw_field_bytes(&d.metadata, &d.crs))
    };
    let combined = src_len(base)
        .saturating_add(src_len(ours))
        .saturating_add(src_len(theirs));
    budget.check_alloc_bytes(combined)?;

    let mut merged_meta = base.metadata.clone();
    let mut merged_crs = base.crs.clone();
    let mut conflicts = Vec::new();
    let mut merged_fields = Vec::new();

    for &key in ALL_FIELDS {
        let b = encode_field(key, &base.metadata, &base.crs);
        let o = encode_field(key, &ours.metadata, &ours.crs);
        let t = encode_field(key, &theirs.metadata, &theirs.crs);
        if o == b && t == b {
            continue;
        }
        let (ns, pref, local, _) = key.spec();
        let label = format!("{pref}:{local}");
        if t == b || o == t {
            copy_mapped_field(
                key,
                &ours.metadata,
                &ours.crs,
                &mut merged_meta,
                &mut merged_crs,
            );
            merged_fields.push(label);
        } else if o == b {
            copy_mapped_field(
                key,
                &theirs.metadata,
                &theirs.crs,
                &mut merged_meta,
                &mut merged_crs,
            );
            merged_fields.push(label);
        } else {
            let kind = classify_conflict(
                b != EncodedField::Absent,
                o != EncodedField::Absent,
                t != EncodedField::Absent,
            );
            conflicts.push(XmpMergeConflict {
                field: label,
                namespace: ns.to_owned(),
                local_name: local.to_owned(),
                kind,
                is_foreign: false,
                base: encoded_to_field_value(&b),
                ours: encoded_to_field_value(&o),
                theirs: encoded_to_field_value(&t),
            });
        }
    }

    let base_src_opt = base.original.as_ref().map(|o| o.source.as_str());
    let ours_src_opt = ours.original.as_ref().map(|o| o.source.as_str());
    let theirs_src_opt = theirs.original.as_ref().map(|o| o.source.as_str());

    let any_foreign_diff_possible = base_src_opt != ours_src_opt || base_src_opt != theirs_src_opt;
    let mut document = if !any_foreign_diff_possible {
        base.clone()
    } else {
        let base_root = base_src_opt
            .map(|s| parse_full_xml_root(s, budget))
            .transpose()?;
        let ours_root = ours_src_opt
            .map(|s| parse_full_xml_root(s, budget))
            .transpose()?;
        let theirs_root = theirs_src_opt
            .map(|s| parse_full_xml_root(s, budget))
            .transpose()?;

        let base_snap = match (base_src_opt, base_root.as_ref()) {
            (Some(s), Some(r)) => extract_foreign_snapshot(s, r)?,
            _ => ForeignSnapshot::empty(),
        };
        let ours_snap = match (ours_src_opt, ours_root.as_ref()) {
            (Some(s), Some(r)) => extract_foreign_snapshot(s, r)?,
            _ => ForeignSnapshot::empty(),
        };
        let theirs_snap = match (theirs_src_opt, theirs_root.as_ref()) {
            (Some(s), Some(r)) => extract_foreign_snapshot(s, r)?,
            _ => ForeignSnapshot::empty(),
        };

        let mut all_keys: BTreeSet<&ForeignKey> = BTreeSet::new();
        all_keys.extend(base_snap.props.keys());
        all_keys.extend(ours_snap.props.keys());
        all_keys.extend(theirs_snap.props.keys());

        let mut removals: Vec<Range<usize>> = Vec::new();
        let mut removed_primary_attrs: BTreeSet<&str> = BTreeSet::new();
        let mut insertions: Vec<&ForeignItem<'_>> = Vec::new();
        let mut extra_insertions: Vec<&ForeignItem<'_>> = Vec::new();
        let primary_attr_end = base_snap
            .primary_desc
            .as_ref()
            .map_or(0usize, |d| d.attr_insert_pos);

        fn record_base_removals<'a>(
            items: &[ForeignItem<'a>],
            primary_attr_end: usize,
            rems: &mut Vec<Range<usize>>,
            rem_attrs: &mut BTreeSet<&'a str>,
        ) {
            for it in items {
                rems.push(it.remove_range.clone());
                if matches!(it.kind, ForeignKind::Attr { .. })
                    && it.remove_range.end <= primary_attr_end
                {
                    rem_attrs.insert(it.qname);
                }
            }
        }

        for key in all_keys {
            let b = base_snap.props.get(key).map_or(&[][..], Vec::as_slice);
            let o = ours_snap.props.get(key).map_or(&[][..], Vec::as_slice);
            let t = theirs_snap.props.get(key).map_or(&[][..], Vec::as_slice);
            let o_eq_b = foreign_list_eq(o, b);
            let t_eq_b = foreign_list_eq(t, b);
            if o_eq_b && t_eq_b {
                continue;
            }
            let label = b
                .first()
                .or_else(|| o.first())
                .or_else(|| t.first())
                .map_or_else(|| key.local.clone(), |it| it.qname.to_owned());
            if t_eq_b || foreign_list_eq(o, t) {
                record_base_removals(
                    b,
                    primary_attr_end,
                    &mut removals,
                    &mut removed_primary_attrs,
                );
                insertions.extend(o.iter());
                merged_fields.push(label);
            } else if o_eq_b {
                record_base_removals(
                    b,
                    primary_attr_end,
                    &mut removals,
                    &mut removed_primary_attrs,
                );
                insertions.extend(t.iter());
                merged_fields.push(label);
            } else {
                conflicts.push(XmpMergeConflict {
                    field: label,
                    namespace: key.ns.clone(),
                    local_name: key.local.clone(),
                    kind: classify_conflict(!b.is_empty(), !o.is_empty(), !t.is_empty()),
                    is_foreign: true,
                    base: foreign_list_to_value(b),
                    ours: foreign_list_to_value(o),
                    theirs: foreign_list_to_value(t),
                });
            }
        }

        // 3-way merge any non-`rdf:Description` direct children of `rdf:RDF`.
        let eb = base_snap.extra_rdf_children.as_slice();
        let eo = ours_snap.extra_rdf_children.as_slice();
        let et = theirs_snap.extra_rdf_children.as_slice();
        let eo_eq_eb = foreign_list_eq(eo, eb);
        let et_eq_eb = foreign_list_eq(et, eb);
        if !(eo_eq_eb && et_eq_eb) {
            if et_eq_eb || foreign_list_eq(eo, et) {
                for it in eb {
                    removals.push(it.remove_range.clone());
                }
                extra_insertions.extend(eo.iter());
                merged_fields.push("rdf:RDF/*".to_owned());
            } else if eo_eq_eb {
                for it in eb {
                    removals.push(it.remove_range.clone());
                }
                extra_insertions.extend(et.iter());
                merged_fields.push("rdf:RDF/*".to_owned());
            } else {
                conflicts.push(XmpMergeConflict {
                    field: "rdf:RDF/*".to_owned(),
                    namespace: NS_RDF.to_owned(),
                    local_name: "*".to_owned(),
                    kind: classify_conflict(!eb.is_empty(), !eo.is_empty(), !et.is_empty()),
                    is_foreign: true,
                    base: foreign_list_to_value(eb),
                    ours: foreign_list_to_value(eo),
                    theirs: foreign_list_to_value(et),
                });
            }
        }

        if removals.is_empty() && insertions.is_empty() && extra_insertions.is_empty() {
            base.clone()
        } else if let Some(base_src) = base_src_opt {
            let spliced = splice_foreign_edits(
                base_src,
                &base_snap,
                &removals,
                &removed_primary_attrs,
                &insertions,
                &extra_insertions,
                budget,
            )?;
            XmpDocument::parse(spliced.as_bytes(), budget)?
        } else {
            let fresh_src = base.to_xml_with_budget(budget)?;
            let fresh_root = parse_full_xml_root(&fresh_src, budget)?;
            let fresh_snap = extract_foreign_snapshot(&fresh_src, &fresh_root)?;
            let empty_attrs = BTreeSet::new();
            let spliced = splice_foreign_edits(
                &fresh_src,
                &fresh_snap,
                &[],
                &empty_attrs,
                &insertions,
                &extra_insertions,
                budget,
            )?;
            XmpDocument::parse(spliced.as_bytes(), budget)?
        }
    };

    document.metadata = merged_meta;
    document.crs = merged_crs;
    // Ensure the resulting serialized packet fits within `budget`.
    let _ = document.to_xml_with_budget(budget)?;

    Ok(XmpMergeResult {
        document,
        conflicts,
        merged_fields,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_XMP: &str = concat!(
        "<?xpacket begin='\u{feff}' id='W5M0MpCehiHzreSzNTczkc9d'?>\n",
        "<!-- vendor header comment -->\n",
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"Custom 1.0\">\n",
        " <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n",
        "  <rdf:Description rdf:about=\"\"\n",
        "    xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n",
        "    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n",
        "    xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"\n",
        "    xmlns:vendor=\"https://example.invalid/ns/vendor/1.0/\"\n",
        "    xmlns:pm=\"http://ns.camerabits.com/photomechanic/1.0/\"\n",
        "   xmp:Rating='3'\n",
        "   xmp:Label=\"Yellow\"\n",
        "   vendor:opaque='keep &amp; exact  spacing'\n",
        "   pm:Tagged=\"True\"\n",
        "   crs:Exposure2012=\"+0.50\"\n",
        "   crs:ProcessVersion=\"15.4\">\n",
        "   <dc:title>\n",
        "    <rdf:Alt>\n",
        "     <rdf:li xml:lang=\"x-default\">Dawn &amp; Mist</rdf:li>\n",
        "     <rdf:li xml:lang=\"fr-FR\">Aube &amp; Brume</rdf:li>\n",
        "    </rdf:Alt>\n",
        "   </dc:title>\n",
        "   <vendor:history>\n",
        "    <rdf:Seq>\n",
        "     <rdf:li vendor:op=\"curve\"><![CDATA[raw<data>&123]]></rdf:li>\n",
        "    </rdf:Seq>\n",
        "   </vendor:history>\n",
        "   <crs:MaskGroupBasedCorrections>\n",
        "    <rdf:Seq><rdf:li crs:What=\"Mask/AI\" crs:MaskValue=\"1\"/></rdf:Seq>\n",
        "   </crs:MaskGroupBasedCorrections>\n",
        "   <crs:ToneCurvePV2012>\n",
        "    <rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>128, 136</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq>\n",
        "   </crs:ToneCurvePV2012>\n",
        "  </rdf:Description>\n",
        " </rdf:RDF>\n",
        "</x:xmpmeta>\n",
        "<?xpacket end='w'?>\n",
    );

    #[test]
    fn unmodified_round_trip_is_byte_identical_and_edits_preserve_foreign_xml() {
        let budget = ResourceBudget::default();
        let mut doc = XmpDocument::parse(SAMPLE_XMP.as_bytes(), &budget).unwrap();
        assert_eq!(doc.metadata.rating, Some(3));
        assert_eq!(doc.metadata.label.as_deref(), Some("Yellow"));
        assert_eq!(doc.metadata.title.as_deref(), Some("Dawn & Mist"));
        assert_eq!(doc.crs.exposure_2012, Some(0.5));
        assert_eq!(
            doc.crs.tone_curve_pv2012,
            vec![(0, 0), (128, 136), (255, 255)]
        );
        assert_eq!(doc.to_xml().unwrap(), SAMPLE_XMP);

        // Edit rating, title (keeping fr-FR!), add keywords + IPTC + hierarchical, drop label.
        doc.metadata.rating = Some(5);
        doc.metadata.label = None;
        doc.metadata.title = Some("Sunrise <2>".to_owned());
        doc.metadata.keywords = vec!["alpine".to_owned(), "fog & ice".to_owned()];
        doc.metadata.hierarchical_keywords = vec!["Nature|Alpine".to_owned()];
        doc.metadata.location = Some("North Ridge".to_owned());
        doc.metadata.city = Some("Chamonix".to_owned());
        doc.metadata.orientation = Some(Orientation::Rotate90);
        doc.crs.exposure_2012 = Some(1.25);
        doc.crs.auto_lateral_ca = Some(true);

        let xml = doc.to_xml().unwrap();
        assert!(xml.contains("<!-- vendor header comment -->"));
        assert!(xml.contains("vendor:opaque='keep &amp; exact  spacing'"));
        assert!(xml.contains("pm:Tagged=\"True\""));
        assert!(xml.contains("crs:ProcessVersion=\"15.4\""));
        assert!(xml.contains("<rdf:li xml:lang=\"fr-FR\">Aube &amp; Brume</rdf:li>"));
        assert!(xml.contains("<rdf:li vendor:op=\"curve\"><![CDATA[raw<data>&123]]></rdf:li>"));
        assert!(xml.contains("<rdf:li crs:What=\"Mask/AI\" crs:MaskValue=\"1\"/>"));
        assert!(xml.contains("xmp:Rating='5'"));
        assert!(!xml.contains("xmp:Label="));
        assert!(xml.contains("<?xpacket end='w'?>"));

        let reparsed = XmpDocument::parse(xml.as_bytes(), &budget).unwrap();
        assert_eq!(reparsed.metadata, doc.metadata);
        assert_eq!(reparsed.crs, doc.crs);
        assert_eq!(reparsed.to_xml().unwrap(), xml);
    }

    #[test]
    fn fresh_self_closing_empty_rdf_and_prefix_collision() {
        let budget = ResourceBudget::default();
        let mut fresh = XmpDocument::new();
        fresh.metadata.rating = Some(-1);
        fresh.metadata.creators = vec!["Ada".to_owned(), "Grace".to_owned()];
        fresh.metadata.marked = Some(true);
        fresh.metadata.urgency = Some(2);
        fresh.metadata.country_code = Some("US".to_owned());
        fresh.crs.temperature = Some(5500.0);
        fresh.crs.tint = Some(-8.5);
        fresh.crs.tone_curve_pv2012 = vec![(0, 0), (255, 255)];
        let xml = fresh.to_xml().unwrap();
        let back = XmpDocument::parse(xml.as_bytes(), &budget).unwrap();
        assert_eq!(back.metadata, fresh.metadata);
        assert_eq!(back.crs, fresh.crs);

        // Self-closing rdf:Description with colliding `xmlns:xmp` prefix.
        let sc = "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
                  <rdf:Description rdf:about=\"\" xmlns:xmp=\"https://example.invalid/other\" xmp:keep=\"1\"/>\
                  </rdf:RDF>";
        let mut doc = XmpDocument::parse(sc.as_bytes(), &budget).unwrap();
        doc.metadata.rating = Some(4);
        doc.metadata.keywords = vec!["test".to_owned()];
        let out = doc.to_xml().unwrap();
        assert!(out.contains("xmp:keep=\"1\""));
        assert!(out.contains("xmlns:xmp1=\"http://ns.adobe.com/xap/1.0/\""));
        let back = XmpDocument::parse(out.as_bytes(), &budget).unwrap();
        assert_eq!(back.metadata.rating, Some(4));
        assert_eq!(back.metadata.keywords, vec!["test"]);

        // Empty <rdf:RDF/> gets a new rdf:Description when mutated.
        let empty = "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"/>";
        let mut doc = XmpDocument::parse(empty.as_bytes(), &budget).unwrap();
        doc.metadata.label = Some("Blue".to_owned());
        let back = XmpDocument::parse(doc.to_xml().unwrap().as_bytes(), &budget).unwrap();
        assert_eq!(back.metadata.label.as_deref(), Some("Blue"));
    }

    #[test]
    fn rejects_dtd_xxe_entity_bombs_malformed_and_budget_overflow() {
        let budget = ResourceBudget::default();
        let bad_cases = [
            "<!DOCTYPE foo [<!ENTITY xxe SYSTEM \"file:///etc/passwd\">]><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"/>",
            "<!DOCTYPE lolz [<!ENTITY lol \"lol\"><!ENTITY lol2 \"&lol;&lol;\">]><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"/>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description a=\"&xxe;\"/></rdf:RDF>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description a=\"&#0;\"/></rdf:RDF>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description a=\"&#xD800;\"/></rdf:RDF>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description a=\"1\" a=\"2\"/></rdf:RDF>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><a></b></rdf:RDF>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><!-- a -- b --></rdf:RDF>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">]]> </rdf:RDF>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\" xmp:Rating=\"9\"/></rdf:RDF>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\" crs:Exposure2012=\"NaN\"/></rdf:RDF>",
            "<not-xmp/>",
        ];
        for case in bad_cases {
            assert!(
                XmpDocument::parse(case.as_bytes(), &budget).is_err(),
                "should reject: {case}"
            );
        }

        // Depth bomb.
        let mut deep =
            String::from("<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">");
        deep.push_str(&"<a>".repeat(80));
        deep.push_str(&"</a>".repeat(80));
        deep.push_str("</rdf:RDF>");
        let err = XmpDocument::parse(deep.as_bytes(), &budget).unwrap_err();
        assert_eq!(err.kind(), Some(BudgetKind::RecursionDepth));

        // Metadata byte cap.
        let tight = ResourceBudget {
            max_metadata_bytes: 32,
            ..ResourceBudget::default()
        };
        let err = XmpDocument::parse(SAMPLE_XMP.as_bytes(), &tight).unwrap_err();
        assert_eq!(err.kind(), Some(BudgetKind::MetadataBytes));

        // Invalid UTF-8 and NUL byte.
        assert!(XmpDocument::parse(&[0xFF, 0xFE], &budget).is_err());
        assert!(XmpDocument::parse(b"<a\0/>", &budget).is_err());
    }

    #[test]
    fn ns_scope_avoids_quadratic_amplification_and_shadows_prefixes() {
        let budget = ResourceBudget::default();

        // Large 4 MiB xmlns value + 35,000 child elements (each carrying its own
        // xmlns:z to defeat a naive Cow clone) across rdf:RDF, rdf:Description,
        // and rdf:Bag/rdf:li.
        let mut big = String::with_capacity(4 * 1024 * 1024 + 700_000);
        big.push_str("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" xmlns:p=\"");
        big.push_str(&"a".repeat(4 * 1024 * 1024));
        big.push_str("\">");
        for _ in 0..5_000 {
            big.push_str("<b xmlns:z=\"3\"/>");
        }
        big.push_str("<rdf:Description xmlns:dc=\"http://purl.org/dc/elements/1.1/\">");
        for _ in 0..20_000 {
            big.push_str("<a xmlns:z=\"1\"/>");
        }
        big.push_str("<dc:subject><rdf:Bag>");
        for _ in 0..10_000 {
            big.push_str("<rdf:li xmlns:z=\"2\"/>");
        }
        big.push_str("</rdf:Bag></dc:subject></rdf:Description></rdf:RDF></x:xmpmeta>");
        let doc = XmpDocument::parse(big.as_bytes(), &budget).unwrap();
        assert_eq!(doc.metadata.keywords.len(), 10_000);

        // 4,090 distinct xmlns declarations + 10,000 children with local xmlns.
        let mut many_ns = String::new();
        many_ns.push_str(
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description",
        );
        for i in 0..4_090 {
            let _ = write!(many_ns, " xmlns:p{i}=\"u\"");
        }
        many_ns.push('>');
        for _ in 0..10_000 {
            many_ns.push_str("<a xmlns:z=\"1\"/>");
        }
        many_ns.push_str("</rdf:Description></rdf:RDF>");
        let doc = XmpDocument::parse(many_ns.as_bytes(), &budget).unwrap();
        assert_eq!(doc.metadata.rating, None);

        // Shadowed prefix resolution on child elements and primary_desc.
        let shadowed = concat!(
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" ",
            "xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\">",
            "<rdf:Description xmlns:xmp=\"https://other.invalid/1/\">",
            "<xmp:Rating>9</xmp:Rating>",
            "<p:Rating xmlns:p=\"http://ns.adobe.com/xap/1.0/\">4</p:Rating>",
            "</rdf:Description></rdf:RDF>"
        );
        let mut doc = XmpDocument::parse(shadowed.as_bytes(), &budget).unwrap();
        assert_eq!(doc.metadata.rating, Some(4));
        doc.metadata.label = Some("Green".to_owned());
        let out = doc.to_xml().unwrap();
        let reparsed = XmpDocument::parse(out.as_bytes(), &budget).unwrap();
        assert_eq!(reparsed.metadata.rating, Some(4));
        assert_eq!(reparsed.metadata.label.as_deref(), Some("Green"));
    }

    #[test]
    fn xml_strict_qname_hex_error_truncation_budget_and_self_closing_alt() {
        let budget = ResourceBudget::default();

        // Uppercase &#X and malformed QNames (empty prefix/local, multiple colons).
        for bad in [
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description a=\"&#X41;\"/></rdf:RDF>",
            "<:RDF xmlns=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"/>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:/></rdf:RDF>",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><a:b:c/></rdf:RDF>",
        ] {
            assert!(
                XmpDocument::parse(bad.as_bytes(), &budget).is_err(),
                "should reject: {bad}"
            );
        }

        // Error messages truncate huge untrusted slices.
        let huge_ent = format!(
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description a=\"&{};\"/></rdf:RDF>",
            "e".repeat(4096)
        );
        let err_msg = XmpDocument::parse(huge_ent.as_bytes(), &budget)
            .unwrap_err()
            .to_string();
        assert!(err_msg.len() < 256, "len={}", err_msg.len());
        assert!(err_msg.contains("..."));

        // Self-closing x-default Alt preserves sibling translations on edit.
        let alt_xml = concat!(
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
            "<rdf:Description xmlns:dc=\"http://purl.org/dc/elements/1.1/\">",
            "<dc:title><rdf:Alt>",
            "<rdf:li xml:lang=\"x-default\"/>",
            "<rdf:li xml:lang=\"fr-FR\">Bonjour</rdf:li>",
            "</rdf:Alt></dc:title>",
            "</rdf:Description></rdf:RDF>"
        );
        let mut doc = XmpDocument::parse(alt_xml.as_bytes(), &budget).unwrap();
        assert_eq!(doc.metadata.title.as_deref(), Some(""));
        doc.metadata.title = Some("Hi & Bye".to_owned());
        let out = doc.to_xml().unwrap();
        assert!(out.contains("<rdf:li xml:lang=\"x-default\">Hi &amp; Bye</rdf:li>"));
        assert!(out.contains("<rdf:li xml:lang=\"fr-FR\">Bonjour</rdf:li>"));
        let reparsed = XmpDocument::parse(out.as_bytes(), &budget).unwrap();
        assert_eq!(reparsed.metadata.title.as_deref(), Some("Hi & Bye"));

        // to_xml_with_budget enforces both max_metadata_bytes (incl. escaping)
        // and max_live_bytes (check_alloc_bytes) before allocating output.
        let mut fresh = XmpDocument::new();
        fresh.metadata.label = Some("\"".repeat(200));
        let tight_meta = ResourceBudget {
            max_metadata_bytes: 1000,
            ..ResourceBudget::default()
        };
        assert_eq!(
            fresh.to_xml_with_budget(&tight_meta).unwrap_err().kind(),
            Some(BudgetKind::MetadataBytes)
        );
        let tight_live = ResourceBudget {
            max_live_bytes: 1000,
            ..ResourceBudget::default()
        };
        assert_eq!(
            fresh.to_xml_with_budget(&tight_live).unwrap_err().kind(),
            Some(BudgetKind::LiveBytes)
        );
        let exact = fresh.to_xml().unwrap();
        let exact_budget = ResourceBudget {
            max_metadata_bytes: exact.len() as u64,
            max_live_bytes: exact.len() as u64,
            ..ResourceBudget::default()
        };
        assert_eq!(fresh.to_xml_with_budget(&exact_budget).unwrap(), exact);
    }
}
