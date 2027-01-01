#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use libimg_core::{CfaPattern, ImgError, ImgResult};
use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::formats::CameraRawMetadata;
use crate::unpack::{XTransPattern, validate_cfa_pattern};

const EMBEDDED_PROFILES: &[&str] = &[
    include_str!("../assets/cameras/dng_generic_bayer.toml"),
    include_str!("../assets/cameras/synthetic_apsc_14bit.toml"),
    include_str!("../assets/cameras/cr2_generic_bayer.toml"),
    include_str!("../assets/cameras/cr3_generic_bayer.toml"),
    include_str!("../assets/cameras/nef_generic_bayer.toml"),
    include_str!("../assets/cameras/arw_generic_bayer.toml"),
    include_str!("../assets/cameras/sony_ilce_1m2.toml"),
    include_str!("../assets/cameras/orf_generic_bayer.toml"),
    include_str!("../assets/cameras/rw2_generic_bayer.toml"),
    include_str!("../assets/cameras/raf_generic_bayer.toml"),
    include_str!("../assets/cameras/raf_generic_xtrans.toml"),
    include_str!("../assets/cameras/pef_generic_bayer.toml"),
    include_str!("../assets/cameras/srw_generic_bayer.toml"),
    include_str!("../assets/cameras/rwl_generic_bayer.toml"),
    include_str!("../assets/cameras/3fr_generic_bayer.toml"),
    include_str!("../assets/cameras/mos_generic_bayer.toml"),
    include_str!("../assets/cameras/erf_generic_bayer.toml"),
    include_str!("../assets/cameras/mrw_generic_bayer.toml"),
    include_str!("../assets/cameras/synthetic_xtrans_14bit.toml"),
];

#[derive(Debug, Error)]
enum CameraConfigError {
    #[cfg(not(target_arch = "wasm32"))]
    #[error("invalid camera profile TOML: {0}")]
    TomlParse(#[from] toml::de::Error),
    #[error("failed to serialize camera profile TOML: {0}")]
    TomlSerialize(#[from] toml::ser::Error),
}

impl From<CameraConfigError> for ImgError {
    fn from(err: CameraConfigError) -> Self {
        Self::malformed(err.to_string(), None)
    }
}

fn deserialize_scalar_or_quad<'de, D>(deserializer: D) -> Result<[f32; 4], D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ScalarOrQuad {
        Scalar(f32),
        Quad([f32; 4]),
    }

    match ScalarOrQuad::deserialize(deserializer)? {
        ScalarOrQuad::Scalar(v) => Ok([v; 4]),
        ScalarOrQuad::Quad(arr) => Ok(arr),
    }
}

/// Clean-room camera colorimetric & sensor characterization profile loaded from TOML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraProfile {
    pub id: String,
    pub make: String,
    pub model: String,
    #[serde(default)]
    pub unique_camera_model: Option<String>,
    pub cfa_pattern: CfaPattern,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtrans_pattern: Option<XTransPattern>,
    pub bit_depth: u8,
    #[serde(deserialize_with = "deserialize_scalar_or_quad")]
    pub black_level: [f32; 4],
    #[serde(deserialize_with = "deserialize_scalar_or_quad")]
    pub white_level: [f32; 4],
    #[serde(default = "default_as_shot_neutral")]
    pub as_shot_neutral: [f32; 3],
    #[serde(default = "default_calibration_illuminant1")]
    pub calibration_illuminant1: u16,
    #[serde(default = "default_identity_3x3")]
    pub color_matrix_1: [[f32; 3]; 3],
}

const fn default_as_shot_neutral() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

const fn default_calibration_illuminant1() -> u16 {
    21 // D65 in DNG / EXIF LightSource
}

const fn default_identity_3x3() -> [[f32; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

impl CameraProfile {
    /// Parse and validate a [`CameraProfile`] from TOML text.
    pub fn from_toml_str(toml_src: &str) -> ImgResult<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        let profile: Self = toml::from_str(toml_src).map_err(CameraConfigError::from)?;
        #[cfg(target_arch = "wasm32")]
        let profile: Self = compact_toml::parse_camera_profile(toml_src)?;
        profile.validate()?;
        Ok(profile)
    }

    /// Serialize this profile to TOML text after validating invariants.
    pub fn to_toml_string(&self) -> ImgResult<String> {
        self.validate()?;
        toml::to_string_pretty(self)
            .map_err(CameraConfigError::from)
            .map_err(ImgError::from)
    }

    /// Return the effective 6×6 [`XTransPattern`] when `cfa_pattern` is [`CfaPattern::XTrans6x6`].
    #[inline]
    pub fn effective_xtrans_pattern(&self) -> Option<XTransPattern> {
        (self.cfa_pattern == CfaPattern::XTrans6x6)
            .then(|| self.xtrans_pattern.unwrap_or(XTransPattern::STANDARD))
    }

    /// Validate metadata, CFA layout, bit depth, black/white bounds, WB, and ColorMatrix1 invertibility.
    pub fn validate(&self) -> ImgResult<()> {
        if self.id.trim().is_empty() {
            return Err(ImgError::malformed(
                "camera profile id must be non-empty",
                None,
            ));
        }
        if self.make.trim().is_empty() || self.model.trim().is_empty() {
            return Err(ImgError::malformed(
                "camera profile make and model must be non-empty",
                None,
            ));
        }
        validate_cfa_pattern(self.cfa_pattern)?;
        if let Some(xp) = &self.xtrans_pattern {
            if self.cfa_pattern != CfaPattern::XTrans6x6 {
                return Err(ImgError::malformed(
                    "camera profile xtrans_pattern requires cfa_pattern = \"x_trans6x6\"",
                    None,
                ));
            }
            xp.validate()?;
        }
        if !(8..=16).contains(&self.bit_depth) {
            return Err(ImgError::malformed_bounds(
                "camera profile bit_depth must be in 8..=16",
                None,
                16,
                u64::from(self.bit_depth),
            ));
        }
        for i in 0..4 {
            let b = self.black_level[i];
            let w = self.white_level[i];
            if !b.is_finite() || !w.is_finite() {
                return Err(ImgError::malformed(
                    format!("camera profile black/white level[{i}] must be finite"),
                    None,
                ));
            }
            if w <= b {
                return Err(ImgError::malformed(
                    format!(
                        "camera profile white_level[{i}] ({w}) must be strictly greater than black_level[{i}] ({b})"
                    ),
                    None,
                ));
            }
        }
        for (i, &n) in self.as_shot_neutral.iter().enumerate() {
            if !n.is_finite() || n <= 0.0 {
                return Err(ImgError::malformed(
                    format!("camera profile as_shot_neutral[{i}] must be finite and > 0"),
                    None,
                ));
            }
        }
        for row in &self.color_matrix_1 {
            for &v in row {
                if !v.is_finite() {
                    return Err(ImgError::malformed(
                        "camera profile color_matrix_1 contains non-finite value",
                        None,
                    ));
                }
            }
        }
        let det = det_3x3(&self.color_matrix_1);
        if !det.is_finite() || det.abs() < 1e-9 {
            return Err(ImgError::malformed(
                "camera profile color_matrix_1 is singular (determinant near zero)",
                None,
            ));
        }
        Ok(())
    }
}

pub(crate) fn det_3x3(m: &[[f32; 3]; 3]) -> f64 {
    let a = f64::from(m[0][0]);
    let b = f64::from(m[0][1]);
    let c = f64::from(m[0][2]);
    let d = f64::from(m[1][0]);
    let e = f64::from(m[1][1]);
    let f = f64::from(m[1][2]);
    let g = f64::from(m[2][0]);
    let h = f64::from(m[2][1]);
    let i = f64::from(m[2][2]);
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

/// Hot-loadable registry of clean-room camera profiles indexed by `id`.
#[derive(Debug, Clone, Default)]
pub struct CameraRegistry {
    #[cfg(not(target_arch = "wasm32"))]
    profiles: BTreeMap<String, CameraProfile>,
    #[cfg(target_arch = "wasm32")]
    profiles: Vec<CameraProfile>,
}

impl CameraRegistry {
    /// Construct an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    fn insert_profile(&mut self, profile: CameraProfile) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.profiles.insert(profile.id.clone(), profile);
        }
        #[cfg(target_arch = "wasm32")]
        match self
            .profiles
            .binary_search_by(|p| p.id.as_str().cmp(profile.id.as_str()))
        {
            Ok(i) => self.profiles[i] = profile,
            Err(i) => self.profiles.insert(i, profile),
        }
    }

    fn iter_profiles(&self) -> impl Iterator<Item = &CameraProfile> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.profiles.values()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.profiles.iter()
        }
    }

    /// Construct a registry seeded with built-in clean-room camera TOML profiles.
    pub fn with_builtin_defaults() -> ImgResult<Self> {
        static BUILTIN: std::sync::OnceLock<CameraRegistry> = std::sync::OnceLock::new();
        if let Some(reg) = BUILTIN.get() {
            return Ok(reg.clone());
        }
        let mut reg = Self::new();
        for src in EMBEDDED_PROFILES {
            reg.load_toml_str(src)?;
        }
        Ok(BUILTIN.get_or_init(|| reg).clone())
    }

    /// Validate and insert/replace a [`CameraProfile`].
    pub fn register(&mut self, profile: CameraProfile) -> ImgResult<()> {
        profile.validate()?;
        self.insert_profile(profile);
        Ok(())
    }

    /// Parse a TOML profile string, validate it, and insert/replace it into the registry.
    pub fn load_toml_str(&mut self, toml_src: &str) -> ImgResult<CameraProfile> {
        let profile = CameraProfile::from_toml_str(toml_src)?;
        self.insert_profile(profile.clone());
        Ok(profile)
    }

    /// Hot-load a single `.toml` camera profile from disk (non-wasm32 targets).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_toml_file(&mut self, path: &Path) -> ImgResult<CameraProfile> {
        let raw = std::fs::read_to_string(path)?;
        self.load_toml_str(&raw)
    }

    /// Hot-load all `*.toml` camera profiles in `dir` in deterministic filename order
    /// (atomic: if any file fails validation, `self` is left unmodified).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_dir(&mut self, dir: &Path) -> ImgResult<usize> {
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("toml") && path.is_file() {
                paths.push(path);
            }
        }
        paths.sort();
        let mut staged = Vec::with_capacity(paths.len());
        for path in paths {
            let raw = std::fs::read_to_string(&path)?;
            staged.push(CameraProfile::from_toml_str(&raw)?);
        }
        let loaded = staged.len();
        for profile in staged {
            self.profiles.insert(profile.id.clone(), profile);
        }
        Ok(loaded)
    }

    /// Look up a profile by canonical `id`.
    pub fn get(&self, id: &str) -> Option<&CameraProfile> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.profiles.get(id)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let i = self
                .profiles
                .binary_search_by(|p| p.id.as_str().cmp(id))
                .ok()?;
            self.profiles.get(i)
        }
    }

    /// Look up a profile by `(make, model)` (case-insensitive trimmed match).
    pub fn lookup_make_model(&self, make: &str, model: &str) -> Option<&CameraProfile> {
        let mk = make.trim().to_ascii_lowercase();
        let md = model.trim().to_ascii_lowercase();
        self.iter_profiles().find(|p| {
            p.make.trim().to_ascii_lowercase() == mk && p.model.trim().to_ascii_lowercase() == md
        })
    }

    /// Look up a profile by DNG `UniqueCameraModel` (case-insensitive trimmed match).
    pub fn lookup_unique_model(&self, unique_model: &str) -> Option<&CameraProfile> {
        let target = unique_model.trim().to_ascii_lowercase();
        self.iter_profiles().find(|p| {
            p.unique_camera_model
                .as_deref()
                .is_some_and(|u| u.trim().to_ascii_lowercase() == target)
        })
    }

    /// Look up an exact profile match for `meta` by `UniqueCameraModel`, then `(make, model)`.
    pub fn lookup_exact_for_raw(&self, meta: &CameraRawMetadata) -> Option<&CameraProfile> {
        if let Some(unique) = meta.unique_camera_model.as_deref()
            && let Some(profile) = self.lookup_unique_model(unique)
        {
            return Some(profile);
        }
        if let (Some(make), Some(model)) = (meta.make.as_deref(), meta.model.as_deref())
            && let Some(profile) = self.lookup_make_model(make, model)
        {
            return Some(profile);
        }
        None
    }

    /// Look up a profile for `meta` by `UniqueCameraModel`, then `(make, model)`, falling back
    /// to the format's generic clean-room profile (`cr2_generic_bayer`, `raf_generic_xtrans`, etc.).
    pub fn lookup_for_raw(&self, meta: &CameraRawMetadata) -> Option<&CameraProfile> {
        self.lookup_exact_for_raw(meta)
            .or_else(|| self.get(meta.format.default_profile_id(meta.cfa_pattern)))
    }

    /// List all registered profiles sorted by `id`.
    pub fn list(&self) -> Vec<&CameraProfile> {
        self.iter_profiles().collect()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.profiles.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }
}

/// Compact, strict TOML 1.0 flat-document parser for [`CameraProfile`] used on
/// `wasm32` so `full_raw_hdr` does not link `toml_edit`/`winnow`/`indexmap`
/// solely for the 12 flat `CameraProfile` fields (verified against
/// `toml::from_str` in `tests`).
#[cfg(any(target_arch = "wasm32", test))]
mod compact_toml {
    use super::{
        CameraProfile, CfaPattern, ImgError, ImgResult, XTransPattern, default_as_shot_neutral,
        default_calibration_illuminant1, default_identity_3x3,
    };

    type PResult<T> = Result<T, &'static str>;

    #[inline]
    const fn err(msg: &'static str) -> &'static str {
        msg
    }

    const fn is_bad_ctrl(b: u8) -> bool {
        matches!(b, 0x00..=0x08 | 0x0a..=0x1f | 0x7f)
    }

    struct Parser<'a> {
        src: &'a str,
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn bytes(&self) -> &'a [u8] {
            self.src.as_bytes()
        }

        fn peek(&self) -> Option<u8> {
            self.bytes().get(self.pos).copied()
        }

        fn starts_with(&self, pat: &[u8]) -> bool {
            self.bytes()[self.pos..].starts_with(pat)
        }

        fn skip_ws(&mut self) {
            while matches!(self.peek(), Some(b' ' | b'\t')) {
                self.pos += 1;
            }
        }

        fn eat_newline(&mut self) -> PResult<bool> {
            match self.peek() {
                Some(b'\n') => {
                    self.pos += 1;
                    Ok(true)
                }
                Some(b'\r') => {
                    if self.bytes().get(self.pos + 1) == Some(&b'\n') {
                        self.pos += 2;
                        Ok(true)
                    } else {
                        Err(err("bare carriage return"))
                    }
                }
                _ => Ok(false),
            }
        }

        fn skip_comment(&mut self) -> PResult<()> {
            if self.peek() != Some(b'#') {
                return Ok(());
            }
            self.pos += 1;
            while let Some(b) = self.peek() {
                if b == b'\n' || b == b'\r' {
                    break;
                }
                if is_bad_ctrl(b) {
                    return Err(err("control character in comment"));
                }
                self.pos += 1;
            }
            Ok(())
        }

        fn skip_ws_nl(&mut self) -> PResult<()> {
            loop {
                self.skip_ws();
                self.skip_comment()?;
                if !self.eat_newline()? {
                    return Ok(());
                }
            }
        }

        fn parse_key(&mut self) -> PResult<String> {
            match self.peek() {
                Some(b'"') | Some(b'\'') => self.parse_string(false),
                Some(b) if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' => {
                    let start = self.pos;
                    while let Some(c) = self.peek() {
                        if c.is_ascii_alphanumeric() || c == b'_' || c == b'-' {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    Ok(self.src[start..self.pos].to_owned())
                }
                _ => Err(err("expected key")),
            }
        }

        fn parse_hex_escape(&mut self, digits: usize) -> PResult<char> {
            let end = self.pos.saturating_add(digits);
            let slice = self
                .bytes()
                .get(self.pos..end)
                .ok_or_else(|| err("truncated unicode escape"))?;
            let mut val = 0u32;
            for &b in slice {
                let d = (b as char)
                    .to_digit(16)
                    .ok_or_else(|| err("invalid unicode escape"))?;
                val = (val << 4) | d;
            }
            self.pos = end;
            char::from_u32(val).ok_or_else(|| err("invalid unicode scalar"))
        }

        fn parse_string(&mut self, allow_multiline: bool) -> PResult<String> {
            let quote = match self.peek() {
                Some(q @ (b'"' | b'\'')) => q,
                _ => return Err(err("expected string")),
            };
            let triple = [quote, quote, quote];
            let multi = self.starts_with(&triple);
            if multi {
                if !allow_multiline {
                    return Err(err("multiline string not allowed in key"));
                }
                self.pos += 3;
                let _ = self.eat_newline()?;
            } else {
                self.pos += 1;
            }
            let basic = quote == b'"';
            let mut out = String::new();
            let mut run_start = self.pos;
            while let Some(b) = self.peek() {
                if b == quote {
                    if !multi {
                        out.push_str(&self.src[run_start..self.pos]);
                        self.pos += 1;
                        return Ok(out);
                    }
                    if self.starts_with(&triple) {
                        out.push_str(&self.src[run_start..self.pos]);
                        let mut qn = 0usize;
                        while self.peek() == Some(quote) && qn < 5 {
                            self.pos += 1;
                            qn += 1;
                        }
                        if self.peek() == Some(quote) {
                            return Err(err("too many consecutive quotes"));
                        }
                        for _ in 3..qn {
                            out.push(quote as char);
                        }
                        return Ok(out);
                    }
                    self.pos += 1;
                } else if basic && b == b'\\' {
                    out.push_str(&self.src[run_start..self.pos]);
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| err("unterminated escape"))?;
                    if multi && matches!(esc, b' ' | b'\t' | b'\r' | b'\n') {
                        self.skip_ws();
                        if !self.eat_newline()? {
                            return Err(err("invalid line-ending backslash"));
                        }
                        loop {
                            self.skip_ws();
                            if !self.eat_newline()? {
                                break;
                            }
                        }
                    } else {
                        self.pos += 1;
                        let ch = match esc {
                            b'b' => '\u{0008}',
                            b't' => '\t',
                            b'n' => '\n',
                            b'f' => '\u{000c}',
                            b'r' => '\r',
                            b'"' => '"',
                            b'\\' => '\\',
                            b'u' => self.parse_hex_escape(4)?,
                            b'U' => self.parse_hex_escape(8)?,
                            _ => return Err(err("invalid string escape")),
                        };
                        out.push(ch);
                    }
                    run_start = self.pos;
                } else if b == b'\n' || b == b'\r' {
                    if !multi {
                        return Err(err("newline in single-line string"));
                    }
                    out.push_str(&self.src[run_start..self.pos]);
                    let _ = self.eat_newline()?;
                    out.push('\n');
                    run_start = self.pos;
                } else if is_bad_ctrl(b) {
                    return Err(err("control character in string"));
                } else {
                    self.pos += 1;
                }
            }
            Err(err("unterminated string"))
        }

        fn read_atom(&mut self) -> PResult<&'a str> {
            let start = self.pos;
            while let Some(b) = self.peek() {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'#') {
                    break;
                }
                self.pos += 1;
            }
            if self.pos == start {
                return Err(err("expected value"));
            }
            Ok(&self.src[start..self.pos])
        }

        fn parse_u16(&mut self) -> PResult<u16> {
            let tok = self.read_atom()?;
            let v = parse_toml_int(tok)?;
            u16::try_from(v).map_err(|_| err("integer out of range"))
        }

        fn parse_f32(&mut self) -> PResult<f32> {
            let tok = self.read_atom()?;
            parse_toml_f32(tok)
        }

        fn parse_array<T, const N: usize>(
            &mut self,
            mut elem: impl FnMut(&mut Self) -> PResult<T>,
        ) -> PResult<[T; N]> {
            if self.peek() != Some(b'[') {
                return Err(err("expected '['"));
            }
            self.pos += 1;
            let mut items = Vec::with_capacity(N);
            loop {
                self.skip_ws_nl()?;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    break;
                }
                if items.len() == N {
                    return Err(err("array length mismatch"));
                }
                items.push(elem(self)?);
                self.skip_ws_nl()?;
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return Err(err("expected ',' or ']'")),
                }
            }
            items.try_into().map_err(|_| err("array length mismatch"))
        }

        fn parse_scalar_or_quad(&mut self) -> PResult<[f32; 4]> {
            if self.peek() == Some(b'[') {
                self.parse_array(Self::parse_f32)
            } else {
                Ok([self.parse_f32()?; 4])
            }
        }
    }

    fn strip_digits(s: &str, radix: u32, allow_leading_zero: bool, out: &mut String) -> bool {
        let bs = s.as_bytes();
        if bs.is_empty() {
            return false;
        }
        if !allow_leading_zero && bs[0] == b'0' && bs.len() > 1 {
            return false;
        }
        let mut prev_digit = false;
        for &b in bs {
            if b == b'_' {
                if !prev_digit {
                    return false;
                }
                prev_digit = false;
            } else if (b as char).is_digit(radix) {
                out.push(b as char);
                prev_digit = true;
            } else {
                return false;
            }
        }
        prev_digit
    }

    fn parse_toml_int(tok: &str) -> PResult<i64> {
        let mut buf = String::with_capacity(tok.len());
        if let Some((radix, rest)) = tok
            .strip_prefix("0x")
            .map(|r| (16, r))
            .or_else(|| tok.strip_prefix("0o").map(|r| (8, r)))
            .or_else(|| tok.strip_prefix("0b").map(|r| (2, r)))
        {
            if !strip_digits(rest, radix, true, &mut buf) {
                return Err(err("invalid integer"));
            }
            return i64::from_str_radix(&buf, radix).map_err(|_| err("integer out of range"));
        }
        let rest = if let Some(r) = tok.strip_prefix('-') {
            buf.push('-');
            r
        } else {
            tok.strip_prefix('+').unwrap_or(tok)
        };
        if !strip_digits(rest, 10, false, &mut buf) {
            return Err(err("invalid integer"));
        }
        buf.parse::<i64>().map_err(|_| err("integer out of range"))
    }

    fn parse_toml_f32(tok: &str) -> PResult<f32> {
        match tok {
            "inf" | "+inf" => return Ok(f32::INFINITY),
            "-inf" => return Ok(f32::NEG_INFINITY),
            "nan" | "+nan" | "-nan" => return Ok(f32::NAN),
            _ => {}
        }
        if tok.starts_with("0x") || tok.starts_with("0o") || tok.starts_with("0b") {
            return Ok(parse_toml_int(tok)? as f32);
        }
        if !tok.bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
            return Ok(parse_toml_int(tok)? as f32);
        }
        let mut buf = String::with_capacity(tok.len());
        let rest = if let Some(r) = tok.strip_prefix('-') {
            buf.push('-');
            r
        } else {
            tok.strip_prefix('+').unwrap_or(tok)
        };
        let (mant, exp) = match rest.find(['e', 'E']) {
            Some(i) => (&rest[..i], Some(&rest[i + 1..])),
            None => (rest, None),
        };
        let (int_p, frac_p) = match mant.split_once('.') {
            Some((a, b)) => (a, Some(b)),
            None => (mant, None),
        };
        if !strip_digits(int_p, 10, false, &mut buf) {
            return Err(err("invalid float"));
        }
        if let Some(fp) = frac_p {
            buf.push('.');
            if !strip_digits(fp, 10, true, &mut buf) {
                return Err(err("invalid float"));
            }
        }
        if let Some(ep) = exp {
            buf.push('e');
            let er = if let Some(r) = ep.strip_prefix('-') {
                buf.push('-');
                r
            } else {
                ep.strip_prefix('+').unwrap_or(ep)
            };
            if !strip_digits(er, 10, true, &mut buf) {
                return Err(err("invalid float"));
            }
        }
        // Match `toml`/`serde`: parse as `f64` then narrow to `f32`.
        let v = buf.parse::<f64>().map_err(|_| err("invalid float"))?;
        Ok(v as f32)
    }

    fn set_once<T>(slot: &mut Option<T>, val: T) -> PResult<()> {
        if slot.is_some() {
            return Err(err("duplicate field"));
        }
        *slot = Some(val);
        Ok(())
    }

    fn parse_cfa(s: &str) -> PResult<CfaPattern> {
        match s {
            "rggb" => Ok(CfaPattern::Rggb),
            "bggr" => Ok(CfaPattern::Bggr),
            "grbg" => Ok(CfaPattern::Grbg),
            "gbrg" => Ok(CfaPattern::Gbrg),
            "x_trans6x6" => Ok(CfaPattern::XTrans6x6),
            "four_color" => Ok(CfaPattern::FourColor),
            _ => Err(err("unknown cfa_pattern")),
        }
    }

    pub(super) fn parse_camera_profile(src: &str) -> ImgResult<CameraProfile> {
        parse_inner(src)
            .map_err(|msg| ImgError::malformed(format!("invalid camera profile TOML: {msg}"), None))
    }

    fn parse_inner(src: &str) -> PResult<CameraProfile> {
        let mut p = Parser { src, pos: 0 };
        let mut id = None;
        let mut make = None;
        let mut model = None;
        let mut unique_camera_model = None;
        let mut cfa_pattern = None;
        let mut xtrans_pattern = None;
        let mut bit_depth = None;
        let mut black_level = None;
        let mut white_level = None;
        let mut as_shot_neutral = None;
        let mut calibration_illuminant1 = None;
        let mut color_matrix_1 = None;

        loop {
            p.skip_ws_nl()?;
            if p.peek().is_none() {
                break;
            }
            let key = p.parse_key()?;
            p.skip_ws();
            if p.peek() != Some(b'=') {
                return Err(err("expected '='"));
            }
            p.pos += 1;
            p.skip_ws();
            match key.as_str() {
                "id" => set_once(&mut id, p.parse_string(true)?)?,
                "make" => set_once(&mut make, p.parse_string(true)?)?,
                "model" => set_once(&mut model, p.parse_string(true)?)?,
                "unique_camera_model" => set_once(&mut unique_camera_model, p.parse_string(true)?)?,
                "cfa_pattern" => set_once(&mut cfa_pattern, parse_cfa(&p.parse_string(true)?)?)?,
                "xtrans_pattern" => {
                    let s = p.parse_string(true)?;
                    let xp = XTransPattern::from_pattern_str(&s)
                        .map_err(|_| err("invalid xtrans_pattern"))?;
                    set_once(&mut xtrans_pattern, xp)?;
                }
                "bit_depth" => {
                    let v =
                        u8::try_from(p.parse_u16()?).map_err(|_| err("bit_depth out of range"))?;
                    set_once(&mut bit_depth, v)?;
                }
                "black_level" => set_once(&mut black_level, p.parse_scalar_or_quad()?)?,
                "white_level" => set_once(&mut white_level, p.parse_scalar_or_quad()?)?,
                "as_shot_neutral" => {
                    set_once(&mut as_shot_neutral, p.parse_array(Parser::parse_f32)?)?
                }
                "calibration_illuminant1" => {
                    set_once(&mut calibration_illuminant1, p.parse_u16()?)?;
                }
                "color_matrix_1" => {
                    let m = p.parse_array(|q| q.parse_array(Parser::parse_f32))?;
                    set_once(&mut color_matrix_1, m)?;
                }
                _ => return Err(err("unknown field")),
            }
            p.skip_ws();
            p.skip_comment()?;
            if p.peek().is_some() && !p.eat_newline()? {
                return Err(err("expected newline after value"));
            }
        }

        Ok(CameraProfile {
            id: id.ok_or_else(|| err("missing field `id`"))?,
            make: make.ok_or_else(|| err("missing field `make`"))?,
            model: model.ok_or_else(|| err("missing field `model`"))?,
            unique_camera_model,
            cfa_pattern: cfa_pattern.ok_or_else(|| err("missing field `cfa_pattern`"))?,
            xtrans_pattern,
            bit_depth: bit_depth.ok_or_else(|| err("missing field `bit_depth`"))?,
            black_level: black_level.ok_or_else(|| err("missing field `black_level`"))?,
            white_level: white_level.ok_or_else(|| err("missing field `white_level`"))?,
            as_shot_neutral: as_shot_neutral.unwrap_or_else(default_as_shot_neutral),
            calibration_illuminant1: calibration_illuminant1
                .unwrap_or_else(default_calibration_illuminant1),
            color_matrix_1: color_matrix_1.unwrap_or_else(default_identity_3x3),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_compact_validated(src: &str) -> ImgResult<CameraProfile> {
        let p = compact_toml::parse_camera_profile(src)?;
        p.validate()?;
        Ok(p)
    }

    #[test]
    fn compact_toml_matches_toml_crate_on_all_embedded_and_edge_cases() {
        for src in EMBEDDED_PROFILES {
            let want: CameraProfile = toml::from_str(src).unwrap();
            let got = parse_compact_validated(src).unwrap();
            assert_eq!(got, want);
            let round = want.to_toml_string().unwrap();
            assert_eq!(parse_compact_validated(&round).unwrap(), want);
        }

        let valid_cases = [
            // Minimal with defaults, scalar black/white, integers, CRLF, literal/quoted keys, escapes.
            "\"id\" = 'cam_1'\r\nmake = \"A\\tB\\\"C\\u00e9\\U0001F4F7\" # note\r\n'model' = '''\r\nM1'''\r\ncfa_pattern = \"bggr\"\r\nbit_depth = 0x0e\r\nblack_level = 5_12\r\nwhite_level = +16_383.0e+0\r\n",
            // Multiline basic string with line-ending backslash, trailing commas, exponents, 0o/0b, comments in arrays.
            "id = \"\"\"\nline\\\n  _one\"\"\"\nmake = \"\"\"q\"\"\"\"\"\nmodel = \"X\"\ncfa_pattern = \"x_trans6x6\"\nxtrans_pattern = 'GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG'\nbit_depth = 0b1110\ncalibration_illuminant1 = 0o25\nblack_level = [ 0, -0.0, 1.5e-2, 0.00_5, ]\nwhite_level = [1_000, 1e3, 1.0E+03, 1000.0]\nas_shot_neutral = [\n # c\n 0.5, 1, 0.75,\n]\ncolor_matrix_1 = [[1, 0, 0], [0, 1.0, 0], [0, 0, 1.0],]\n",
            // Double-rounding f64 -> f32 parity and all Bayer patterns.
            "id = \"d\"\nmake = \"M\"\nmodel = \"N\"\ncfa_pattern = \"grbg\"\nbit_depth = 12\nblack_level = 0.0\nwhite_level = 1.000000059604644775390625\n",
            "id = \"g\"\nmake = \"M\"\nmodel = \"N\"\ncfa_pattern = \"gbrg\"\nbit_depth = +8\nblack_level = 0\nwhite_level = 255",
        ];
        for src in valid_cases {
            let want = toml::from_str::<CameraProfile>(src).unwrap();
            let got = parse_compact_validated(src).unwrap();
            assert_eq!(got, want, "mismatch for:\n{src}");
        }

        let base = "id = \"a\"\nmake = \"b\"\nmodel = \"c\"\ncfa_pattern = \"rggb\"\nbit_depth = 12\nblack_level = 0\nwhite_level = 4095\n";
        let invalid_cases = [
            "".to_owned(),
            "not toml".to_owned(),
            format!("{base}extra = 1\n"),
            format!("{base}id = \"dup\"\n"),
            format!("{base}[sub]\nx = 1\n"),
            format!("{base}a.b = 1\n"),
            "id = \"a\" make = \"b\"\n".to_owned(),
            "id = \"a\"\rmake = \"b\"\n".to_owned(),
            base.replace("bit_depth = 12", "bit_depth = 012"),
            base.replace("bit_depth = 12", "bit_depth = -1"),
            base.replace("bit_depth = 12", "bit_depth = 1__2"),
            base.replace("bit_depth = 12", "bit_depth = 12_"),
            base.replace("bit_depth = 12", "bit_depth = 300"),
            base.replace("black_level = 0", "black_level = .5"),
            base.replace("black_level = 0", "black_level = 1."),
            base.replace("black_level = 0", "black_level = 01.0"),
            base.replace("black_level = 0", "black_level = [0, 0, 0]"),
            base.replace("black_level = 0", "black_level = [0, 0, 0, 0, 0]"),
            base.replace("black_level = 0", "black_level = [0, 0, 0, 0,,]"),
            base.replace("black_level = 0", "black_level = nan"),
            base.replace("white_level = 4095", "white_level = inf"),
            base.replace("make = \"b\"", "make = \"\\uD800\""),
            base.replace("make = \"b\"", "make = \"\\q\""),
            base.replace("make = \"b\"", "make = \"a\nb\""),
            base.replace("make = \"b\"", "make = \"a\x00b\""),
            base.replace("cfa_pattern = \"rggb\"", "cfa_pattern = \"four_color\""),
            base.replace("cfa_pattern = \"rggb\"", "cfa_pattern = \"bogus\""),
            format!("{base}xtrans_pattern = \"short\"\n"),
            "\"\"\"id\"\"\" = \"a\"\n".to_owned(),
        ];
        for src in &invalid_cases {
            let ref_res = toml::from_str::<CameraProfile>(src)
                .map_err(|e| ImgError::malformed(e.to_string(), None))
                .and_then(|p| {
                    p.validate()?;
                    Ok(p)
                });
            let got_res = parse_compact_validated(src);
            assert!(ref_res.is_err(), "expected toml crate to reject:\n{src}");
            assert!(
                got_res.is_err(),
                "expected compact parser to reject:\n{src}"
            );
        }
    }
}
