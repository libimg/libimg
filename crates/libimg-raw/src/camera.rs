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
        let profile: Self = toml::from_str(toml_src).map_err(CameraConfigError::from)?;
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
    profiles: BTreeMap<String, CameraProfile>,
}

impl CameraRegistry {
    /// Construct an empty registry.
    pub fn new() -> Self {
        Self {
            profiles: BTreeMap::new(),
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
        self.profiles.insert(profile.id.clone(), profile);
        Ok(())
    }

    /// Parse a TOML profile string, validate it, and insert/replace it into the registry.
    pub fn load_toml_str(&mut self, toml_src: &str) -> ImgResult<CameraProfile> {
        let profile = CameraProfile::from_toml_str(toml_src)?;
        self.profiles.insert(profile.id.clone(), profile.clone());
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
        self.profiles.get(id)
    }

    /// Look up a profile by `(make, model)` (case-insensitive trimmed match).
    pub fn lookup_make_model(&self, make: &str, model: &str) -> Option<&CameraProfile> {
        let mk = make.trim().to_ascii_lowercase();
        let md = model.trim().to_ascii_lowercase();
        self.profiles.values().find(|p| {
            p.make.trim().to_ascii_lowercase() == mk && p.model.trim().to_ascii_lowercase() == md
        })
    }

    /// Look up a profile by DNG `UniqueCameraModel` (case-insensitive trimmed match).
    pub fn lookup_unique_model(&self, unique_model: &str) -> Option<&CameraProfile> {
        let target = unique_model.trim().to_ascii_lowercase();
        self.profiles.values().find(|p| {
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
        self.profiles.values().collect()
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
