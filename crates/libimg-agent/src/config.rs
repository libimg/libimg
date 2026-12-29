use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};

use libimg::ImgContext;
use libimg_core::{
    CodecInfo, CodecOrigin, CodecRegistry, DecodeCapabilities, FormatProbe, OpRegistry,
    ResourceBudget, SeekTier,
};
use libimg_hal::CpuBackend;
use libimg_raw::{CameraProfile, CameraRegistry};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::{AgentError, AgentResult};

/// Maximum config/profile file size loaded via `--config` (`4 MiB`).
const MAX_CONFIG_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// CLI/MCP/config budget overrides applied on top of [`ResourceBudget::default()`] (or a loaded bundle).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BudgetOverrides {
    #[serde(default, alias = "max_live_bytes")]
    pub max_mem: Option<u64>,
    #[serde(default)]
    pub max_bytes_read: Option<u64>,
    #[serde(default)]
    pub max_width: Option<u32>,
    #[serde(default)]
    pub max_height: Option<u32>,
    #[serde(default, alias = "max_wall_ms")]
    pub timeout_ms: Option<u64>,
}

impl BudgetOverrides {
    /// Apply overrides to `budget` and validate invariants.
    pub fn apply_to(&self, budget: &mut ResourceBudget) -> AgentResult<()> {
        if let Some(max_mem) = self.max_mem {
            budget.max_live_bytes = max_mem;
            if budget.max_total_bytes < max_mem {
                budget.max_total_bytes = max_mem;
            }
        }
        if let Some(max_bytes_read) = self.max_bytes_read {
            budget.max_bytes_read = max_bytes_read;
        }
        if let Some(max_width) = self.max_width {
            budget.max_width = max_width;
        }
        if let Some(max_height) = self.max_height {
            budget.max_height = max_height;
        }
        if let Some(timeout_ms) = self.timeout_ms {
            budget.max_wall_ms = timeout_ms;
        }
        budget.validate().map_err(AgentError::from)
    }
}

/// Declarative format/probe descriptor hot-loaded from `configs/formats/*.toml` or `--config`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataFormatConfig {
    pub id: String,
    pub display_name: String,
    pub mime_type: String,
    pub extensions: Vec<String>,
    #[serde(default)]
    pub magic_offset: u64,
    pub magic_hex: String,
    #[serde(default)]
    pub magic_mask_hex: Option<String>,
    #[serde(default = "default_seek_tier", with = "crate::schema::serde_seek_tier")]
    #[schemars(with = "crate::schema::SeekTierSchema")]
    pub seek_tier: SeekTier,
    #[serde(default)]
    pub supports_roi: bool,
    #[serde(default = "default_true")]
    pub supports_streaming: bool,
    #[serde(default = "default_bit_depth")]
    pub max_bit_depth: u8,
    #[serde(default = "default_priority")]
    pub priority: i32,
    #[serde(default = "default_true")]
    pub can_decode: bool,
    #[serde(default)]
    pub can_encode: bool,
}

const fn default_seek_tier() -> SeekTier {
    SeekTier::TierCSequential
}

const fn default_true() -> bool {
    true
}

const fn default_bit_depth() -> u8 {
    8
}

const fn default_priority() -> i32 {
    50
}

fn record_unique_format_id(seen: &mut HashSet<String>, id: &str, label: &str) -> AgentResult<()> {
    if !seen.insert(id.to_owned()) {
        return Err(AgentError::schema_invalid(
            format!("duplicate format config id `{id}` in `{label}`"),
            None,
            Some("Assign a unique `id` to each format config in a directory or bundle.".to_owned()),
        ));
    }
    Ok(())
}

impl DataFormatConfig {
    /// Parse a declarative format TOML string.
    pub fn from_toml_str(src: &str) -> AgentResult<Self> {
        let cfg: Self = toml::from_str(src).map_err(|e| {
            AgentError::schema_invalid(
                format!("invalid format config TOML: {e}"),
                None,
                Some("Check format config keys against DataFormatConfig schema.".to_owned()),
            )
        })?;
        cfg.to_codec_info()?;
        Ok(cfg)
    }

    /// Convert this validated config into a [`CodecInfo`] with [`CodecOrigin::DataConfig`].
    pub fn to_codec_info(&self) -> AgentResult<CodecInfo> {
        let magic_bytes = hex::decode(self.magic_hex.trim()).map_err(|e| {
            AgentError::schema_invalid(
                format!("invalid hex in format `{}` magic_hex: {e}", self.id),
                None,
                Some("Provide even-length lowercase/uppercase hex in magic_hex.".to_owned()),
            )
        })?;
        let magic_mask = match &self.magic_mask_hex {
            Some(mask_hex) => Some(hex::decode(mask_hex.trim()).map_err(|e| {
                AgentError::schema_invalid(
                    format!("invalid hex in format `{}` magic_mask_hex: {e}", self.id),
                    None,
                    Some("Provide hex matching magic_bytes length in magic_mask_hex.".to_owned()),
                )
            })?),
            None => None,
        };
        if self.max_bit_depth == 0 || self.max_bit_depth > 32 {
            return Err(AgentError::schema_invalid(
                format!(
                    "format `{}` max_bit_depth {} must be in 1..=32",
                    self.id, self.max_bit_depth
                ),
                None,
                None,
            ));
        }
        let probe = FormatProbe::new(
            self.id.clone(),
            self.mime_type.clone(),
            self.extensions.clone(),
            self.magic_offset,
            magic_bytes,
            magic_mask,
        )
        .map_err(AgentError::from)?;

        Ok(CodecInfo {
            id: self.id.clone(),
            display_name: self.display_name.clone(),
            probe,
            capabilities: DecodeCapabilities {
                seek_tier: self.seek_tier,
                supports_roi: self.supports_roi,
                supports_streaming: self.supports_streaming,
                max_bit_depth: self.max_bit_depth,
                ..DecodeCapabilities::default()
            },
            can_decode: self.can_decode,
            can_encode: self.can_encode,
            priority: self.priority,
            origin: CodecOrigin::DataConfig,
        })
    }
}

/// Optional multi-entry TOML/JSON bundle loadable via `--config`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HotConfigBundle {
    #[serde(default)]
    pub cameras: Vec<CameraProfile>,
    #[serde(default)]
    pub formats: Vec<DataFormatConfig>,
    #[serde(default)]
    pub budget: Option<BudgetOverrides>,
}

/// Summary of a hot-loaded config artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LoadedConfigSummary {
    pub path: String,
    pub cameras_loaded: usize,
    pub formats_loaded: usize,
    pub budget_updated: bool,
}

/// Shared execution context combining [`ImgContext`] and hot-loaded [`CameraRegistry`] + configs.
#[derive(Debug, Clone)]
pub struct AgentContext {
    img: ImgContext,
    cameras: CameraRegistry,
    loaded_configs: Vec<LoadedConfigSummary>,
}

impl AgentContext {
    /// Construct an [`AgentContext`] from `budget` with built-in codecs, ops, and camera defaults.
    pub fn new(budget: ResourceBudget) -> AgentResult<Self> {
        let mut img = ImgContext::new(budget).map_err(AgentError::from)?;
        crate::style::register_agent_style_ops(img.ops_mut())?;
        let cameras = CameraRegistry::with_builtin_defaults().map_err(AgentError::from)?;
        Ok(Self {
            img,
            cameras,
            loaded_configs: Vec::new(),
        })
    }

    /// Construct an [`AgentContext`] from [`BudgetOverrides`] and zero or more `--config` paths.
    pub fn from_overrides_and_configs(
        overrides: &BudgetOverrides,
        config_paths: &[PathBuf],
    ) -> AgentResult<Self> {
        let mut budget = ResourceBudget::default();
        overrides.apply_to(&mut budget)?;
        let mut ctx = Self::new(budget)?;
        for path in config_paths {
            ctx.load_config_path(path)?;
        }
        // Re-apply explicit CLI/env overrides so they always win over bundle defaults,
        // including restoring `max_total_bytes` if a bundle elevated it above default.
        if *overrides != BudgetOverrides::default() {
            let mut merged = ctx.budget().clone();
            if overrides.max_mem.is_some() {
                merged.max_total_bytes = ResourceBudget::default().max_total_bytes;
            }
            overrides.apply_to(&mut merged)?;
            ctx.rebuild_with_budget(merged)?;
        }
        Ok(ctx)
    }

    /// Construct with default [`ResourceBudget`].
    pub fn default_context() -> AgentResult<Self> {
        Self::new(ResourceBudget::default())
    }

    /// Return a cloned [`AgentContext`] with a new validated [`ResourceBudget`], preserving
    /// hot-loaded camera profiles and codec registrations.
    pub fn with_budget(&self, budget: ResourceBudget) -> AgentResult<Self> {
        budget.validate().map_err(AgentError::from)?;
        let mut cloned = self.clone();
        cloned.rebuild_with_budget(budget)?;
        Ok(cloned)
    }

    #[inline]
    pub fn img(&self) -> &ImgContext {
        &self.img
    }

    #[inline]
    pub fn img_mut(&mut self) -> &mut ImgContext {
        &mut self.img
    }

    #[inline]
    pub fn budget(&self) -> &ResourceBudget {
        self.img.budget()
    }

    #[inline]
    pub fn codecs(&self) -> &CodecRegistry {
        self.img.codecs()
    }

    #[inline]
    pub fn ops(&self) -> &OpRegistry {
        self.img.ops()
    }

    #[inline]
    pub fn cameras(&self) -> &CameraRegistry {
        &self.cameras
    }

    #[inline]
    pub fn backend(&self) -> CpuBackend {
        self.img.backend()
    }

    #[inline]
    pub fn loaded_configs(&self) -> &[LoadedConfigSummary] {
        &self.loaded_configs
    }

    /// Hot-load a `.toml`/`.json` camera profile, format config, config bundle, or config directory.
    pub fn load_config_path(&mut self, path: &Path) -> AgentResult<LoadedConfigSummary> {
        if !path.exists() {
            return Err(AgentError::io(
                format!("config path `{}` does not exist", path.display()),
                false,
            ));
        }
        if path.is_dir() {
            return self.load_config_dir(path);
        }
        let raw = read_to_string_capped(path, MAX_CONFIG_FILE_BYTES)?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        let mut seen_formats = HashSet::new();
        let summary = match ext.as_deref() {
            Some("json") => {
                self.load_json_config_str(&path.display().to_string(), &raw, &mut seen_formats)?
            }
            _ => self.load_toml_config_str(&path.display().to_string(), &raw, &mut seen_formats)?,
        };
        self.loaded_configs.push(summary.clone());
        Ok(summary)
    }

    fn load_config_dir(&mut self, dir: &Path) -> AgentResult<LoadedConfigSummary> {
        let mut staged = self.clone();
        let mut total_cameras = 0usize;
        let mut total_formats = 0usize;
        let mut budget_updated = false;
        let mut seen_formats = HashSet::new();

        let cameras_dir = dir.join("cameras");
        if cameras_dir.is_dir() {
            let loaded = staged
                .cameras
                .load_dir(&cameras_dir)
                .map_err(AgentError::from)?;
            total_cameras += loaded;
        }

        let formats_dir = dir.join("formats");
        if formats_dir.is_dir() {
            for file in sorted_config_files(&formats_dir)? {
                let raw = read_to_string_capped(&file, MAX_CONFIG_FILE_BYTES)?;
                let ext = file
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(str::to_ascii_lowercase);
                let cfg = match ext.as_deref() {
                    Some("json") => {
                        serde_json::from_str::<DataFormatConfig>(&raw).map_err(|e| {
                            AgentError::schema_invalid(
                                format!("invalid format JSON `{}`: {e}", file.display()),
                                None,
                                None,
                            )
                        })?
                    }
                    _ => DataFormatConfig::from_toml_str(&raw)?,
                };
                let info = cfg.to_codec_info()?;
                record_unique_format_id(&mut seen_formats, &info.id, &file.display().to_string())?;
                staged
                    .img
                    .codecs_mut()
                    .register_or_replace(info)
                    .map_err(AgentError::from)?;
                total_formats += 1;
            }
        }

        for file in sorted_config_files(dir)? {
            let raw = read_to_string_capped(&file, MAX_CONFIG_FILE_BYTES)?;
            let ext = file
                .extension()
                .and_then(|s| s.to_str())
                .map(str::to_ascii_lowercase);
            let s = if ext.as_deref() == Some("json") {
                staged.load_json_config_str(&file.display().to_string(), &raw, &mut seen_formats)?
            } else {
                staged.load_toml_config_str(&file.display().to_string(), &raw, &mut seen_formats)?
            };
            total_cameras += s.cameras_loaded;
            total_formats += s.formats_loaded;
            budget_updated |= s.budget_updated;
        }

        let summary = LoadedConfigSummary {
            path: dir.display().to_string(),
            cameras_loaded: total_cameras,
            formats_loaded: total_formats,
            budget_updated,
        };
        staged.loaded_configs.push(summary.clone());
        *self = staged;
        Ok(summary)
    }

    fn load_toml_config_str(
        &mut self,
        label: &str,
        raw: &str,
        seen_formats: &mut HashSet<String>,
    ) -> AgentResult<LoadedConfigSummary> {
        if let Ok(profile) = CameraProfile::from_toml_str(raw) {
            self.cameras.register(profile).map_err(AgentError::from)?;
            return Ok(LoadedConfigSummary {
                path: label.to_owned(),
                cameras_loaded: 1,
                formats_loaded: 0,
                budget_updated: false,
            });
        }
        if let Ok(fmt) = DataFormatConfig::from_toml_str(raw) {
            let info = fmt.to_codec_info()?;
            record_unique_format_id(seen_formats, &info.id, label)?;
            self.img
                .codecs_mut()
                .register_or_replace(info)
                .map_err(AgentError::from)?;
            return Ok(LoadedConfigSummary {
                path: label.to_owned(),
                cameras_loaded: 0,
                formats_loaded: 1,
                budget_updated: false,
            });
        }
        let bundle: HotConfigBundle = toml::from_str(raw).map_err(|e| {
            AgentError::schema_invalid(
                format!("config `{label}` is neither a valid CameraProfile, DataFormatConfig, nor HotConfigBundle: {e}"),
                None,
                Some("Provide valid TOML matching configs/cameras/*.toml or DataFormatConfig.".to_owned()),
            )
        })?;
        self.apply_bundle(label, bundle, seen_formats)
    }

    fn load_json_config_str(
        &mut self,
        label: &str,
        raw: &str,
        seen_formats: &mut HashSet<String>,
    ) -> AgentResult<LoadedConfigSummary> {
        if let Ok(profile) = serde_json::from_str::<CameraProfile>(raw) {
            profile.validate().map_err(AgentError::from)?;
            self.cameras.register(profile).map_err(AgentError::from)?;
            return Ok(LoadedConfigSummary {
                path: label.to_owned(),
                cameras_loaded: 1,
                formats_loaded: 0,
                budget_updated: false,
            });
        }
        if let Ok(fmt) = serde_json::from_str::<DataFormatConfig>(raw) {
            let info = fmt.to_codec_info()?;
            record_unique_format_id(seen_formats, &info.id, label)?;
            self.img
                .codecs_mut()
                .register_or_replace(info)
                .map_err(AgentError::from)?;
            return Ok(LoadedConfigSummary {
                path: label.to_owned(),
                cameras_loaded: 0,
                formats_loaded: 1,
                budget_updated: false,
            });
        }
        let bundle: HotConfigBundle = serde_json::from_str(raw).map_err(|e| {
            AgentError::schema_invalid(
                format!("JSON config `{label}` is invalid: {e}"),
                None,
                Some("Provide valid JSON matching CameraProfile, DataFormatConfig, or HotConfigBundle.".to_owned()),
            )
        })?;
        self.apply_bundle(label, bundle, seen_formats)
    }

    fn apply_bundle(
        &mut self,
        label: &str,
        bundle: HotConfigBundle,
        seen_formats: &mut HashSet<String>,
    ) -> AgentResult<LoadedConfigSummary> {
        let mut staged = self.clone();
        for cam in &bundle.cameras {
            staged
                .cameras
                .register(cam.clone())
                .map_err(AgentError::from)?;
        }
        for fmt in &bundle.formats {
            let info = fmt.to_codec_info()?;
            record_unique_format_id(seen_formats, &info.id, label)?;
            staged
                .img
                .codecs_mut()
                .register_or_replace(info)
                .map_err(AgentError::from)?;
        }
        let mut budget_updated = false;
        if let Some(ref ov) = bundle.budget {
            let mut merged = staged.budget().clone();
            ov.apply_to(&mut merged)?;
            staged.rebuild_with_budget(merged)?;
            budget_updated = true;
        }
        *self = staged;
        Ok(LoadedConfigSummary {
            path: label.to_owned(),
            cameras_loaded: bundle.cameras.len(),
            formats_loaded: bundle.formats.len(),
            budget_updated,
        })
    }

    fn rebuild_with_budget(&mut self, budget: ResourceBudget) -> AgentResult<()> {
        let existing_codecs: Vec<CodecInfo> =
            self.img.codecs().list().into_iter().cloned().collect();
        let existing_ops: Vec<_> = self.img.ops().list().into_iter().cloned().collect();
        let backend = self.img.backend();
        let mut new_img = ImgContext::new(budget).map_err(AgentError::from)?;
        for info in existing_codecs {
            new_img
                .codecs_mut()
                .register_or_replace(info)
                .map_err(AgentError::from)?;
        }
        for op in existing_ops {
            new_img
                .ops_mut()
                .register_or_replace(op)
                .map_err(AgentError::from)?;
        }
        new_img.set_backend(backend);
        self.img = new_img;
        Ok(())
    }
}

fn sorted_config_files(dir: &Path) -> AgentResult<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file()
            && matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("toml" | "json")
            )
        {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

fn read_to_string_capped(path: &Path, max_bytes: u64) -> AgentResult<String> {
    let file = std::fs::File::open(path).map_err(|e| {
        AgentError::io(
            format!("failed to open config `{}`: {e}", path.display()),
            false,
        )
    })?;
    if let Ok(meta) = file.metadata()
        && meta.len() > max_bytes
    {
        return Err(AgentError::budget_exceeded(
            libimg_core::BudgetKind::BytesRead,
            max_bytes,
            meta.len(),
            None,
            format!(
                "config `{}` size {} B exceeds cap {max_bytes} B",
                path.display(),
                meta.len()
            ),
        ));
    }
    let mut limited = file.take(max_bytes.saturating_add(1));
    let mut buf = String::new();
    limited.read_to_string(&mut buf).map_err(|e| {
        AgentError::io(
            format!("failed to read config `{}`: {e}", path.display()),
            false,
        )
    })?;
    if (buf.len() as u64) > max_bytes {
        return Err(AgentError::budget_exceeded(
            libimg_core::BudgetKind::BytesRead,
            max_bytes,
            buf.len() as u64,
            None,
            format!(
                "config `{}` exceeds max read cap {max_bytes} B",
                path.display()
            ),
        ));
    }
    Ok(buf)
}
