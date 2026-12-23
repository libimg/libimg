use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::{ImgError, ImgResult};

/// Six-tier bitstream parallelism and random-access classification (`specs/architecture.md` §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeekTier {
    /// True 2D spatial tile random access (`O(hit tiles)` range reads).
    TierATile2D,
    /// Group-based 2D access with border halo or prerequisite global header.
    TierAMinusGroup2D,
    /// 1D strip/scanline indexed access (horizontal or vertical strips).
    TierBStrip1D,
    /// Restart-marker indexed entropy scan (e.g., JPEG DRI RST0..RST7).
    TierBMinusRestartScan,
    /// Single-pass sequential stream (`StreamSource` compatible).
    TierCSequential,
    /// Sequential multi-pass stream (requires buffering or full fetch).
    TierCMinusMultiPass,
}

impl SeekTier {
    /// Whether this tier supports 2D spatial sub-tile range seeking.
    #[inline]
    pub const fn supports_spatial_tile_seek(self) -> bool {
        matches!(self, Self::TierATile2D | Self::TierAMinusGroup2D)
    }

    /// Whether random seeking is required (i.e. not pure sequential streaming).
    #[inline]
    pub const fn requires_seekable_source(self) -> bool {
        !matches!(self, Self::TierCSequential)
    }
}

/// Per-instance bitstream decoding capabilities probed from container headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DecodeCapabilities {
    pub seek_tier: SeekTier,
    /// `(cols, rows)` normalized to `None` when `cols * rows <= 1`.
    pub tile_grid: Option<(u32, u32)>,
    pub tile_shape: Option<(u32, u32)>,
    pub supports_roi: bool,
    pub supports_streaming: bool,
    pub max_bit_depth: u8,
    pub subband_parallelism: u16,
    pub shrink_scales: u8,
    pub sparse_zero_tiles: bool,
    pub early_abort_scanline: bool,
    pub min_working_set_bytes: u64,
}

impl Default for DecodeCapabilities {
    fn default() -> Self {
        Self {
            seek_tier: SeekTier::TierCSequential,
            tile_grid: None,
            tile_shape: None,
            supports_roi: false,
            supports_streaming: true,
            max_bit_depth: 8,
            subband_parallelism: 1,
            shrink_scales: 1,
            sparse_zero_tiles: false,
            early_abort_scanline: true,
            min_working_set_bytes: 0,
        }
    }
}

impl DecodeCapabilities {
    /// Normalize `tile_grid` so `1x1` or zero-area grids become `None` (no 2D sub-tile seek).
    #[must_use]
    pub fn with_normalized_tile_grid(mut self, cols: u32, rows: u32) -> Self {
        let total = u64::from(cols).saturating_mul(u64::from(rows));
        self.tile_grid = if total > 1 { Some((cols, rows)) } else { None };
        self
    }
}

/// Declarative magic-byte probe rule for identifying a container or format at byte offset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatProbe {
    pub format_id: String,
    pub mime_type: String,
    pub extensions: Vec<String>,
    pub magic_offset: u64,
    pub magic_bytes: Vec<u8>,
    pub magic_mask: Option<Vec<u8>>,
}

impl FormatProbe {
    /// Construct a validated [`FormatProbe`].
    pub fn new(
        format_id: impl Into<String>,
        mime_type: impl Into<String>,
        extensions: Vec<String>,
        magic_offset: u64,
        magic_bytes: Vec<u8>,
        magic_mask: Option<Vec<u8>>,
    ) -> ImgResult<Self> {
        let probe = Self {
            format_id: format_id.into(),
            mime_type: mime_type.into(),
            extensions,
            magic_offset,
            magic_bytes,
            magic_mask,
        };
        probe.validate()?;
        Ok(probe)
    }

    /// Validate `format_id`, non-empty `magic_bytes`, and matching `magic_mask` length.
    pub fn validate(&self) -> ImgResult<()> {
        if self.format_id.trim().is_empty() {
            return Err(ImgError::malformed("format_id cannot be empty", None));
        }
        if self.magic_bytes.is_empty() {
            return Err(ImgError::malformed(
                "FormatProbe requires non-empty magic_bytes",
                None,
            ));
        }
        if let Some(ref mask) = self.magic_mask
            && mask.len() != self.magic_bytes.len()
        {
            return Err(ImgError::malformed_bounds(
                "FormatProbe magic_mask length must equal magic_bytes length",
                None,
                self.magic_bytes.len() as u64,
                mask.len() as u64,
            ));
        }
        Ok(())
    }

    /// Match this probe against a file header slice without panicking or overflowing.
    pub fn matches(&self, head: &[u8]) -> bool {
        if self.magic_bytes.is_empty() {
            return false;
        }
        let Ok(start) = usize::try_from(self.magic_offset) else {
            return false;
        };
        let Some(end) = start.checked_add(self.magic_bytes.len()) else {
            return false;
        };
        let Some(window) = head.get(start..end) else {
            return false;
        };
        match &self.magic_mask {
            Some(mask) if mask.len() == self.magic_bytes.len() => window
                .iter()
                .zip(&self.magic_bytes)
                .zip(mask)
                .all(|((&b, &expected), &m)| (b & m) == (expected & m)),
            Some(_) => false,
            None => window == self.magic_bytes.as_slice(),
        }
    }
}

/// Origin of a registered codec or operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodecOrigin {
    Builtin,
    DataConfig,
    WasmPlugin,
    NativePlugin,
}

/// Metadata and capability descriptor for a registered image codec.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodecInfo {
    pub id: String,
    pub display_name: String,
    pub probe: FormatProbe,
    pub capabilities: DecodeCapabilities,
    pub can_decode: bool,
    pub can_encode: bool,
    pub priority: i32,
    pub origin: CodecOrigin,
}

/// Typed operator parameter kind (strictly typed — zero mini-DSL expression strings).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpParameterKind {
    Bool {
        default: bool,
    },
    Int {
        min: i64,
        max: i64,
        default: i64,
    },
    Float {
        min: f64,
        max: f64,
        default: f64,
    },
    Enum {
        variants: Vec<String>,
        default: String,
    },
    String {
        default: String,
    },
}

/// Schema entry for a single operator parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpParameterSchema {
    pub name: String,
    pub description: String,
    pub required: bool,
    pub kind: OpParameterKind,
}

/// Declarative descriptor for a built-in or plugin image operator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpDescriptor {
    pub id: String,
    pub category: String,
    pub description: String,
    pub parameters: Vec<OpParameterSchema>,
    pub halo_radius: u32,
    pub is_fusible: bool,
    pub supports_sparse_mask: bool,
    pub origin: CodecOrigin,
}

/// Runtime-extensible codec registry keyed by codec `id`.
#[derive(Debug, Clone, Default)]
pub struct CodecRegistry {
    codecs: BTreeMap<String, CodecInfo>,
}

impl CodecRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a new codec, rejecting empty IDs, invalid probes, or duplicate registrations.
    pub fn register(&mut self, info: CodecInfo) -> ImgResult<()> {
        if info.id.trim().is_empty() {
            return Err(ImgError::malformed("codec id cannot be empty", None));
        }
        info.probe.validate()?;
        if self.codecs.contains_key(&info.id) {
            return Err(ImgError::malformed(
                format!("codec '{}' is already registered", info.id),
                None,
            ));
        }
        self.codecs.insert(info.id.clone(), info);
        Ok(())
    }

    /// Register or replace an existing codec entry after validating ID and probe.
    pub fn register_or_replace(&mut self, info: CodecInfo) -> ImgResult<()> {
        if info.id.trim().is_empty() {
            return Err(ImgError::malformed("codec id cannot be empty", None));
        }
        info.probe.validate()?;
        self.codecs.insert(info.id.clone(), info);
        Ok(())
    }

    /// Unregister a codec by ID.
    pub fn unregister(&mut self, id: &str) -> Option<CodecInfo> {
        self.codecs.remove(id)
    }

    /// Look up a codec by ID.
    pub fn get(&self, id: &str) -> Option<&CodecInfo> {
        self.codecs.get(id)
    }

    /// List all registered codecs sorted by descending priority, then ID.
    pub fn list(&self) -> Vec<&CodecInfo> {
        let mut items: Vec<&CodecInfo> = self.codecs.values().collect();
        items.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.id.cmp(&b.id)));
        items
    }

    /// Probe header bytes and return matching codecs ordered by descending priority.
    pub fn probe_bytes(&self, head: &[u8]) -> Vec<&CodecInfo> {
        let mut matches: Vec<&CodecInfo> = self
            .codecs
            .values()
            .filter(|c| c.probe.matches(head))
            .collect();
        matches.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.id.cmp(&b.id)));
        matches
    }

    /// Find codecs matching a case-insensitive file extension (without leading dot).
    pub fn find_by_extension(&self, ext: &str) -> Vec<&CodecInfo> {
        let needle = ext.trim_start_matches('.').to_ascii_lowercase();
        let mut matches: Vec<&CodecInfo> = self
            .codecs
            .values()
            .filter(|c| {
                c.probe
                    .extensions
                    .iter()
                    .any(|e| e.to_ascii_lowercase() == needle)
            })
            .collect();
        matches.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.id.cmp(&b.id)));
        matches
    }
}

/// Runtime-extensible operator registry with zero mini-DSL and Draft 2020-12 JSON Schema export.
#[derive(Debug, Clone, Default)]
pub struct OpRegistry {
    ops: BTreeMap<String, OpDescriptor>,
}

impl OpRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a typed operator descriptor, validating IDs, parameter constraints, and uniqueness.
    pub fn register(&mut self, desc: OpDescriptor) -> ImgResult<()> {
        Self::validate_descriptor(&desc)?;
        if self.ops.contains_key(&desc.id) {
            return Err(ImgError::malformed(
                format!("op '{}' is already registered", desc.id),
                None,
            ));
        }
        self.ops.insert(desc.id.clone(), desc);
        Ok(())
    }

    /// Register or replace a typed operator descriptor after validation.
    pub fn register_or_replace(&mut self, desc: OpDescriptor) -> ImgResult<()> {
        Self::validate_descriptor(&desc)?;
        self.ops.insert(desc.id.clone(), desc);
        Ok(())
    }

    fn validate_descriptor(desc: &OpDescriptor) -> ImgResult<()> {
        if desc.id.trim().is_empty() {
            return Err(ImgError::malformed("op id cannot be empty", None));
        }
        let mut seen_params = HashSet::with_capacity(desc.parameters.len());
        for param in &desc.parameters {
            if param.name.trim().is_empty() {
                return Err(ImgError::malformed(
                    format!("op '{}' contains parameter with empty name", desc.id),
                    None,
                ));
            }
            if !seen_params.insert(param.name.as_str()) {
                return Err(ImgError::malformed(
                    format!(
                        "op '{}' contains duplicate parameter name '{}'",
                        desc.id, param.name
                    ),
                    None,
                ));
            }
            match &param.kind {
                OpParameterKind::Int { min, max, default }
                    if min > max || default < min || default > max =>
                {
                    return Err(ImgError::malformed(
                        format!("invalid int range for parameter '{}'", param.name),
                        None,
                    ));
                }
                OpParameterKind::Float { min, max, default }
                    if !min.is_finite()
                        || !max.is_finite()
                        || !default.is_finite()
                        || min > max
                        || default < min
                        || default > max =>
                {
                    return Err(ImgError::malformed(
                        format!("invalid float range for parameter '{}'", param.name),
                        None,
                    ));
                }
                OpParameterKind::Enum { variants, default }
                    if variants.is_empty() || !variants.contains(default) =>
                {
                    return Err(ImgError::malformed(
                        format!(
                            "invalid enum variants/default for parameter '{}'",
                            param.name
                        ),
                        None,
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Unregister an operator by ID.
    pub fn unregister(&mut self, id: &str) -> Option<OpDescriptor> {
        self.ops.remove(id)
    }

    /// Look up an operator by ID.
    pub fn get(&self, id: &str) -> Option<&OpDescriptor> {
        self.ops.get(id)
    }

    /// List all operators sorted by ID.
    pub fn list(&self) -> Vec<&OpDescriptor> {
        self.ops.values().collect()
    }

    /// List operators matching a category.
    pub fn list_by_category(&self, category: &str) -> Vec<&OpDescriptor> {
        self.ops
            .values()
            .filter(|op| op.category == category)
            .collect()
    }

    /// Export all registered operator schemas as Draft 2020-12 JSON Schema descriptors.
    pub fn to_json_schema(&self) -> serde_json::Value {
        let mut ops_map = serde_json::Map::new();
        for (id, op) in &self.ops {
            let mut props = serde_json::Map::new();
            let mut required = Vec::new();
            for p in &op.parameters {
                if p.required {
                    required.push(serde_json::Value::String(p.name.clone()));
                }
                let schema_val = match &p.kind {
                    OpParameterKind::Bool { default } => {
                        json!({"type": "boolean", "default": default, "description": p.description})
                    }
                    OpParameterKind::Int { min, max, default } => {
                        json!({"type": "integer", "minimum": min, "maximum": max, "default": default, "description": p.description})
                    }
                    OpParameterKind::Float { min, max, default } => {
                        json!({"type": "number", "minimum": min, "maximum": max, "default": default, "description": p.description})
                    }
                    OpParameterKind::Enum { variants, default } => {
                        json!({"type": "string", "enum": variants, "default": default, "description": p.description})
                    }
                    OpParameterKind::String { default } => {
                        json!({"type": "string", "default": default, "description": p.description})
                    }
                };
                props.insert(p.name.clone(), schema_val);
            }
            ops_map.insert(
                id.clone(),
                json!({
                    "type": "object",
                    "description": op.description,
                    "properties": props,
                    "required": required,
                    "additionalProperties": false,
                    "x-libimg-category": op.category,
                    "x-libimg-halo-radius": op.halo_radius,
                    "x-libimg-fusible": op.is_fusible,
                    "x-libimg-sparse-mask": op.supports_sparse_mask,
                }),
            );
        }
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "libimg OpRegistry",
            "type": "object",
            "properties": ops_map,
        })
    }
}
