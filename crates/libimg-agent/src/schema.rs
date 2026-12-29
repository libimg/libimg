use libimg_core::{CodecInfo, CodecOrigin, DecodeCapabilities, OpDescriptor, SeekTier};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::AgentContext;
use crate::dag::DagDocument;
use crate::error::AgentError;

/// Canonical JSON Schema Draft 2020-12 URI.
pub const DRAFT_2020_12_SCHEMA_URI: &str = "https://json-schema.org/draft/2020-12/schema";

/// Summary report returned by `libimg ops` / MCP `ops`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OpsCatalogReport {
    pub ops: Vec<OpDescriptorSummary>,
    pub codecs: Vec<CodecDescriptorSummary>,
    pub camera_profiles: Vec<String>,
}

/// Serialized operator entry for `ops` catalog output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OpDescriptorSummary {
    pub id: String,
    pub category: String,
    pub description: String,
    pub halo_radius: u32,
    pub is_fusible: bool,
    pub supports_sparse_mask: bool,
    pub origin: String,
    pub parameters: Value,
}

/// Serialized codec entry for `ops` catalog output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodecDescriptorSummary {
    pub id: String,
    pub display_name: String,
    pub mime_type: String,
    pub extensions: Vec<String>,
    pub can_decode: bool,
    pub can_encode: bool,
    pub priority: i32,
    pub origin: String,
    pub seek_tier: String,
    pub supports_roi: bool,
    pub supports_streaming: bool,
    pub max_bit_depth: u8,
}

/// Build the full catalog of registered operators, codecs, and camera profiles.
pub fn build_ops_catalog(ctx: &AgentContext, category_filter: Option<&str>) -> OpsCatalogReport {
    let ops = match category_filter {
        Some(cat) => ctx.ops().list_by_category(cat),
        None => ctx.ops().list(),
    }
    .into_iter()
    .map(op_summary)
    .collect();

    let codecs = ctx.codecs().list().into_iter().map(codec_summary).collect();

    let camera_profiles = ctx
        .cameras()
        .list()
        .into_iter()
        .map(|c| c.id.clone())
        .collect();

    OpsCatalogReport {
        ops,
        codecs,
        camera_profiles,
    }
}

/// Derive a single Draft 2020-12 JSON Schema bundle from [`libimg_core::OpRegistry::to_json_schema`],
/// [`libimg_core::CodecRegistry`], [`DagDocument`], and [`AgentError`], hoisting all `$defs` to the root
/// and stripping nested `$schema` declarations so every `#/$defs/...` reference resolves cleanly.
pub fn build_registry_json_schema(ctx: &AgentContext) -> Value {
    let mut root_defs = serde_json::Map::new();
    let mut ops_schema = ctx.ops().to_json_schema();
    crate::style::enrich_ops_json_schema(&mut ops_schema, &mut root_defs);
    let mut codecs_schema = codec_registry_to_json_schema(ctx);
    let mut dag_schema =
        serde_json::to_value(schema_for!(DagDocument)).unwrap_or_else(|_| json!({}));
    let mut error_schema =
        serde_json::to_value(schema_for!(AgentError)).unwrap_or_else(|_| json!({}));
    let mut agent_probe_schema = serde_json::to_value(schema_for!(crate::probe::AgentProbeRecord))
        .unwrap_or_else(|_| json!({}));
    let mut export_manifest_schema =
        serde_json::to_value(schema_for!(crate::export::ExportManifest))
            .unwrap_or_else(|_| json!({}));
    let mut style_fit_schema = serde_json::to_value(schema_for!(crate::style::FitStyleReport))
        .unwrap_or_else(|_| json!({}));
    let mut style_apply_schema = serde_json::to_value(schema_for!(crate::style::ApplyStyleReport))
        .unwrap_or_else(|_| json!({}));
    let mut geometry_report_schema =
        serde_json::to_value(schema_for!(crate::style::GeometryReport))
            .unwrap_or_else(|_| json!({}));

    for sub in [
        &mut ops_schema,
        &mut codecs_schema,
        &mut dag_schema,
        &mut error_schema,
        &mut agent_probe_schema,
        &mut export_manifest_schema,
        &mut style_fit_schema,
        &mut style_apply_schema,
        &mut geometry_report_schema,
    ] {
        hoist_defs_and_strip_schema(sub, &mut root_defs);
    }

    let mut bundle = json!({
        "$schema": DRAFT_2020_12_SCHEMA_URI,
        "title": "libimg Agent Registry & DAG Schema Bundle",
        "type": "object",
        "properties": {
            "ops": ops_schema,
            "codecs": codecs_schema,
            "dag": dag_schema,
            "error": error_schema,
            "agent_probe": agent_probe_schema,
            "export_manifest": export_manifest_schema,
            "style_fit": style_fit_schema,
            "style_apply": style_apply_schema,
            "geometry_report": geometry_report_schema,
        },
        "required": ["ops", "codecs", "dag", "error"],
        "additionalProperties": false
    });
    if !root_defs.is_empty()
        && let Some(obj) = bundle.as_object_mut()
    {
        obj.insert("$defs".to_owned(), Value::Object(root_defs));
    }
    bundle
}

fn hoist_defs_and_strip_schema(val: &mut Value, root_defs: &mut serde_json::Map<String, Value>) {
    if let Some(obj) = val.as_object_mut() {
        obj.remove("$schema");
        if let Some(defs_val) = obj.remove("$defs")
            && let Some(defs_obj) = defs_val.as_object()
        {
            for (k, v) in defs_obj {
                let mut cloned = v.clone();
                hoist_defs_and_strip_schema(&mut cloned, root_defs);
                root_defs.insert(k.clone(), cloned);
            }
        }
    }
}

/// Derive a Draft 2020-12 JSON Schema describing every registered codec in [`libimg_core::CodecRegistry`].
pub fn codec_registry_to_json_schema(ctx: &AgentContext) -> Value {
    let mut codec_props = serde_json::Map::new();
    for codec in ctx.codecs().list() {
        let caps = &codec.capabilities;
        codec_props.insert(
            codec.id.clone(),
            json!({
                "type": "object",
                "description": codec.display_name,
                "properties": {
                    "id": { "type": "string", "const": codec.id },
                    "mime_type": { "type": "string", "const": codec.probe.mime_type },
                    "extensions": { "type": "array", "items": { "type": "string" }, "default": codec.probe.extensions },
                    "can_decode": { "type": "boolean", "const": codec.can_decode },
                    "can_encode": { "type": "boolean", "const": codec.can_encode },
                    "priority": { "type": "integer", "const": codec.priority },
                    "origin": { "type": "string", "const": origin_str(codec.origin) },
                    "capabilities": capabilities_schema(caps),
                },
                "additionalProperties": false
            }),
        );
    }

    json!({
        "$schema": DRAFT_2020_12_SCHEMA_URI,
        "title": "libimg CodecRegistry",
        "type": "object",
        "properties": codec_props,
    })
}

fn capabilities_schema(caps: &DecodeCapabilities) -> Value {
    json!({
        "type": "object",
        "properties": {
            "seek_tier": { "type": "string", "const": seek_tier_str(caps.seek_tier) },
            "supports_roi": { "type": "boolean", "const": caps.supports_roi },
            "supports_streaming": { "type": "boolean", "const": caps.supports_streaming },
            "max_bit_depth": { "type": "integer", "const": caps.max_bit_depth },
            "shrink_scales": { "type": "integer", "const": caps.shrink_scales },
            "sparse_zero_tiles": { "type": "boolean", "const": caps.sparse_zero_tiles },
            "early_abort_scanline": { "type": "boolean", "const": caps.early_abort_scanline },
        },
        "additionalProperties": false
    })
}

fn op_summary(op: &OpDescriptor) -> OpDescriptorSummary {
    OpDescriptorSummary {
        id: op.id.clone(),
        category: op.category.clone(),
        description: op.description.clone(),
        halo_radius: op.halo_radius,
        is_fusible: op.is_fusible,
        supports_sparse_mask: op.supports_sparse_mask,
        origin: origin_str(op.origin).to_owned(),
        parameters: serde_json::to_value(&op.parameters).unwrap_or_else(|_| json!([])),
    }
}

fn codec_summary(codec: &CodecInfo) -> CodecDescriptorSummary {
    CodecDescriptorSummary {
        id: codec.id.clone(),
        display_name: codec.display_name.clone(),
        mime_type: codec.probe.mime_type.clone(),
        extensions: codec.probe.extensions.clone(),
        can_decode: codec.can_decode,
        can_encode: codec.can_encode,
        priority: codec.priority,
        origin: origin_str(codec.origin).to_owned(),
        seek_tier: seek_tier_str(codec.capabilities.seek_tier).to_owned(),
        supports_roi: codec.capabilities.supports_roi,
        supports_streaming: codec.capabilities.supports_streaming,
        max_bit_depth: codec.capabilities.max_bit_depth,
    }
}

const fn origin_str(origin: CodecOrigin) -> &'static str {
    match origin {
        CodecOrigin::Builtin => "builtin",
        CodecOrigin::DataConfig => "data_config",
        CodecOrigin::WasmPlugin => "wasm_plugin",
        CodecOrigin::NativePlugin => "native_plugin",
    }
}

pub const fn seek_tier_str(tier: SeekTier) -> &'static str {
    match tier {
        SeekTier::TierATile2D => "tier_a_tile_2d",
        SeekTier::TierAMinusGroup2D => "tier_a_minus_group_2d",
        SeekTier::TierBStrip1D => "tier_b_strip_1d",
        SeekTier::TierBMinusRestartScan => "tier_b_minus_restart_scan",
        SeekTier::TierCSequential => "tier_c_sequential",
        SeekTier::TierCMinusMultiPass => "tier_c_minus_multi_pass",
    }
}

/// Serde serializer/deserializer for [`SeekTier`] matching [`seek_tier_str`] and [`SeekTierSchema`],
/// while accepting `libimg_core`'s `tier_*2_d` spellings on input for backwards compatibility.
pub mod serde_seek_tier {
    use libimg_core::SeekTier;
    use serde::{Deserialize, Deserializer, Serializer};

    use super::seek_tier_str;

    pub fn serialize<S>(tier: &SeekTier, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(seek_tier_str(*tier))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<SeekTier, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        match raw.as_str() {
            "tier_a_tile_2d" | "tier_a_tile2_d" => Ok(SeekTier::TierATile2D),
            "tier_a_minus_group_2d" | "tier_a_minus_group2_d" => Ok(SeekTier::TierAMinusGroup2D),
            "tier_b_strip_1d" | "tier_b_strip1_d" => Ok(SeekTier::TierBStrip1D),
            "tier_b_minus_restart_scan" => Ok(SeekTier::TierBMinusRestartScan),
            "tier_c_sequential" => Ok(SeekTier::TierCSequential),
            "tier_c_minus_multi_pass" => Ok(SeekTier::TierCMinusMultiPass),
            other => Err(serde::de::Error::custom(format!(
                "unknown seek_tier `{other}`; expected one of: tier_a_tile_2d, tier_a_minus_group_2d, tier_b_strip_1d, tier_b_minus_restart_scan, tier_c_sequential, tier_c_minus_multi_pass"
            ))),
        }
    }
}

/// JSON Schema proxy for [`libimg_core::SeekTier`] matching [`seek_tier_str`].
#[derive(JsonSchema)]
pub enum SeekTierSchema {
    #[schemars(rename = "tier_a_tile_2d")]
    TierATile2D,
    #[schemars(rename = "tier_a_minus_group_2d")]
    TierAMinusGroup2D,
    #[schemars(rename = "tier_b_strip_1d")]
    TierBStrip1D,
    #[schemars(rename = "tier_b_minus_restart_scan")]
    TierBMinusRestartScan,
    #[schemars(rename = "tier_c_sequential")]
    TierCSequential,
    #[schemars(rename = "tier_c_minus_multi_pass")]
    TierCMinusMultiPass,
}

/// JSON Schema proxy for [`libimg_io::IoSnapshot`].
#[derive(JsonSchema)]
pub struct IoSnapshotSchema {
    pub bytes_read: u64,
    pub range_requests: u64,
    pub backward_seeks: u64,
    pub coalesced_spans: u64,
    pub wasted_gap_bytes: u64,
}

/// JSON Schema proxy for [`libimg_core::ImageSpec`].
#[derive(JsonSchema)]
pub struct ImageSpecSchema {
    pub width: u32,
    pub height: u32,
    pub format: Value,
    pub color: Value,
    pub tile_grid: Option<Value>,
    pub frame_count: u32,
    pub has_gain_map: bool,
}
