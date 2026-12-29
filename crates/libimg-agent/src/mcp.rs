use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};

use libimg_core::BudgetKind;
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use libimg_ops::DEFAULT_FIT_LUT_SIZE;

use crate::config::{AgentContext, BudgetOverrides};
use crate::dag::{DagDocument, MAX_DAG_FILE_BYTES};
use crate::diff::diff_paths;
use crate::error::{AgentError, AgentResult};
use crate::planner::dry_run_path;
use crate::probe::{AgentProbeOptions, ProbeOptions, probe_agent_paths, probe_path_with_options};
use crate::runner::{MAX_PREVIEW_INLINE_BYTES, convert_path, preview_path, run_dag_path};
use crate::schema::{build_ops_catalog, build_registry_json_schema};
use crate::style::{
    ApplyModeArg, ApplyStyleRequest, FitStylePair, FitStyleRequest, GeometrySpec, StyleOverrides,
    StyleProfileFormat, apply_style_path, fit_style_paths, geometry_path,
};

/// Strict upper bound on a single MCP JSON-RPC response line (`256 KiB`).
pub const MAX_MCP_RESPONSE_BYTES: usize = 256 * 1024;
/// Strict upper bound on a single MCP JSON-RPC request line (`16 MiB`).
pub const MAX_MCP_REQUEST_BYTES: usize = MAX_DAG_FILE_BYTES as usize;
const MAX_ECHOED_ID_BYTES: usize = 1024;
const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: Option<String>,
    #[serde(default, deserialize_with = "deserialize_present_opt")]
    id: Option<Option<Value>>,
    method: String,
    #[serde(default)]
    params: Option<Value>,
}

fn deserialize_present_opt<'de, D>(deserializer: D) -> Result<Option<Option<Value>>, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<Value>::deserialize(deserializer).map(Some)
}

#[derive(Debug, Deserialize, JsonSchema)]
struct BudgetArgs {
    max_width: Option<u32>,
    max_height: Option<u32>,
    max_mem: Option<u64>,
    max_bytes_read: Option<u64>,
    timeout_ms: Option<u64>,
}

impl BudgetArgs {
    fn clamp_into(&self, base: &AgentContext) -> AgentResult<AgentContext> {
        if self.max_width.is_none()
            && self.max_height.is_none()
            && self.max_mem.is_none()
            && self.max_bytes_read.is_none()
            && self.timeout_ms.is_none()
        {
            return Ok(base.clone());
        }
        let ov = BudgetOverrides {
            max_width: self.max_width.map(|v| v.min(base.budget().max_width)),
            max_height: self.max_height.map(|v| v.min(base.budget().max_height)),
            max_mem: self.max_mem.map(|v| v.min(base.budget().max_live_bytes)),
            max_bytes_read: self
                .max_bytes_read
                .map(|v| v.min(base.budget().max_bytes_read)),
            timeout_ms: self.timeout_ms.map(|v| v.min(base.budget().max_wall_ms)),
        };
        let mut merged = base.budget().clone();
        ov.apply_to(&mut merged)?;
        base.with_budget(merged)
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ProbeToolArgs {
    path: String,
    #[serde(default)]
    extra_paths: Vec<String>,
    #[serde(default)]
    exif: bool,
    #[serde(default)]
    icc: bool,
    #[serde(default)]
    xmp: bool,
    #[serde(default)]
    previews: bool,
    #[serde(default)]
    agent: bool,
    #[serde(default)]
    no_cull: bool,
    #[serde(default)]
    no_cluster: bool,
    #[serde(flatten)]
    budget: BudgetArgs,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct OpsToolArgs {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    json_schema: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct PlanToolArgs {
    dag: DagDocument,
    #[serde(default)]
    input: Option<String>,
    #[serde(flatten)]
    budget: BudgetArgs,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct RunToolArgs {
    dag: DagDocument,
    #[serde(default)]
    input: Option<String>,
    #[serde(default)]
    output: Option<String>,
    #[serde(default)]
    format: Option<String>,
    #[serde(flatten)]
    budget: BudgetArgs,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ConvertToolArgs {
    input: String,
    output: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(flatten)]
    budget: BudgetArgs,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct PreviewToolArgs {
    input: String,
    #[serde(default)]
    output: Option<String>,
    #[serde(default = "default_preview_edge")]
    max_edge: u32,
    #[serde(default)]
    format: Option<String>,
    #[serde(default = "default_inline_base64")]
    inline_base64: bool,
    #[serde(flatten)]
    budget: BudgetArgs,
}

fn default_preview_edge() -> u32 {
    256
}

fn default_inline_base64() -> bool {
    true
}

#[derive(Debug, Deserialize, JsonSchema)]
struct DiffToolArgs {
    left: String,
    right: String,
    #[serde(default)]
    abs_tol: f64,
    #[serde(flatten)]
    budget: BudgetArgs,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct StylePairToolArg {
    raw: String,
    target: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct FitStyleToolArgs {
    pairs: Vec<StylePairToolArg>,
    output: String,
    #[serde(default)]
    profile_format: Option<StyleProfileFormat>,
    #[serde(default)]
    cube: Option<String>,
    #[serde(default)]
    dcp: Option<String>,
    #[serde(default)]
    camera_profile: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default = "default_fit_lut_size")]
    lut_size: usize,
    #[serde(default = "default_true")]
    fit_spatial: bool,
    #[serde(default)]
    grain_seed: u32,
    #[serde(default)]
    mode: Option<ApplyModeArg>,
    #[serde(flatten)]
    budget: BudgetArgs,
}

const fn default_fit_lut_size() -> usize {
    DEFAULT_FIT_LUT_SIZE
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ApplyStyleToolArgs {
    input: String,
    output: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    cube: Option<String>,
    #[serde(default)]
    dcp: Option<String>,
    #[serde(default)]
    camera_profile: Option<String>,
    #[serde(default)]
    mode: Option<ApplyModeArg>,
    #[serde(flatten)]
    overrides: StyleOverrides,
    #[serde(flatten)]
    geometry: GeometrySpec,
    #[serde(flatten)]
    budget: BudgetArgs,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct GeometryToolArgs {
    input: String,
    output: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(flatten)]
    geometry: GeometrySpec,
    #[serde(flatten)]
    budget: BudgetArgs,
}

const BUDGET_FIELD_NAMES: &[&str] = &[
    "max_width",
    "max_height",
    "max_mem",
    "max_bytes_read",
    "timeout_ms",
];

#[derive(Debug, Serialize)]
struct ToolDescriptor {
    name: &'static str,
    description: &'static str,
    #[serde(rename = "inputSchema")]
    input_schema: Value,
}

/// Run the synchronous JSON-RPC 2.0 MCP server over `reader` and `writer`.
pub fn run_mcp_stdio(
    ctx: &AgentContext,
    mut reader: impl BufRead,
    mut writer: impl Write,
) -> AgentResult<()> {
    let mut raw_buf = Vec::new();
    loop {
        raw_buf.clear();
        let n = reader
            .by_ref()
            .take((MAX_MCP_REQUEST_BYTES as u64).saturating_add(1))
            .read_until(b'\n', &mut raw_buf)
            .map_err(|e| AgentError::io(format!("MCP stdin read error: {e}"), false))?;
        if n == 0 {
            break;
        }
        if raw_buf.len() > MAX_MCP_REQUEST_BYTES {
            if !raw_buf.ends_with(b"\n") {
                let mut discard = Vec::new();
                while discard.last() != Some(&b'\n') {
                    discard.clear();
                    let m = reader
                        .by_ref()
                        .take(64 * 1024)
                        .read_until(b'\n', &mut discard)
                        .map_err(|e| {
                            AgentError::io(format!("MCP stdin drain error: {e}"), false)
                        })?;
                    if m == 0 {
                        break;
                    }
                }
            }
            let resp = jsonrpc_error(
                Value::Null,
                -32600,
                &format!("Invalid Request: request line exceeds {MAX_MCP_REQUEST_BYTES} byte cap"),
                None,
            );
            write_line(&mut writer, &resp)?;
            continue;
        }

        let line = match std::str::from_utf8(&raw_buf) {
            Ok(s) => s,
            Err(err) => {
                let resp = jsonrpc_error(
                    Value::Null,
                    -32700,
                    &format!("Parse error: invalid UTF-8: {err}"),
                    None,
                );
                write_line(&mut writer, &resp)?;
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Validate via `serde_json::Value` first so unknown top-level fields
        // obey the same numeric-range and recursion-depth limits as known
        // fields (rather than being skipped by `IgnoredAny`), and enforce
        // JSON-RPC 2.0 §4 so positional JSON arrays cannot deserialize into
        // `JsonRpcRequest` via `visit_seq`.
        let raw_val: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let resp = jsonrpc_error(Value::Null, -32700, &format!("Parse error: {err}"), None);
                write_line(&mut writer, &resp)?;
                continue;
            }
        };
        if !raw_val.is_object() {
            let resp = jsonrpc_error(
                Value::Null,
                -32600,
                "Invalid Request: JSON-RPC request must be a JSON object",
                None,
            );
            write_line(&mut writer, &resp)?;
            continue;
        }
        drop(raw_val);

        // Re-parse `trimmed` (not `raw_val`) to preserve duplicate-key
        // rejection on `JsonRpcRequest`'s top-level fields.
        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(err) => {
                let resp = jsonrpc_error(Value::Null, -32700, &format!("Parse error: {err}"), None);
                write_line(&mut writer, &resp)?;
                continue;
            }
        };

        // JSON-RPC notifications (omitted `id`, or `notifications/*`) must not produce responses.
        // Explicit `"id": null` IS a request and must receive a response.
        if req.id.is_none() || req.method.starts_with("notifications/") {
            continue;
        }
        let id = sanitize_id(req.id.flatten().unwrap_or(Value::Null));
        if req.jsonrpc.as_deref() != Some("2.0") {
            let detail = match req.jsonrpc {
                Some(ref v) => {
                    let preview: String = v.chars().take(64).collect();
                    format!("Invalid Request: unsupported jsonrpc version `{preview}`")
                }
                None => "Invalid Request: missing required `jsonrpc: \"2.0\"` field".to_owned(),
            };
            let resp = jsonrpc_error(id, -32600, &detail, None);
            write_line(&mut writer, &resp)?;
            continue;
        }
        let resp = handle_request(ctx, id, &req.method, req.params);
        write_line(&mut writer, &resp)?;
    }
    Ok(())
}

fn handle_request(ctx: &AgentContext, id: Value, method: &str, params: Option<Value>) -> Value {
    match method {
        "initialize" => jsonrpc_ok(
            id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "libimg-mcp",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }),
        ),
        "ping" => jsonrpc_ok(id, json!({})),
        "tools/list" => jsonrpc_ok(id, json!({ "tools": tool_descriptors() })),
        "tools/call" => handle_tools_call(ctx, id, params),
        other => jsonrpc_error(id, -32601, &format!("Method not found: `{other}`"), None),
    }
}

fn handle_tools_call(ctx: &AgentContext, id: Value, params: Option<Value>) -> Value {
    let Some(params_val) = params else {
        return jsonrpc_error(id, -32602, "Missing params for tools/call", None);
    };
    let name = match params_val.get("name").and_then(Value::as_str) {
        Some(n) => n,
        None => return jsonrpc_error(id, -32602, "Missing string `params.name`", None),
    };
    let args = params_val
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));

    let outcome = dispatch_tool(ctx, name, args);
    match outcome {
        Ok(payload) => build_tool_result(id, payload, false),
        Err(err) => {
            let err_val =
                serde_json::to_value(&err).unwrap_or_else(|_| json!({ "message": err.message }));
            build_tool_result(id, err_val, true)
        }
    }
}

fn dispatch_tool(ctx: &AgentContext, name: &str, args: Value) -> AgentResult<Value> {
    match name {
        "probe" => {
            const MAX_MCP_PROBE_PATHS: usize = 512;
            let parsed: ProbeToolArgs = parse_args("probe", args)?;
            let total_paths = 1usize.saturating_add(parsed.extra_paths.len());
            if total_paths > MAX_MCP_PROBE_PATHS {
                return Err(AgentError::budget_exceeded(
                    BudgetKind::Frames,
                    MAX_MCP_PROBE_PATHS as u64,
                    total_paths as u64,
                    None,
                    format!(
                        "MCP probe accepts at most {MAX_MCP_PROBE_PATHS} paths per call, got {total_paths}"
                    ),
                ));
            }
            let call_ctx = parsed.budget.clamp_into(ctx)?;
            if parsed.agent {
                let mut paths = Vec::with_capacity(1 + parsed.extra_paths.len());
                paths.push(PathBuf::from(&parsed.path));
                paths.extend(parsed.extra_paths.iter().map(PathBuf::from));
                let opts = AgentProbeOptions {
                    include_icc: parsed.icc,
                    include_xmp: parsed.xmp,
                    compute_cull: !parsed.no_cull,
                    cluster: !parsed.no_cluster,
                    ..AgentProbeOptions::default()
                };
                let records = probe_agent_paths(&paths, &opts, &call_ctx)?;
                to_value("probe", records)
            } else {
                let opts = ProbeOptions {
                    exif: parsed.exif,
                    icc: parsed.icc,
                    xmp: parsed.xmp,
                    previews: parsed.previews,
                };
                if parsed.extra_paths.is_empty() {
                    let report = probe_path_with_options(Path::new(&parsed.path), opts, &call_ctx)?;
                    to_value("probe", report)
                } else {
                    let mut paths = Vec::with_capacity(1 + parsed.extra_paths.len());
                    paths.push(PathBuf::from(&parsed.path));
                    paths.extend(parsed.extra_paths.iter().map(PathBuf::from));
                    paths.sort_by(|a, b| {
                        a.to_string_lossy()
                            .cmp(&b.to_string_lossy())
                            .then_with(|| a.cmp(b))
                    });
                    let mut reports = Vec::with_capacity(paths.len());
                    for p in &paths {
                        reports.push(probe_path_with_options(p, opts, &call_ctx)?);
                    }
                    to_value("probe", reports)
                }
            }
        }
        "ops" => {
            let parsed: OpsToolArgs = parse_args("ops", args)?;
            if parsed.json_schema {
                Ok(build_registry_json_schema(ctx))
            } else {
                let report = build_ops_catalog(ctx, parsed.kind.as_deref());
                to_value("ops", report)
            }
        }
        "plan" => {
            let parsed: PlanToolArgs = parse_args("plan", args)?;
            let call_ctx = parsed.budget.clamp_into(ctx)?;
            let report = dry_run_path(
                &parsed.dag,
                parsed.input.as_deref().map(Path::new),
                &call_ctx,
            )?;
            to_value("plan", report)
        }
        "run" => {
            let parsed: RunToolArgs = parse_args("run", args)?;
            let call_ctx = parsed.budget.clamp_into(ctx)?;
            let report = run_dag_path(
                &parsed.dag,
                parsed.input.as_deref().map(Path::new),
                parsed.output.as_deref().map(Path::new),
                parsed.format.as_deref(),
                &call_ctx,
            )?;
            to_value("run", report)
        }
        "convert" => {
            let parsed: ConvertToolArgs = parse_args("convert", args)?;
            let call_ctx = parsed.budget.clamp_into(ctx)?;
            let report = convert_path(
                Path::new(&parsed.input),
                Path::new(&parsed.output),
                parsed.format.as_deref(),
                &call_ctx,
            )?;
            to_value("convert", report)
        }
        "preview" => {
            let parsed: PreviewToolArgs = parse_args("preview", args)?;
            let call_ctx = parsed.budget.clamp_into(ctx)?;
            let report = preview_path(
                Path::new(&parsed.input),
                parsed.output.as_deref().map(Path::new),
                parsed.max_edge,
                parsed.format.as_deref(),
                parsed.inline_base64,
                Some(MAX_PREVIEW_INLINE_BYTES),
                &call_ctx,
            )?;
            to_value("preview", report)
        }
        "diff" => {
            let parsed: DiffToolArgs = parse_args("diff", args)?;
            let call_ctx = parsed.budget.clamp_into(ctx)?;
            let report = diff_paths(
                Path::new(&parsed.left),
                Path::new(&parsed.right),
                parsed.abs_tol,
                &call_ctx,
            )?;
            to_value("diff", report)
        }
        "fit_style" => {
            reject_unknown_tool_keys(
                "fit_style",
                &args,
                &[
                    &[
                        "pairs",
                        "output",
                        "profile_format",
                        "cube",
                        "dcp",
                        "camera_profile",
                        "name",
                        "lut_size",
                        "fit_spatial",
                        "grain_seed",
                        "mode",
                    ],
                    BUDGET_FIELD_NAMES,
                ],
            )?;
            if let Some(items) = args.get("pairs").and_then(Value::as_array)
                && items.iter().any(|item| !item.is_object())
            {
                return Err(AgentError::invalid_input(
                    "each `fit_style` `pairs` entry must be a JSON object `{\"raw\": ..., \"target\": ...}`",
                    None,
                ));
            }
            let parsed: FitStyleToolArgs = parse_args("fit_style", args)?;
            let call_ctx = parsed.budget.clamp_into(ctx)?;
            let req = FitStyleRequest {
                pairs: parsed
                    .pairs
                    .into_iter()
                    .map(|p| FitStylePair {
                        raw: PathBuf::from(p.raw),
                        target: PathBuf::from(p.target),
                    })
                    .collect(),
                output: PathBuf::from(parsed.output),
                profile_format: parsed.profile_format,
                cube: parsed.cube.map(PathBuf::from),
                dcp: parsed.dcp.map(PathBuf::from),
                camera_profile: parsed.camera_profile,
                name: parsed.name,
                lut_size: parsed.lut_size,
                fit_spatial: parsed.fit_spatial,
                grain_seed: parsed.grain_seed,
                mode: parsed.mode,
            };
            let report = fit_style_paths(&req, &call_ctx)?;
            to_value("fit_style", report)
        }
        "apply_style" => {
            reject_unknown_tool_keys(
                "apply_style",
                &args,
                &[
                    &[
                        "input",
                        "output",
                        "format",
                        "profile",
                        "cube",
                        "dcp",
                        "camera_profile",
                        "mode",
                    ],
                    StyleOverrides::FIELD_NAMES,
                    GeometrySpec::FIELD_NAMES,
                    BUDGET_FIELD_NAMES,
                ],
            )?;
            let parsed: ApplyStyleToolArgs = parse_args("apply_style", args)?;
            let call_ctx = parsed.budget.clamp_into(ctx)?;
            let req = ApplyStyleRequest {
                input: PathBuf::from(parsed.input),
                output: PathBuf::from(parsed.output),
                out_format: parsed.format,
                profile: parsed.profile.map(PathBuf::from),
                cube: parsed.cube.map(PathBuf::from),
                dcp: parsed.dcp.map(PathBuf::from),
                camera_profile: parsed.camera_profile,
                mode: parsed.mode,
                overrides: parsed.overrides,
                geometry: parsed.geometry,
            };
            let report = apply_style_path(&req, &call_ctx)?;
            to_value("apply_style", report)
        }
        "geometry" => {
            reject_unknown_tool_keys(
                "geometry",
                &args,
                &[
                    &["input", "output", "format"],
                    GeometrySpec::FIELD_NAMES,
                    BUDGET_FIELD_NAMES,
                ],
            )?;
            let parsed: GeometryToolArgs = parse_args("geometry", args)?;
            let call_ctx = parsed.budget.clamp_into(ctx)?;
            let report = geometry_path(
                Path::new(&parsed.input),
                Path::new(&parsed.output),
                parsed.format.as_deref(),
                &parsed.geometry,
                &call_ctx,
            )?;
            to_value("geometry", report)
        }
        unknown => Err(AgentError::unsupported(
            format!("unknown MCP tool `{unknown}`"),
            Some("Call `tools/list` to inspect available tool names.".to_owned()),
        )),
    }
}

fn reject_unknown_tool_keys(
    tool: &str,
    args: &Value,
    allowed_groups: &[&[&str]],
) -> AgentResult<()> {
    let Some(obj) = args.as_object() else {
        return Err(AgentError::invalid_input(
            format!("arguments for tool `{tool}` must be a JSON object"),
            Some("Check `tools/list` inputSchema for required fields and types.".to_owned()),
        ));
    };
    for key in obj.keys() {
        let ok = allowed_groups
            .iter()
            .any(|group| group.contains(&key.as_str()));
        if !ok {
            return Err(AgentError::invalid_input(
                format!("unexpected argument `{key}` for tool `{tool}`"),
                Some("Check `tools/list` inputSchema for supported argument names.".to_owned()),
            ));
        }
    }
    Ok(())
}

fn parse_args<T: for<'de> Deserialize<'de>>(tool: &str, args: Value) -> AgentResult<T> {
    serde_json::from_value(args).map_err(|err| {
        AgentError::invalid_input(
            format!("invalid arguments for tool `{tool}`: {err}"),
            Some("Check `tools/list` inputSchema for required fields and types.".to_owned()),
        )
    })
}

fn to_value<T: Serialize>(tool: &str, report: T) -> AgentResult<Value> {
    serde_json::to_value(report)
        .map_err(|err| AgentError::internal(format!("failed to serialize `{tool}` output: {err}")))
}

fn build_tool_result(id: Value, payload: Value, is_error: bool) -> Value {
    let safe_id = sanitize_id(id);
    let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned());
    let envelope = jsonrpc_ok(
        safe_id.clone(),
        json!({
            "content": [{ "type": "text", "text": text }],
            "structuredContent": payload,
            "isError": is_error,
        }),
    );

    let serialized_len = serde_json::to_string(&envelope).map_or(usize::MAX, |s| s.len() + 1);
    if serialized_len <= MAX_MCP_RESPONSE_BYTES {
        return envelope;
    }

    overflow_tool_result(safe_id, serialized_len)
}

fn overflow_tool_result(id: Value, observed_bytes: usize) -> Value {
    let overflow_err = AgentError::budget_exceeded(
        BudgetKind::TotalBytes,
        MAX_MCP_RESPONSE_BYTES as u64,
        observed_bytes as u64,
        None,
        format!(
            "MCP response payload ({observed_bytes} bytes) exceeds 256 KiB cap ({MAX_MCP_RESPONSE_BYTES} bytes)"
        ),
    )
    .with_remediation(
        "Write output to a file path instead of inline response, or reduce preview max_edge.",
    );
    let err_json = serde_json::to_value(&overflow_err).unwrap_or_default();
    let err_text = serde_json::to_string(&err_json).unwrap_or_else(|_| "{}".to_owned());
    jsonrpc_ok(
        sanitize_id(id),
        json!({
            "content": [{ "type": "text", "text": err_text }],
            "structuredContent": err_json,
            "isError": true,
        }),
    )
}

fn sanitize_id(id: Value) -> Value {
    let len = serde_json::to_string(&id).map_or(usize::MAX, |s| s.len());
    if len <= MAX_ECHOED_ID_BYTES {
        id
    } else {
        Value::Null
    }
}

fn tool_descriptors() -> Vec<ToolDescriptor> {
    vec![
        ToolDescriptor {
            name: "probe",
            description: "Zero-pixel header probe returning ImageSpec, format, and decode budget eligibility.",
            input_schema: schema_json::<ProbeToolArgs>(),
        },
        ToolDescriptor {
            name: "ops",
            description: "List supported libimg.dag@v1 point, stencil, spatial, and Porter-Duff operators and parameter bounds.",
            input_schema: schema_json::<OpsToolArgs>(),
        },
        ToolDescriptor {
            name: "plan",
            description: "Zero-pixel dry-run planner: validates libimg.dag@v1, computes fusion stages, content hash, and ResourceBudget verdict.",
            input_schema: schema_json::<PlanToolArgs>(),
        },
        ToolDescriptor {
            name: "run",
            description: "Validate via zero-pixel dry-run and execute a libimg.dag@v1 pipeline under ResourceBudget.",
            input_schema: schema_json::<RunToolArgs>(),
        },
        ToolDescriptor {
            name: "convert",
            description: "Decode and encode an image between formats under ResourceBudget.",
            input_schema: schema_json::<ConvertToolArgs>(),
        },
        ToolDescriptor {
            name: "preview",
            description: "Generate a bounded downscaled preview (inline base64 strictly capped at 64 KiB).",
            input_schema: schema_json::<PreviewToolArgs>(),
        },
        ToolDescriptor {
            name: "diff",
            description: "Compare two images pixel-by-pixel with exact RGBA SHA-256, max_abs, RMSE, PSNR, and tolerance mismatch count.",
            input_schema: schema_json::<DiffToolArgs>(),
        },
        ToolDescriptor {
            name: "fit_style",
            description: "Fit a pure-image 6-stage StyleProfile (TOML/JSON) and optional SHA-256-linked residual .cube 3D LUT from 1..=64 aligned (RAW, target) pairs.",
            input_schema: schema_json::<FitStyleToolArgs>(),
        },
        ToolDescriptor {
            name: "apply_style",
            description: "Apply an optional StyleProfile (TOML/JSON), optional .cube LUT, per-photo editorial overrides, and optional single-pass geometry/crop to one RAW or decoded image.",
            input_schema: schema_json::<ApplyStyleToolArgs>(),
        },
        ToolDescriptor {
            name: "geometry",
            description: "Apply a single-pass composed radial distortion, keystone, homography, rotate, scale, auto-crop, and editorial crop transform to one image.",
            input_schema: schema_json::<GeometryToolArgs>(),
        },
    ]
}

fn schema_json<T: JsonSchema>() -> Value {
    serde_json::to_value(schemars::schema_for!(T)).unwrap_or_else(|_| json!({ "type": "object" }))
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i32, message: &str, data: Option<Value>) -> Value {
    let truncated_msg: String = message.chars().take(4096).collect();
    let mut err = json!({
        "code": code,
        "message": truncated_msg,
    });
    if let Some(d) = data {
        err["data"] = d;
    }
    json!({
        "jsonrpc": "2.0",
        "id": sanitize_id(id),
        "error": err,
    })
}

fn write_line(writer: &mut impl Write, val: &Value) -> AgentResult<()> {
    let mut line = serde_json::to_string(val)
        .map_err(|e| AgentError::internal(format!("failed to serialize MCP response: {e}")))?;
    if line.len().saturating_add(1) > MAX_MCP_RESPONSE_BYTES {
        let safe_id = val
            .get("id")
            .cloned()
            .map(sanitize_id)
            .unwrap_or(Value::Null);
        let fallback = overflow_tool_result(safe_id, line.len().saturating_add(1));
        line = serde_json::to_string(&fallback).map_err(|e| {
            AgentError::internal(format!("failed to serialize MCP overflow response: {e}"))
        })?;
    }
    writeln!(writer, "{line}")
        .and_then(|()| writer.flush())
        .map_err(|e| AgentError::io(format!("failed to write MCP response: {e}"), false))
}
