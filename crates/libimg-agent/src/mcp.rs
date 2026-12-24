use std::io::{BufRead, Write};
use std::path::Path;

use libimg_core::BudgetKind;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::{AgentContext, BudgetOverrides};
use crate::dag::DagDocument;
use crate::diff::diff_paths;
use crate::error::{AgentError, AgentResult};
use crate::planner::dry_run_path;
use crate::probe::probe_path;
use crate::runner::{MAX_PREVIEW_INLINE_BYTES, convert_path, preview_path, run_dag_path};
use crate::schema::{build_ops_catalog, build_registry_json_schema};

/// Strict upper bound on a single MCP JSON-RPC response line (`256 KiB`).
pub const MAX_MCP_RESPONSE_BYTES: usize = 256 * 1024;
const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: Option<String>,
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Option<Value>,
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
    reader: impl BufRead,
    mut writer: impl Write,
) -> AgentResult<()> {
    for line_res in reader.lines() {
        let line =
            line_res.map_err(|e| AgentError::io(format!("MCP stdin read error: {e}"), false))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(err) => {
                let resp = jsonrpc_error(Value::Null, -32700, &format!("Parse error: {err}"), None);
                write_line(&mut writer, &resp)?;
                continue;
            }
        };

        // JSON-RPC notifications (no `id`, or `notifications/*`) must not produce responses.
        if req.id.is_none() || req.method.starts_with("notifications/") {
            continue;
        }
        let id = req.id.clone().unwrap_or(Value::Null);
        if let Some(ref version) = req.jsonrpc
            && version != "2.0"
        {
            let resp = jsonrpc_error(
                id,
                -32600,
                &format!("Invalid Request: unsupported jsonrpc version `{version}`"),
                None,
            );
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
            let parsed: ProbeToolArgs = parse_args("probe", args)?;
            let call_ctx = parsed.budget.clamp_into(ctx)?;
            let report = probe_path(Path::new(&parsed.path), &call_ctx)?;
            to_value("probe", report)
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
        unknown => Err(AgentError::unsupported(
            format!("unknown MCP tool `{unknown}`"),
            Some("Call `tools/list` to inspect available tool names.".to_owned()),
        )),
    }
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
    let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned());
    let envelope = jsonrpc_ok(
        id.clone(),
        json!({
            "content": [{ "type": "text", "text": text }],
            "structuredContent": payload,
            "isError": is_error,
        }),
    );

    let serialized_len = serde_json::to_string(&envelope).map_or(usize::MAX, |s| s.len());
    if serialized_len <= MAX_MCP_RESPONSE_BYTES {
        return envelope;
    }

    let overflow_err = AgentError::budget_exceeded(
        BudgetKind::TotalBytes,
        MAX_MCP_RESPONSE_BYTES as u64,
        serialized_len as u64,
        None,
        format!(
            "MCP response payload ({serialized_len} bytes) exceeds 256 KiB cap ({MAX_MCP_RESPONSE_BYTES} bytes)"
        ),
    )
    .with_remediation(
        "Write output to a file path instead of inline response, or reduce preview max_edge.",
    );
    let err_json = serde_json::to_value(&overflow_err).unwrap_or_default();
    let err_text = serde_json::to_string(&err_json).unwrap_or_else(|_| "{}".to_owned());
    jsonrpc_ok(
        id,
        json!({
            "content": [{ "type": "text", "text": err_text }],
            "structuredContent": err_json,
            "isError": true,
        }),
    )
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
    let mut err = json!({
        "code": code,
        "message": message,
    });
    if let Some(d) = data {
        err["data"] = d;
    }
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": err,
    })
}

fn write_line(writer: &mut impl Write, val: &Value) -> AgentResult<()> {
    let line = serde_json::to_string(val)
        .map_err(|e| AgentError::internal(format!("failed to serialize MCP response: {e}")))?;
    writeln!(writer, "{line}")
        .and_then(|()| writer.flush())
        .map_err(|e| AgentError::io(format!("failed to write MCP response: {e}"), false))
}
