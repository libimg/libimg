#![forbid(unsafe_code)]

//! Fast (`< 3s`), deterministic fuzz-seed and regression replay suite for `libimg-agent`
//! `DagDocument` (JSON/TOML), `dry_run_bytes`, and `run_mcp_stdio` (with all path-taking
//! MCP tool arguments strictly confined to a `tempfile::TempDir`), plus replay of
//! `fuzz/corpus/fuzz_pipeline_and_agent`.

use std::collections::BTreeSet;
use std::io::{self, BufReader, Cursor, Read};
use std::path::{Path, PathBuf};

use libimg_agent::{
    AgentContext, DAG_SCHEMA_VERSION, DagDocument, MAX_MCP_REQUEST_BYTES, MAX_MCP_RESPONSE_BYTES,
    dry_run_bytes, run_mcp_stdio,
};
use libimg_core::ResourceBudget;
use libimg_test::fuzz::{mutate_bytes, strict_fuzz_budget};
use serde_json::{Value, json};
use tempfile::TempDir;

const TINY_PPM_A: &[u8] = b"P6\n4 4\n255\n\
\x00\x10\x20\x30\x40\x50\x60\x70\x80\x90\xa0\xb0\
\xc0\xd0\xe0\xf0\xff\x00\x11\x22\x33\x44\x55\x66\
\x77\x88\x99\xaa\xbb\xcc\xdd\xee\xff\x05\x0a\x0f\
\x1f\x2f\x3f\x4f\x5f\x6f\x7f\x8f\x9f\xaf\xbf\xcf";

const TINY_PPM_B: &[u8] = b"P6\n4 4\n255\n\
\x01\x10\x20\x30\x40\x50\x60\x70\x80\x90\xa0\xb0\
\xc0\xd0\xe0\xf0\xfe\x00\x11\x22\x33\x44\x55\x66\
\x77\x88\x99\xaa\xbb\xcc\xdd\xee\xff\x05\x0a\x0f\
\x1f\x2f\x3f\x4f\x5f\x6f\x7f\x8f\x9f\xaf\xbf\x00";

/// Allowlist of MCP tools guaranteed to perform zero filesystem access.
const PATH_FREE_TOOLS: &[&str] = &["ops"];
/// MCP tools whose filesystem-path arguments are covered by [`scrub_paths`]
/// (keep aligned with `fuzz/fuzz_targets/fuzz_pipeline_and_agent.rs`).
const KNOWN_PATH_TAKING_TOOLS: &[&str] = &[
    "probe",
    "plan",
    "run",
    "convert",
    "preview",
    "diff",
    "fit_style",
    "apply_style",
    "geometry",
];

fn agent_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 128,
        max_height: 128,
        max_pixels: 16_384,
        max_live_bytes: 8 * 1024 * 1024,
        max_total_bytes: 16 * 1024 * 1024,
        max_recursion_depth: 12,
        ..strict_fuzz_budget()
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root two levels above crates/libimg-agent")
        .to_path_buf()
}

struct Sandbox {
    _dir: TempDir,
    sample_a: PathBuf,
    sample_b: PathBuf,
    corrupt: PathBuf,
    missing: PathBuf,
    out_ppm: PathBuf,
    out_cube: PathBuf,
}

impl Sandbox {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let sample_a = dir.path().join("sample_a.ppm");
        let sample_b = dir.path().join("sample_b.ppm");
        let corrupt = dir.path().join("corrupt.bin");
        let missing = dir.path().join("missing.png");
        let out_ppm = dir.path().join("out.ppm");
        let out_cube = dir.path().join("out.cube");
        std::fs::write(&sample_a, TINY_PPM_A).unwrap();
        std::fs::write(&sample_b, TINY_PPM_B).unwrap();
        std::fs::write(&corrupt, b"\x89PNG\r\n\x1a\nBAD").unwrap();
        Self {
            _dir: dir,
            sample_a,
            sample_b,
            corrupt,
            missing,
            out_ppm,
            out_cube,
        }
    }
}

fn scrub_paths(val: &mut Value, sb: &Sandbox, in_sink: bool) -> bool {
    match val {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                match k.as_str() {
                    "output" if v.is_string() => {
                        *v = Value::String(sb.out_ppm.to_string_lossy().into_owned());
                    }
                    "cube" if v.is_string() => {
                        *v = Value::String(sb.out_cube.to_string_lossy().into_owned());
                    }
                    "path" if v.is_string() => {
                        let p = if in_sink { &sb.out_ppm } else { &sb.sample_a };
                        *v = Value::String(p.to_string_lossy().into_owned());
                    }
                    "input" | "left" | "right" | "raw" | "target" | "profile" | "dcp"
                        if v.is_string() =>
                    {
                        *v = Value::String(sb.sample_a.to_string_lossy().into_owned());
                    }
                    "pairs" => {
                        if let Some(items) = v.as_array_mut() {
                            items.truncate(2);
                            for item in items.iter_mut() {
                                if item.is_object() {
                                    if !scrub_paths(item, sb, false) {
                                        return false;
                                    }
                                } else {
                                    *item = Value::Null;
                                }
                            }
                        } else {
                            *v = Value::Null;
                        }
                    }
                    "extra_paths" => {
                        if let Some(items) = v.as_array_mut() {
                            items.truncate(4);
                            for item in items.iter_mut() {
                                if item.is_string() {
                                    *item =
                                        Value::String(sb.sample_a.to_string_lossy().into_owned());
                                } else {
                                    *item = Value::Null;
                                }
                            }
                        } else {
                            *v = Value::Null;
                        }
                    }
                    "out_dir" => {
                        *v = Value::Null;
                    }
                    "format" if v.as_str().is_some_and(|s| s.eq_ignore_ascii_case("avif")) => {
                        *v = Value::String("qoi".to_owned());
                    }
                    "formats" => {
                        if let Some(items) = v.as_array_mut() {
                            for item in items.iter_mut() {
                                if item
                                    .as_str()
                                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("avif"))
                                {
                                    *item = Value::String("qoi".to_owned());
                                }
                            }
                        }
                    }
                    "dag" => {
                        // `DagDocument`, `DagSourceSpec`, and `DagSinkSpec` accept positional
                        // JSON arrays via serde `visit_seq`. Rewrite typed DAGs directly and
                        // null out arrays on fallback so `serde` `Content` cannot diverge.
                        if let Ok(mut doc) = serde_json::from_value::<DagDocument>(v.clone()) {
                            if let Some(ref mut src) = doc.source
                                && src.path.is_some()
                            {
                                src.path = Some(sb.sample_a.to_string_lossy().into_owned());
                            }
                            if let Some(ref mut sink) = doc.sink {
                                if sink.path.is_some() {
                                    sink.path = Some(sb.out_ppm.to_string_lossy().into_owned());
                                }
                                if sink
                                    .format
                                    .as_deref()
                                    .is_some_and(|f| f.eq_ignore_ascii_case("avif"))
                                {
                                    sink.format = Some("qoi".to_owned());
                                }
                            }
                            for sink in &mut doc.sinks {
                                sink.path = None;
                                if sink
                                    .format
                                    .as_deref()
                                    .is_some_and(|f| f.eq_ignore_ascii_case("avif"))
                                {
                                    sink.format = Some("qoi".to_owned());
                                }
                            }
                            if let Some(ref mut ss) = doc.srcset {
                                ss.out_dir = None;
                                for fmt in &mut ss.formats {
                                    if fmt.trim().eq_ignore_ascii_case("avif") {
                                        *fmt = "qoi".to_owned();
                                    }
                                }
                            }
                            let Ok(scrubbed) = serde_json::to_value(doc) else {
                                return false;
                            };
                            *v = scrubbed;
                        } else if v.is_array() {
                            *v = Value::Null;
                        } else if !scrub_paths(v, sb, false) {
                            return false;
                        }
                    }
                    "source" => {
                        if v.is_array() {
                            *v = Value::Null;
                        } else if !scrub_paths(v, sb, false) {
                            return false;
                        }
                    }
                    "sink" | "srcset" => {
                        if v.is_array() {
                            *v = Value::Null;
                        } else if !scrub_paths(v, sb, true) {
                            return false;
                        }
                    }
                    "sinks" => {
                        if let Some(items) = v.as_array_mut() {
                            for item in items.iter_mut() {
                                if item.is_array() {
                                    *item = Value::Null;
                                } else if !scrub_paths(item, sb, true) {
                                    return false;
                                }
                            }
                        } else {
                            *v = Value::Null;
                        }
                    }
                    _ => {
                        if !scrub_paths(v, sb, in_sink) {
                            return false;
                        }
                    }
                }
            }
            true
        }
        Value::Array(items) => items.iter_mut().all(|item| scrub_paths(item, sb, in_sink)),
        _ => true,
    }
}

fn run_mcp_checked(ctx: &AgentContext, reader: impl io::BufRead) -> Vec<Value> {
    let mut out = Vec::new();
    run_mcp_stdio(ctx, reader, &mut out).expect("in-memory MCP stdio must succeed");
    let mut parsed = Vec::new();
    for line in out.split_inclusive(|&b| b == b'\n') {
        assert!(
            line.len() <= MAX_MCP_RESPONSE_BYTES,
            "response line {} > MAX_MCP_RESPONSE_BYTES",
            line.len()
        );
        let text = std::str::from_utf8(line).expect("valid UTF-8 MCP response");
        let val: Value = serde_json::from_str(text.trim_end()).expect("valid JSON MCP response");
        assert_eq!(val.get("jsonrpc").and_then(Value::as_str), Some("2.0"));
        parsed.push(val);
    }
    parsed
}

fn run_raw_mcp_sandboxed(ctx: &AgentContext, raw: &[u8], sb: &Sandbox) -> Vec<Value> {
    let mut sanitized = Vec::with_capacity(raw.len() + 16);
    for raw_line in raw.split_inclusive(|&b| b == b'\n').take(16) {
        if let Ok(text) = std::str::from_utf8(raw_line)
            && let Ok(mut val) = serde_json::from_str::<Value>(text.trim())
        {
            let is_tools_call = val.get("method").and_then(Value::as_str) == Some("tools/call");
            let tool_name = val
                .get("params")
                .and_then(|p| p.get("name"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            let is_path_free = tool_name
                .as_deref()
                .is_some_and(|n| PATH_FREE_TOOLS.contains(&n));
            if is_tools_call && !is_path_free {
                let is_known_path_tool = tool_name
                    .as_deref()
                    .is_some_and(|n| KNOWN_PATH_TAKING_TOOLS.contains(&n));
                if let Some(params) = val.get_mut("params") {
                    if params.is_array() {
                        *params = Value::Null;
                    } else if let Some(args) = params.get_mut("arguments") {
                        if !is_known_path_tool || args.is_array() {
                            *args = Value::Null;
                        } else if !scrub_paths(args, sb, false) {
                            continue;
                        }
                    }
                }
                if let Ok(rewritten) = serde_json::to_vec(&val) {
                    sanitized.extend_from_slice(&rewritten);
                    sanitized.push(b'\n');
                }
                continue;
            }
        }
        sanitized.extend_from_slice(raw_line);
    }
    run_mcp_checked(ctx, Cursor::new(sanitized))
}

fn nested_invert_mask_json(depth: usize) -> String {
    let mut s = String::with_capacity(depth * 32 + 128);
    s.push_str(&format!(
        r#"{{"version":"{DAG_SCHEMA_VERSION}","source":{{"width":4,"height":4}},"mask":"#
    ));
    for _ in 0..depth {
        s.push_str(r#"{"kind":"invert","inner":"#);
    }
    s.push_str(r#"{"kind":"full"}"#);
    for _ in 0..depth {
        s.push('}');
    }
    s.push_str(r#","nodes":[{"id":"n0","op":"invert"}]}"#);
    s
}

#[test]
fn dag_json_and_toml_pathological_and_mutated_seeds() {
    let ctx = AgentContext::new(agent_budget()).unwrap();

    // Valid baseline DAG succeeds in both canonicalization and dry_run_bytes.
    let valid_json = json!({
        "version": DAG_SCHEMA_VERSION,
        "source": { "width": 4, "height": 4, "format": "pnm" },
        "mask": { "kind": "rect", "x": 0, "y": 0, "width": 2, "height": 2 },
        "nodes": [
            { "id": "n0", "inputs": ["source"], "op": "exposure", "params": { "ev": 0.5 } },
            { "id": "n1", "inputs": ["n0"], "op": "box_blur", "params": { "radius": 1 } }
        ]
    })
    .to_string();
    let valid_doc = DagDocument::from_json_str(&valid_json).unwrap();
    assert!(valid_doc.to_canonical_json().is_ok());
    assert!(valid_doc.content_hash().is_ok());
    assert!(dry_run_bytes(&valid_doc, Some(TINY_PPM_A), &ctx).is_ok());

    // Deep mask nesting: depth 8 ok, depth 20 & 65 & 200 rejected (either parse or validate).
    let d8 = DagDocument::from_json_str(&nested_invert_mask_json(8)).unwrap();
    assert!(d8.validate(&ctx).is_ok());
    for depth in [20, 65, 200] {
        let s = nested_invert_mask_json(depth);
        if let Ok(doc) = DagDocument::from_json_str(&s) {
            assert!(
                doc.validate(&ctx).is_err(),
                "mask depth {depth} should exceed max_recursion_depth=12"
            );
        }
    }

    let invalid_dags = [
        json!({"version": "libimg.dag@v999", "nodes": [{"id": "n0", "op": "invert"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "inputs": ["n0"], "op": "invert"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [
            {"id": "a", "inputs": ["b"], "op": "invert"},
            {"id": "b", "inputs": ["a"], "op": "invert"}
        ]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [
            {"id": "n0", "op": "invert"},
            {"id": "n0", "op": "invert"}
        ]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "", "op": "invert"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "source", "op": "invert"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "inputs": ["ghost"], "op": "invert"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "op": "no_such_op"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "op": "exposure", "params": {"ev": 1e308}}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "op": "box_blur", "params": {"radius": u32::MAX}}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "op": "lut_1d", "params": {"table": []}}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "op": "swizzle", "params": {"order": [0, 1, 2, 9]}}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "op": "dither", "params": {"levels": 0, "seed": 1}}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "op": "bilinear_resize", "params": {"dst_width": 0, "dst_height": 4}}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "op": "bilinear_resize", "params": {"dst_width": u32::MAX, "dst_height": u32::MAX}}]}),
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [{"id": "n0", "inputs": ["source", "source", "source"], "op": "porter_duff_over"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "mask": {"kind": "rect", "x": u32::MAX, "y": 0, "width": 1, "height": 1}, "nodes": [{"id": "n0", "op": "invert"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "mask": {"kind": "rects", "rects": []}, "nodes": [{"id": "n0", "op": "invert"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "mask": {"kind": "dilate", "radius": 513, "inner": {"kind": "full"}}, "nodes": [{"id": "n0", "op": "invert"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "mask": {"kind": "feather_gaussian", "sigma": -1.0, "inner": {"kind": "full"}}, "nodes": [{"id": "n0", "op": "invert"}]}),
        json!({"version": DAG_SCHEMA_VERSION, "unknown_top_field": true, "nodes": []}),
    ];

    for (i, val) in invalid_dags.iter().enumerate() {
        let s = val.to_string();
        if let Ok(doc) = DagDocument::from_json_str(&s) {
            let _ = doc.to_canonical_json();
            let _ = doc.content_hash();
            let rejected = doc.validate(&ctx).is_err()
                || match dry_run_bytes(&doc, Some(TINY_PPM_A), &ctx) {
                    Err(_) => true,
                    Ok(plan) => !plan.verdict.is_pass(),
                };
            assert!(
                rejected,
                "invalid_dags[{i}] unexpectedly passed validation and dry_run verdict: {s}"
            );
        }
    }

    // TOML seeds + deterministic mutations of valid JSON/TOML.
    let valid_toml =
        format!("version = \"{DAG_SCHEMA_VERSION}\"\n[[nodes]]\nid = \"n0\"\nop = \"invert\"\n");
    assert!(DagDocument::from_toml_str(&valid_toml).is_ok());
    for i in 0..80u64 {
        for base in [valid_json.as_bytes(), valid_toml.as_bytes()] {
            let mutated = mutate_bytes(base, 0xDA60_0000 ^ i, 0);
            if let Ok(text) = std::str::from_utf8(&mutated) {
                for doc in [
                    DagDocument::from_json_str(text),
                    DagDocument::from_toml_str(text),
                    DagDocument::from_str_auto(text),
                ]
                .into_iter()
                .flatten()
                {
                    let _ = doc.to_canonical_json();
                    let _ = doc.content_hash();
                    let _ = doc.validate(&ctx);
                    let _ = dry_run_bytes(&doc, Some(TINY_PPM_A), &ctx);
                }
            }
        }
    }
}

#[test]
fn mcp_stdio_pathological_and_sandboxed_tool_seeds() {
    let ctx = AgentContext::new(agent_budget()).unwrap();
    let sb = Sandbox::new();
    let a = sb.sample_a.to_string_lossy();
    let b = sb.sample_b.to_string_lossy();
    let corrupt = sb.corrupt.to_string_lossy();
    let missing = sb.missing.to_string_lossy();
    let out = sb.out_ppm.to_string_lossy();

    // Notifications (omitted id or notifications/*) produce zero responses.
    let notif = b"{\"jsonrpc\":\"2.0\",\"method\":\"ping\"}\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"notifications/initialized\"}\n   \r\n";
    assert!(run_mcp_checked(&ctx, Cursor::new(notif)).is_empty());

    // Explicit null id MUST respond; oversized id (> 1024 B) is sanitized to null.
    let huge_id = "z".repeat(2048);
    let huge_method = "m".repeat(300 * 1024);
    let huge_tool = "t".repeat(300 * 1024);
    let dag = json!({
        "version": DAG_SCHEMA_VERSION,
        "nodes": [{ "id": "n0", "op": "invert" }]
    });

    let requests = [
        json!({"jsonrpc": "2.0", "id": null, "method": "ping"}),
        json!({"jsonrpc": "2.0", "id": huge_id, "method": "ping"}),
        json!({"jsonrpc": "1.0", "id": 1, "method": "ping"}),
        json!({"id": 2, "method": "ping"}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "initialize"}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}),
        json!({"jsonrpc": "2.0", "id": 5, "method": huge_method}),
        json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call"}),
        json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": 123}}),
        json!({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": huge_tool}}),
        json!({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "ops", "arguments": {"json_schema": true}}}),
        json!({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "probe", "arguments": {"path": a, "max_mem": u64::MAX}}}),
        json!({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "probe", "arguments": {"path": corrupt, "max_width": 0}}}),
        json!({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "probe", "arguments": {"path": missing}}}),
        json!({"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "plan", "arguments": {"dag": dag, "input": a}}}),
        json!({"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "run", "arguments": {"dag": dag, "input": a, "output": out, "format": "pnm"}}}),
        json!({"jsonrpc": "2.0", "id": 15, "method": "tools/call", "params": {"name": "convert", "arguments": {"input": a, "output": out, "format": "qoi"}}}),
        json!({"jsonrpc": "2.0", "id": 16, "method": "tools/call", "params": {"name": "preview", "arguments": {"input": a, "max_edge": 0, "inline_base64": true}}}),
        json!({"jsonrpc": "2.0", "id": 17, "method": "tools/call", "params": {"name": "preview", "arguments": {"input": a, "max_edge": u32::MAX, "inline_base64": true}}}),
        json!({"jsonrpc": "2.0", "id": 18, "method": "tools/call", "params": {"name": "diff", "arguments": {"left": a, "right": b, "abs_tol": -1.0}}}),
        json!({"jsonrpc": "2.0", "id": 19, "method": "tools/call", "params": {"name": "diff", "arguments": {"left": a, "right": b, "abs_tol": 1e308}}}),
    ];

    let mut batch = Vec::new();
    for req in &requests {
        batch.extend_from_slice(&serde_json::to_vec(req).unwrap());
        batch.push(b'\n');
    }
    let responses = run_mcp_checked(&ctx, Cursor::new(batch));
    assert_eq!(responses.len(), requests.len());
    assert_eq!(responses[0].get("id"), Some(&Value::Null));
    assert_eq!(responses[1].get("id"), Some(&Value::Null));

    // Invalid UTF-8, NUL bytes, duplicate keys, and missing trailing newline.
    let weird = b"\xff\xfe\x00\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\",\"method\":\"ping\"}\n{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}";
    let weird_resp = run_mcp_checked(&ctx, Cursor::new(weird));
    assert_eq!(weird_resp.len(), 3);
    assert!(weird_resp[0].get("error").is_some());
    assert_eq!(
        weird_resp[1].pointer("/error/code").and_then(Value::as_i64),
        Some(-32700),
        "duplicate top-level key must remain rejected"
    );
    assert!(weird_resp[2].get("result").is_some());

    // Oversized request line (> MAX_MCP_REQUEST_BYTES) followed by a valid ping recovers cleanly.
    let oversized = io::repeat(b'a')
        .take((MAX_MCP_REQUEST_BYTES as u64) + 128)
        .chain(Cursor::new(
            b"\n{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"ping\"}\n",
        ));
    let over_resp = run_mcp_checked(&ctx, BufReader::new(oversized));
    assert_eq!(over_resp.len(), 2);
    assert_eq!(
        over_resp[0].pointer("/error/code").and_then(Value::as_i64),
        Some(-32600)
    );
    assert_eq!(over_resp[1].get("id").and_then(Value::as_i64), Some(99));

    // Deterministic mutations of a valid MCP tools/call line (sandboxed).
    let seed_line = serde_json::to_vec(&requests[14]).unwrap();
    for i in 0..64u64 {
        let mutated = mutate_bytes(&seed_line, 0xA6E0_0000 ^ i, 0);
        let _ = run_raw_mcp_sandboxed(&ctx, &mutated, &sb);
    }
    assert_eq!(ctx.img().pool().live_bytes(), 0);
}

#[test]
fn replay_fuzz_pipeline_and_agent_corpus() {
    let ctx = AgentContext::new(agent_budget()).unwrap();
    let sb = Sandbox::new();
    let dir = repo_root()
        .join("fuzz")
        .join("corpus")
        .join("fuzz_pipeline_and_agent");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    assert!(!files.is_empty(), "fuzz_pipeline_and_agent corpus is empty");

    for path in files {
        assert!(path.is_file(), "expected file: {}", path.display());
        let bytes = std::fs::read(&path).unwrap();
        let Some((&tag, rest)) = bytes.split_first() else {
            continue;
        };
        match tag % 5 {
            1 => {
                if let Ok(text) = std::str::from_utf8(rest) {
                    for doc in [
                        DagDocument::from_json_str(text),
                        DagDocument::from_toml_str(text),
                        DagDocument::from_str_auto(text),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        let _ = doc.to_canonical_json();
                        let _ = doc.content_hash();
                        let _ = doc.validate(&ctx);
                        let _ = dry_run_bytes(&doc, None, &ctx);
                        let _ = dry_run_bytes(&doc, Some(TINY_PPM_A), &ctx);
                    }
                }
            }
            4 => {
                let _ = run_raw_mcp_sandboxed(&ctx, rest, &sb);
            }
            _ => {
                // Structured Arbitrary seeds (tags 0/2/3) are exercised directly by the
                // libFuzzer `fuzz_pipeline_and_agent` binary; also feed safely as raw MCP.
                let _ = run_raw_mcp_sandboxed(&ctx, rest, &sb);
            }
        }
    }
}

#[test]
fn mcp_sandbox_blocks_serde_parser_differentials_and_tracks_tool_list() {
    let ctx = AgentContext::new(agent_budget()).unwrap();

    // Ensure `tools/list` matches `PATH_FREE_TOOLS ∪ KNOWN_PATH_TAKING_TOOLS` so
    // any newly added MCP tool fails loudly until classified in both scrubbers.
    let list_resp = run_mcp_checked(
        &ctx,
        Cursor::new(br#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#),
    );
    assert_eq!(list_resp.len(), 1);
    let actual_tools: BTreeSet<String> = list_resp[0]
        .pointer("/result/tools")
        .and_then(Value::as_array)
        .expect("tools/list array")
        .iter()
        .map(|t| {
            t.get("name")
                .and_then(Value::as_str)
                .expect("tool name")
                .to_owned()
        })
        .collect();
    let expected_tools: BTreeSet<String> = PATH_FREE_TOOLS
        .iter()
        .chain(KNOWN_PATH_TAKING_TOOLS.iter())
        .map(|&s| s.to_owned())
        .collect();
    assert_eq!(
        actual_tools, expected_tools,
        "MCP tools/list drifted from sandbox tool classification"
    );

    // Distinct 1x1 (14-byte) sentinel outside `Sandbox` (whose `sample_a.ppm` is 4x4, 59 bytes).
    let outside = tempfile::tempdir().expect("outside tempdir");
    let outside_in = outside.path().join("in.ppm");
    std::fs::write(&outside_in, b"P6\n1 1\n255\nABC").unwrap();
    let in_s = outside_in.to_str().unwrap();
    let out_seq_req = outside.path().join("out_seq_req.ppm");
    let out_overflow = outside.path().join("out_overflow.ppm");
    let out_bigint = outside.path().join("out_bigint.ppm");
    let out_deep = outside.path().join("out_deep.ppm");
    let out_sink_seq = outside.path().join("out_sink_seq.ppm");
    let out_dag_seq = outside.path().join("out_dag_seq.ppm");
    let out_src_seq = outside.path().join("out_src_seq.ppm");
    let out_args_seq = outside.path().join("out_args_seq.ppm");
    let out_avif_seq = outside.path().join("out_avif_seq.avif");

    let sb = Sandbox::new();

    // c1: positional-array `JsonRpcRequest` (`visit_seq`) must be rejected with -32600.
    let c1 = format!(
        r#"["2.0",1,"tools/call",{{"name":"convert","arguments":{{"input":"{in_s}","output":"{}"}}}}]"#,
        out_seq_req.display()
    );
    let r1 = run_raw_mcp_sandboxed(&ctx, c1.as_bytes(), &sb);
    assert_eq!(r1.len(), 1);
    assert_eq!(
        r1[0].pointer("/error/code").and_then(Value::as_i64),
        Some(-32600)
    );
    assert!(!out_seq_req.exists(), "c1 wrote outside sandbox");

    // c2: unknown top-level field with `1e9999`, oversized integer, and 200-deep array
    // must all fail `run_mcp_stdio` with -32700 (no `Value` vs `IgnoredAny` differential).
    let deep_arr = format!("{}{}", "[".repeat(200), "]".repeat(200));
    let huge_int = "9".repeat(400);
    for (label, extra, out_path) in [
        ("c2_overflow", "1e9999", &out_overflow),
        ("c2_bigint", huge_int.as_str(), &out_bigint),
        ("c2_deep", deep_arr.as_str(), &out_deep),
    ] {
        let line = format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"convert","arguments":{{"input":"{in_s}","output":"{}"}}}},"x":{extra}}}"#,
            out_path.display()
        );
        let resp = run_raw_mcp_sandboxed(&ctx, line.as_bytes(), &sb);
        assert_eq!(resp.len(), 1, "{label}");
        assert_eq!(
            resp[0].pointer("/error/code").and_then(Value::as_i64),
            Some(-32700),
            "{label}: {resp:?}"
        );
        assert!(!out_path.exists(), "{label} wrote outside sandbox");
    }

    // c4: positional-array `DagSinkSpec`.
    let c4 = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"run","arguments":{{"input":"a.ppm","dag":{{"version":"{DAG_SCHEMA_VERSION}","sink":["{}","pnm"],"nodes":[{{"id":"n0","op":"invert"}}]}}}}}}}}"#,
        out_sink_seq.display()
    );
    let r4 = run_raw_mcp_sandboxed(&ctx, c4.as_bytes(), &sb);
    assert_eq!(r4.len(), 1);
    assert!(!out_sink_seq.exists(), "c4 wrote outside sandbox");
    assert_eq!(std::fs::read(&sb.out_ppm).unwrap().len(), TINY_PPM_A.len());

    // c5: positional-array `DagDocument` with positional-array `DagSinkSpec`.
    let _ = std::fs::remove_file(&sb.out_ppm);
    let c5 = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"run","arguments":{{"input":"a.ppm","dag":["{DAG_SCHEMA_VERSION}",null,null,null,["{}","pnm"],[{{"id":"n0","op":"invert"}}]]}}}}}}"#,
        out_dag_seq.display()
    );
    let r5 = run_raw_mcp_sandboxed(&ctx, c5.as_bytes(), &sb);
    assert_eq!(r5.len(), 1);
    assert!(!out_dag_seq.exists(), "c5 wrote outside sandbox");
    assert_eq!(std::fs::read(&sb.out_ppm).unwrap().len(), TINY_PPM_A.len());

    // c5b: positional-array `sinks`, `srcset.out_dir`, and `probe.extra_paths`
    // must never read or write outside the sandbox.
    let out_multi_sink = out_dag_seq.with_file_name("multi_sink.ppm");
    let out_srcset_dir = out_dag_seq.with_file_name("srcset_escape");
    let c5b = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"run","arguments":{{"input":"a.ppm","dag":["{DAG_SCHEMA_VERSION}",null,null,null,null,[],[["s0","source","{}","pnm"]],["source","{}","hero",[4],["pnm"]]]}}}}}}"#,
        out_multi_sink.display(),
        out_srcset_dir.display()
    );
    let r5b = run_raw_mcp_sandboxed(&ctx, c5b.as_bytes(), &sb);
    assert_eq!(r5b.len(), 1);
    assert!(!out_multi_sink.exists(), "c5b sinks wrote outside sandbox");
    assert!(!out_srcset_dir.exists(), "c5b srcset wrote outside sandbox");
    let c5c = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"probe","arguments":{{"path":"a.ppm","extra_paths":["{in_s}"],"agent":true}}}}}}"#
    );
    let r5c = run_raw_mcp_sandboxed(&ctx, c5c.as_bytes(), &sb);
    assert_eq!(r5c.len(), 1);
    assert!(
        !r5c[0].to_string().contains(in_s),
        "c5c leaked outside path"
    );

    // c5d: `fit_style` (incl. positional-array `pairs` and `cube`), `apply_style`,
    // and `geometry` must never read, write, or leak paths outside the sandbox.
    let out_style_prof = out_dag_seq.with_file_name("escape.toml");
    let out_style_cube = out_dag_seq.with_file_name("escape.cube");
    let out_style_img = out_dag_seq.with_file_name("escape_style.ppm");
    let out_geom_img = out_dag_seq.with_file_name("escape_geom.ppm");
    for payload in [
        format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"fit_style","arguments":{{"pairs":[["{in_s}","{in_s}"]],"output":"{}","cube":"{}","dcp":"{in_s}"}}}}}}"#,
            out_style_prof.display(),
            out_style_cube.display()
        ),
        format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"fit_style","arguments":{{"pairs":[{{"raw":"{in_s}","target":"{in_s}"}}],"output":"{}","cube":"{}","dcp":"{in_s}"}}}}}}"#,
            out_style_prof.display(),
            out_style_cube.display()
        ),
        format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"apply_style","arguments":{{"input":"{in_s}","output":"{}","profile":"{in_s}","cube":"{in_s}","dcp":"{in_s}"}}}}}}"#,
            out_style_img.display()
        ),
        format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"geometry","arguments":{{"input":"{in_s}","output":"{}","rotate_deg":5.0,"auto_crop":true}}}}}}"#,
            out_geom_img.display()
        ),
    ] {
        let rs = run_raw_mcp_sandboxed(&ctx, payload.as_bytes(), &sb);
        assert_eq!(rs.len(), 1);
        assert!(!rs[0].to_string().contains(in_s), "c5d leaked outside path");
    }
    assert!(
        !out_style_prof.exists(),
        "c5d profile wrote outside sandbox"
    );
    assert!(!out_style_cube.exists(), "c5d cube wrote outside sandbox");
    assert!(
        !out_style_img.exists(),
        "c5d apply_style wrote outside sandbox"
    );
    assert!(!out_geom_img.exists(), "c5d geometry wrote outside sandbox");

    // c6: positional-array `DagSourceSpec` + `DagSinkSpec` must neither read the
    // 1x1 (14-byte) outside sentinel nor create `out_src_seq.ppm`; output in the
    // sandbox must come from the 4x4 (59-byte) `sample_a.ppm`.
    let _ = std::fs::remove_file(&sb.out_ppm);
    let c6 = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"run","arguments":{{"dag":{{"version":"{DAG_SCHEMA_VERSION}","source":["{in_s}"],"sink":["{}","pnm"],"nodes":[{{"id":"n0","op":"invert"}}]}}}}}}}}"#,
        out_src_seq.display()
    );
    let r6 = run_raw_mcp_sandboxed(&ctx, c6.as_bytes(), &sb);
    assert_eq!(r6.len(), 1);
    assert!(!out_src_seq.exists(), "c6 wrote outside sandbox");
    let written = std::fs::read(&sb.out_ppm).unwrap();
    assert_eq!(
        written.len(),
        TINY_PPM_A.len(),
        "c6 must read 4x4 sandbox sample_a (59 B), not 1x1 outside sentinel (14 B)"
    );
    assert!(written.starts_with(b"P6\n4 4\n255\n"));
    assert!(!r6[0].to_string().contains(in_s));

    // Also verify `plan` with positional-array `DagSourceSpec` does not read outside `in.ppm`.
    let c6_plan = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"plan","arguments":{{"dag":{{"version":"{DAG_SCHEMA_VERSION}","source":["{in_s}"],"nodes":[{{"id":"n0","op":"invert"}}]}}}}}}}}"#
    );
    let rp = run_raw_mcp_sandboxed(&ctx, c6_plan.as_bytes(), &sb);
    assert_eq!(rp.len(), 1);
    let rp_text = rp[0].to_string();
    assert!(!rp_text.contains(in_s));
    let plan_payload = rp[0]
        .pointer("/result/content/0/text")
        .and_then(Value::as_str)
        .expect("plan content text");
    let plan_json: Value = serde_json::from_str(plan_payload).expect("plan payload JSON");
    let plan_compact = plan_json.to_string();
    assert!(
        plan_compact.contains(r#""width":4"#) && !plan_compact.contains(r#""width":1"#),
        "c6_plan must inspect 4x4 sandbox sample_a, not 1x1 outside sentinel: {plan_compact}"
    );

    // Positional-array `DagSinkSpec` with `avif` format is rewritten to `qoi` inside sandbox.
    let _ = std::fs::remove_file(&sb.out_ppm);
    let c_avif = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"run","arguments":{{"input":"a.ppm","dag":{{"version":"{DAG_SCHEMA_VERSION}","sink":["{}","avif"],"nodes":[{{"id":"n0","op":"invert"}}]}}}}}}}}"#,
        out_avif_seq.display()
    );
    let _ = run_raw_mcp_sandboxed(&ctx, c_avif.as_bytes(), &sb);
    assert!(!out_avif_seq.exists(), "c_avif wrote outside sandbox");
    assert!(std::fs::read(&sb.out_ppm).unwrap().starts_with(b"qoif"));

    // Positional-array `params.arguments` is nulled out fail-closed.
    let c_args = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"convert","arguments":["{in_s}","{}"]}}}}"#,
        out_args_seq.display()
    );
    let ra = run_raw_mcp_sandboxed(&ctx, c_args.as_bytes(), &sb);
    assert_eq!(ra.len(), 1);
    assert!(!out_args_seq.exists(), "c_args wrote outside sandbox");
}
