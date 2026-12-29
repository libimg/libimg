#![forbid(unsafe_code)]

//! Boundary, schema, cost-accuracy, and parity tests for `libimg-agent` MCP `tools/call`
//! and the `libimg` CLI (`libimg plan --dry-run`, `env!("CARGO_BIN_EXE_libimg")`):
//! - every MCP tool (7/7) and every registered `OpRegistry` op (37/37: 22 point + 10
//!   spatial/stencil + 5 Porter-Duff) schema resolution, valid execution, and
//!   unknown-parameter rejection,
//! - invalid LLM inputs (`NaN`/`Inf`/`-Inf`, `f32`-overflowing `f64`, TOML `nan`/`inf`,
//!   `0x0`/OOB/overflow crop, out-of-schema negative/positive EV vs valid photographic
//!   negative EV in `[-20, 0)`, negative gamma/sigma/radius/abs_tol/coverage,
//!   huge radius/sigma, bad paths, malformed DAG topology, oversized lines/IDs/methods,
//!   header bombs, zero budgets, and non-escalating per-call budget clamping),
//! - `libimg plan --dry-run` analytical cost accuracy vs exact formula and actual `run`,
//! - JSON DAG (`libimg.dag@v1`) <-> `libimg::Pipeline` parity (deterministic + `proptest!`).

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufReader, Cursor, Read};
use std::path::Path;
use std::process::Command;

use libimg::{
    BorderMode, CodecFormat, DecodeCapabilities, DecodedImage, ImagePipelineExt, ImageSpec,
    ImgContext, Op, PixelFormat, ResourceBudget, SampleType, SpatialOp,
};
use libimg_agent::{
    AgentContext, BudgetVerdict, DAG_SCHEMA_VERSION, DRAFT_2020_12_SCHEMA_URI, DagDocument,
    DagMaskSpec, DryRunPlan, MAX_MCP_REQUEST_BYTES, MAX_MCP_RESPONSE_BYTES, MAX_PREVIEW_EDGE,
    RunReport, build_ops_catalog, diff_paths, dry_run_bytes, dry_run_path, run_dag_path,
    run_mcp_stdio,
};
use libimg_test::fuzz::{
    build_jpeg_sof0_bomb, build_png_header_bomb, build_pnm_header_bomb, build_qoi_header_bomb,
    build_tiff_ifd_cycle,
};
use libimg_test::generators::random_rgba_f32;
use proptest::prelude::*;
use serde_json::{Value, json};
use tempfile::TempDir;

fn prop_config(default_cases: u32) -> ProptestConfig {
    let mut cfg = if std::env::var_os("PROPTEST_CASES").is_some() {
        ProptestConfig::default()
    } else {
        ProptestConfig::with_cases(default_cases)
    };
    cfg.failure_persistence = None;
    cfg
}

fn libimg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_libimg")
}

fn write_image(path: &Path, img: &DecodedImage, fmt: CodecFormat) -> Vec<u8> {
    let ctx = ImgContext::default_context().expect("ctx");
    let bytes = ctx.encode_bytes(img, fmt).expect("encode");
    std::fs::write(path, &bytes).expect("write");
    bytes
}

fn make_image(w: u32, h: u32, fmt: PixelFormat, seed: u64) -> DecodedImage {
    let spec = ImageSpec::new(w, h, fmt).expect("spec");
    let px = random_rgba_f32(w, h, seed);
    DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), &px).expect("image")
}

fn mcp_raw_lines(ctx: &AgentContext, input: &[u8]) -> Vec<Value> {
    let mut out = Vec::new();
    run_mcp_stdio(ctx, Cursor::new(input), &mut out).expect("run_mcp_stdio must not fail");
    let text = std::str::from_utf8(&out).expect("MCP output must be valid UTF-8");
    let mut responses = Vec::new();
    for line in text.split_inclusive('\n') {
        assert!(
            line.len() <= MAX_MCP_RESPONSE_BYTES,
            "MCP response line {} B exceeds cap {MAX_MCP_RESPONSE_BYTES} B",
            line.len()
        );
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let val: Value = serde_json::from_str(trimmed).expect("valid JSON-RPC response");
            assert_eq!(val["jsonrpc"], "2.0");
            responses.push(val);
        }
    }
    responses
}

fn mcp_call(ctx: &AgentContext, tool: &str, arguments: Value) -> Value {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": tool,
            "arguments": arguments,
        }
    });
    let mut line = serde_json::to_vec(&req).expect("serialize req");
    line.push(b'\n');
    let mut resps = mcp_raw_lines(ctx, &line);
    assert_eq!(
        resps.len(),
        1,
        "expected 1 response for tools/call `{tool}`"
    );
    resps.pop().unwrap()
}

fn assert_tool_ok<'a>(resp: &'a Value, ctx: &str) -> &'a Value {
    assert!(
        resp.get("error").is_none(),
        "{ctx}: unexpected JSON-RPC error: {resp}"
    );
    let res = &resp["result"];
    assert_eq!(
        res["isError"], false,
        "{ctx}: expected isError=false, got {res}"
    );
    assert!(res["content"].is_array(), "{ctx}: missing content array");
    &res["structuredContent"]
}

fn assert_tool_err<'a>(resp: &'a Value, ctx: &str) -> &'a Value {
    assert!(
        resp.get("error").is_none(),
        "{ctx}: expected tool error, got RPC error: {resp}"
    );
    let res = &resp["result"];
    assert_eq!(
        res["isError"], true,
        "{ctx}: expected isError=true, got {res}"
    );
    let sc = &res["structuredContent"];
    assert!(
        sc["message"].as_str().is_some_and(|m| !m.is_empty()),
        "{ctx}: missing non-empty error message in {sc}"
    );
    sc
}

fn single_op_dag(op: &str, params: Value, binary: bool, source: Value) -> Value {
    let inputs = if binary {
        json!(["source", "source"])
    } else {
        json!(["source"])
    };
    json!({
        "version": DAG_SCHEMA_VERSION,
        "source": source,
        "nodes": [{
            "id": "n0",
            "inputs": inputs,
            "op": op,
            "params": params,
        }]
    })
}

/// Valid minimal fixture for all 37 registered `libimg.dag@v1` operators.
fn all_37_op_fixtures() -> Vec<(&'static str, bool, Value)> {
    vec![
        ("add", false, json!({ "value": [0.05, -0.05, 0.1, 0.0] })),
        ("mul", false, json!({ "value": [0.9, 1.1, 0.8, 1.0] })),
        (
            "fma",
            false,
            json!({ "mul": [0.8, 0.9, 1.0, 1.0], "add": 0.05 }),
        ),
        ("clamp", false, json!({ "min": 0.05, "max": 0.95 })),
        ("gamma", false, json!({ "gamma": [1.4, 0.8, 1.2, 1.0] })),
        (
            "levels",
            false,
            json!({ "in_min": 0.0, "in_max": 1.0, "gamma": 1.2, "out_min": 0.1, "out_max": 0.9 }),
        ),
        ("exposure", false, json!({ "ev": -1.0 })),
        ("white_balance", false, json!({ "scales": [1.1, 1.0, 0.9] })),
        (
            "color_matrix_3x3",
            false,
            json!({ "matrix": [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]] }),
        ),
        (
            "color_matrix_4x4",
            false,
            json!({
                "matrix": [
                    [0.9, 0.05, 0.05, 0.0],
                    [0.05, 0.9, 0.05, 0.0],
                    [0.05, 0.05, 0.9, 0.0],
                    [0.0, 0.0, 0.0, 1.0]
                ]
            }),
        ),
        ("invert", false, json!({})),
        (
            "threshold",
            false,
            json!({ "threshold": 0.5, "low": 0.0, "high": 1.0, "preserve_alpha": true }),
        ),
        ("lut_1d", false, json!({ "table": [0.0, 0.25, 0.75, 1.0] })),
        ("srgb_to_linear", false, json!({})),
        ("linear_to_srgb", false, json!({})),
        ("rgb_to_luma", false, json!({})),
        ("premul", false, json!({})),
        ("unpremul", false, json!({})),
        ("swizzle", false, json!({ "order": [2, 1, 0, 3] })),
        ("depth_convert", false, json!({ "from": "f32", "to": "u8" })),
        ("dither", false, json!({ "levels": 16, "seed": 7 })),
        (
            "tone_map",
            false,
            json!({ "curve": "agx", "exposure_ev": 0.25, "white_point": 4.0, "chroma_preserve": 0.5 }),
        ),
        (
            "mask_lerp",
            false,
            json!({ "target": [0.5, 0.25, 0.75, 1.0], "amount": 0.3 }),
        ),
        (
            "gaussian_blur",
            false,
            json!({ "sigma": 0.9, "mode": "read_through" }),
        ),
        ("box_blur", false, json!({ "radius": 1, "border": "clamp" })),
        ("sobel", false, json!({ "border": "zero" })),
        (
            "convolve_3x3",
            false,
            json!({
                "kernel": [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]],
                "border": "reflect"
            }),
        ),
        (
            "flip",
            false,
            json!({ "horizontal": true, "vertical": false }),
        ),
        ("rotate90", false, json!({ "quarter_turns": 1 })),
        (
            "crop",
            false,
            json!({ "x": 1, "y": 2, "width": 5, "height": 7 }),
        ),
        (
            "bilinear_resize",
            false,
            json!({ "dst_width": 9, "dst_height": 11, "border": "clamp" }),
        ),
        (
            "bicubic_resize",
            false,
            json!({ "dst_width": 9, "dst_height": 11, "border": "clamp" }),
        ),
        (
            "lanczos3_resize",
            false,
            json!({ "dst_width": 9, "dst_height": 11, "border": "clamp" }),
        ),
        (
            "geometry",
            false,
            json!({ "keystone_v": 5.0, "rotate_deg": -2.0, "auto_crop": true, "filter": "bicubic" }),
        ),
        (
            "apply_style",
            false,
            json!({ "ev": 0.25, "wb_temp": 300.0, "vignette": -0.15, "grain": 0.02, "grain_seed": 7 }),
        ),
        ("porter_duff_over", true, json!({ "coverage": 0.75 })),
        ("porter_duff_in", true, json!({ "coverage": 0.5 })),
        ("porter_duff_out", true, json!({ "coverage": 1.0 })),
        ("porter_duff_screen", true, json!({ "coverage": 0.25 })),
        ("porter_duff_multiply", true, json!({ "coverage": 0.0 })),
    ]
}

fn assert_all_refs_resolve(node: &Value, root: &Value, ctx: &str) {
    match node {
        Value::Object(map) => {
            if let Some(Value::String(r)) = map.get("$ref") {
                let ptr = r
                    .strip_prefix('#')
                    .unwrap_or_else(|| panic!("{ctx}: non-local $ref `{r}`"));
                assert!(root.pointer(ptr).is_some(), "{ctx}: dangling $ref `{r}`");
            }
            for v in map.values() {
                assert_all_refs_resolve(v, root, ctx);
            }
        }
        Value::Array(arr) => {
            for v in arr {
                assert_all_refs_resolve(v, root, ctx);
            }
        }
        _ => {}
    }
}

#[test]
fn mcp_every_tool_and_every_registered_op_schema_and_execution() {
    let ctx = AgentContext::default_context().unwrap();
    let dir = TempDir::new().unwrap();
    let in_path = dir.path().join("in.png");
    let img = make_image(13, 17, PixelFormat::RGBA8, 12345);
    write_image(&in_path, &img, CodecFormat::Png);
    let in_str = in_path.to_str().unwrap();

    // 1. tools/list advertises all 10 MCP tools with valid, self-contained inputSchemas.
    let list_resps = mcp_raw_lines(
        &ctx,
        b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}\n",
    );
    assert_eq!(list_resps.len(), 1);
    let tools = list_resps[0]["result"]["tools"].as_array().unwrap();
    let tool_names: BTreeSet<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        tool_names,
        BTreeSet::from([
            "probe",
            "ops",
            "plan",
            "run",
            "convert",
            "preview",
            "diff",
            "fit_style",
            "apply_style",
            "geometry",
        ])
    );
    for t in tools {
        let name = t["name"].as_str().unwrap();
        let schema = &t["inputSchema"];
        assert_eq!(schema["type"], "object", "tool `{name}` schema type");
        assert!(schema["properties"].is_object(), "tool `{name}` properties");
        assert_all_refs_resolve(schema, schema, name);
    }

    // 2. ops catalog + Draft 2020-12 JSON schema bundle match all 37 registered ops exactly.
    let ops_resp = mcp_call(&ctx, "ops", json!({}));
    let ops_cat = assert_tool_ok(&ops_resp, "ops catalog");
    let catalog_ids: BTreeSet<String> = ops_cat["ops"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["id"].as_str().unwrap().to_owned())
        .collect();

    let schema_resp = mcp_call(&ctx, "ops", json!({ "json_schema": true }));
    let bundle = assert_tool_ok(&schema_resp, "ops json_schema");
    assert_eq!(bundle["$schema"], DRAFT_2020_12_SCHEMA_URI);
    assert_all_refs_resolve(bundle, bundle, "registry bundle");
    let schema_ops = bundle["properties"]["ops"]["properties"]
        .as_object()
        .unwrap();
    let schema_ids: BTreeSet<String> = schema_ops.keys().cloned().collect();

    let fixtures = all_37_op_fixtures();
    let fixture_ids: BTreeSet<String> =
        fixtures.iter().map(|(id, _, _)| (*id).to_owned()).collect();
    assert_eq!(catalog_ids.len(), 40);
    assert_eq!(catalog_ids, schema_ids);
    assert_eq!(catalog_ids, fixture_ids);

    // 3. Exercise every single one of the 40 ops through MCP plan + run + unknown-param rejection.
    for (op_id, binary, params) in &fixtures {
        let op_schema = &schema_ops[*op_id];
        assert_eq!(op_schema["type"], "object", "{op_id}");
        assert!(op_schema["x-libimg-category"].is_string(), "{op_id}");
        for req_key in op_schema["required"].as_array().unwrap() {
            let k = req_key.as_str().unwrap();
            assert!(
                params.get(k).is_some(),
                "{op_id} fixture missing required `{k}`"
            );
            // Omitting a schema-required parameter must be rejected cleanly.
            let mut missing = params.as_object().unwrap().clone();
            missing.remove(k);
            let bad_dag = single_op_dag(
                op_id,
                Value::Object(missing),
                *binary,
                json!({ "path": in_str }),
            );
            let r = mcp_call(&ctx, "plan", json!({ "dag": bad_dag }));
            assert_tool_err(&r, &format!("{op_id} missing required `{k}`"));
        }

        let dag = single_op_dag(op_id, params.clone(), *binary, json!({ "path": in_str }));
        let plan_resp = mcp_call(&ctx, "plan", json!({ "dag": dag }));
        let plan_sc = assert_tool_ok(&plan_resp, &format!("plan {op_id}"));
        assert_eq!(plan_sc["verdict"]["status"], "pass", "plan verdict {op_id}");

        let out_path = dir.path().join(format!("out_{op_id}.png"));
        let run_resp = mcp_call(
            &ctx,
            "run",
            json!({
                "dag": dag,
                "output": out_path.to_str().unwrap(),
                "format": "png",
            }),
        );
        let run_sc = assert_tool_ok(&run_resp, &format!("run {op_id}"));
        assert_eq!(run_sc["content_hash"], plan_sc["content_hash"]);
        assert_eq!(
            run_sc["output_spec"]["width"],
            plan_sc["output_spec"]["width"]
        );
        assert_eq!(
            run_sc["output_spec"]["height"],
            plan_sc["output_spec"]["height"]
        );
        assert!(out_path.exists(), "output missing for {op_id}");

        // Unknown parameter key must be rejected for every op.
        let mut extra = params.as_object().unwrap().clone();
        extra.insert("hallucinated_llm_param".to_owned(), json!(123));
        let bad_dag = single_op_dag(
            op_id,
            Value::Object(extra),
            *binary,
            json!({ "width": 13, "height": 17 }),
        );
        let bad_resp = mcp_call(&ctx, "plan", json!({ "dag": bad_dag }));
        assert_tool_err(&bad_resp, &format!("{op_id} unknown param"));

        // Wrong input arity must be rejected for every op.
        let wrong_arity = single_op_dag(
            op_id,
            params.clone(),
            !binary,
            json!({ "width": 13, "height": 17 }),
        );
        let arity_resp = mcp_call(&ctx, "plan", json!({ "dag": wrong_arity }));
        assert_tool_err(&arity_resp, &format!("{op_id} wrong arity"));
    }

    // 4. Exercise remaining 4 MCP tools (probe, convert, preview, diff) + unknown tool.
    let probe_r = mcp_call(&ctx, "probe", json!({ "path": in_str }));
    let probe_sc = assert_tool_ok(&probe_r, "probe");
    assert_eq!(probe_sc["width"], 13);
    assert_eq!(probe_sc["height"], 17);

    let qoi_path = dir.path().join("conv.qoi");
    let conv_r = mcp_call(
        &ctx,
        "convert",
        json!({ "input": in_str, "output": qoi_path.to_str().unwrap(), "format": "qoi" }),
    );
    assert_tool_ok(&conv_r, "convert");

    let prev_r = mcp_call(&ctx, "preview", json!({ "input": in_str, "max_edge": 8 }));
    let prev_sc = assert_tool_ok(&prev_r, "preview");
    assert!(prev_sc["preview_width"].as_u64().unwrap() <= 8);
    assert!(prev_sc["preview_height"].as_u64().unwrap() <= 8);

    let diff_r = mcp_call(
        &ctx,
        "diff",
        json!({ "left": in_str, "right": qoi_path.to_str().unwrap(), "abs_tol": 0.0 }),
    );
    let diff_sc = assert_tool_ok(&diff_r, "diff");
    assert_eq!(diff_sc["exact_match"], true);

    let unk_r = mcp_call(&ctx, "delete_filesystem", json!({}));
    assert_tool_err(&unk_r, "unknown tool");
}

#[test]
fn mcp_rejects_invalid_llm_inputs_and_enforces_ev_schema_bounds() {
    let ctx = AgentContext::default_context().unwrap();
    let dir = TempDir::new().unwrap();
    let in_path = dir.path().join("in.png");
    let img = make_image(16, 16, PixelFormat::RGBA8, 77);
    write_image(&in_path, &img, CodecFormat::Png);
    let in_str = in_path.to_str().unwrap();
    let src = json!({ "path": in_str });

    // 1. Raw non-JSON NaN / Infinity / -Infinity / trailing garbage / invalid UTF-8 -> -32700.
    for raw in [
        br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"plan","arguments":{"dag":{"version":"libimg.dag@v1","source":{"width":8,"height":8},"nodes":[{"id":"n","op":"exposure","params":{"ev":NaN}}]}}}}"#.as_slice(),
        br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"plan","arguments":{"dag":{"version":"libimg.dag@v1","source":{"width":8,"height":8},"nodes":[{"id":"n","op":"exposure","params":{"ev":Infinity}}]}}}}"#.as_slice(),
        br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"plan","arguments":{"dag":{"version":"libimg.dag@v1","source":{"width":8,"height":8},"nodes":[{"id":"n","op":"exposure","params":{"ev":-Infinity}}]}}}}"#.as_slice(),
        br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"diff","arguments":{"left":"a","right":"b","abs_tol":NaN}}}"#.as_slice(),
        br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"plan","arguments":{"dag":{"version":"libimg.dag@v1","nodes":[{"id":"n","op":"exposure","params":{"ev":1e999}}]}}}}"#.as_slice(),
        b"{not valid json".as_slice(),
        b"\xff\xfe\x00\x01".as_slice(),
    ] {
        let mut buf = raw.to_vec();
        buf.push(b'\n');
        let resps = mcp_raw_lines(&ctx, &buf);
        assert_eq!(resps.len(), 1);
        assert_eq!(resps[0]["error"]["code"], -32700, "raw={raw:?} resp={}", resps[0]);
    }

    // 2. TOML native nan / inf / -inf and direct Rust f32::NAN / f32::INFINITY rejected cleanly.
    for bad_lit in ["nan", "inf", "-inf", "+inf"] {
        let toml_src = format!(
            "version = \"{DAG_SCHEMA_VERSION}\"\n[source]\nwidth = 8\nheight = 8\n[[nodes]]\nid = \"n\"\nop = \"exposure\"\n[nodes.params]\nev = {bad_lit}\n"
        );
        let res = DagDocument::from_toml_str(&toml_src).and_then(|d| d.validate(&ctx));
        assert!(res.is_err(), "TOML ev={bad_lit} must fail");
    }
    for bad_sigma in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 256.01] {
        let m = DagMaskSpec::FeatherGaussian {
            inner: Box::new(DagMaskSpec::Full),
            sigma: bad_sigma,
        };
        assert!(m.validate().is_err(), "mask sigma={bad_sigma} must fail");
    }
    for bad_tol in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-9, -1.0] {
        assert!(diff_paths(&in_path, &in_path, bad_tol, &ctx).is_err());
    }

    // 3. Photographic EV contract: in-schema negative EV in [-20, 0) is valid (darkens by 2^ev),
    //    while out-of-schema negative/positive EV and non-finite/overflowing EV are rejected.
    for valid_ev in [-20.0, -2.5, -1.0, -0.0, 0.0, 1.0, 20.0] {
        let dag = single_op_dag("exposure", json!({ "ev": valid_ev }), false, src.clone());
        let r = mcp_call(&ctx, "plan", json!({ "dag": dag }));
        assert_tool_ok(&r, &format!("valid exposure ev={valid_ev}"));
    }

    // 4. Invalid op parameters (strings "NaN"/"Inf", f32-overflowing f64, out-of-range EV,
    //    0x0/OOB/overflow crop, huge radius/sigma, negative parameters, bad enums/arrays).
    let bad_ops: Vec<(&str, &str, bool, Value)> = vec![
        ("ev str NaN", "exposure", false, json!({ "ev": "NaN" })),
        ("ev str Inf", "exposure", false, json!({ "ev": "Inf" })),
        (
            "ev str -Infinity",
            "exposure",
            false,
            json!({ "ev": "-Infinity" }),
        ),
        ("ev null", "exposure", false, json!({ "ev": null })),
        ("ev bool", "exposure", false, json!({ "ev": true })),
        ("ev f32 +overflow", "exposure", false, json!({ "ev": 1e39 })),
        (
            "ev f32 -overflow",
            "exposure",
            false,
            json!({ "ev": -1e39 }),
        ),
        ("ev -1e300", "exposure", false, json!({ "ev": -1e300 })),
        (
            "ev below schema -20.1",
            "exposure",
            false,
            json!({ "ev": -20.1 }),
        ),
        (
            "ev below schema -100",
            "exposure",
            false,
            json!({ "ev": -100.0 }),
        ),
        (
            "ev below schema -1e30",
            "exposure",
            false,
            json!({ "ev": -1e30 }),
        ),
        (
            "ev above schema 20.1",
            "exposure",
            false,
            json!({ "ev": 20.1 }),
        ),
        (
            "ev above schema 100",
            "exposure",
            false,
            json!({ "ev": 100.0 }),
        ),
        (
            "ev overflow gain 200",
            "exposure",
            false,
            json!({ "ev": 200.0 }),
        ),
        (
            "add f32 overflow",
            "add",
            false,
            json!({ "value": [1e300, 0.0, 0.0, 0.0] }),
        ),
        ("gamma zero", "gamma", false, json!({ "gamma": 0.0 })),
        ("gamma negative", "gamma", false, json!({ "gamma": -2.2 })),
        (
            "clamp inverted",
            "clamp",
            false,
            json!({ "min": 0.8, "max": 0.2 }),
        ),
        (
            "levels degenerate",
            "levels",
            false,
            json!({ "in_min": 0.5, "in_max": 0.5 }),
        ),
        (
            "levels neg gamma",
            "levels",
            false,
            json!({ "gamma": -1.0 }),
        ),
        (
            "levels out overflow",
            "levels",
            false,
            json!({ "out_min": -3e38, "out_max": 3e38 }),
        ),
        (
            "wb overflow",
            "white_balance",
            false,
            json!({ "scales": [1e300, 1.0, 1.0] }),
        ),
        (
            "wb str NaN",
            "white_balance",
            false,
            json!({ "scales": ["NaN", 1.0, 1.0] }),
        ),
        (
            "wb wrong len",
            "white_balance",
            false,
            json!({ "scales": [1.0, 1.0] }),
        ),
        ("lut empty", "lut_1d", false, json!({ "table": [] })),
        ("lut len 1", "lut_1d", false, json!({ "table": [0.5] })),
        (
            "lut overflow",
            "lut_1d",
            false,
            json!({ "table": [0.0, 1e300] }),
        ),
        (
            "swizzle oob",
            "swizzle",
            false,
            json!({ "order": [0, 1, 2, 4] }),
        ),
        (
            "depth bad dtype",
            "depth_convert",
            false,
            json!({ "from": "f64", "to": "u8" }),
        ),
        ("dither levels 0", "dither", false, json!({ "levels": 0 })),
        ("dither levels 1", "dither", false, json!({ "levels": 1 })),
        (
            "tone_map bad curve",
            "tone_map",
            false,
            json!({ "curve": "bogus" }),
        ),
        (
            "tone_map zero white_point",
            "tone_map",
            false,
            json!({ "curve": "reinhard", "white_point": 0.0 }),
        ),
        (
            "mask_lerp product overflow",
            "mask_lerp",
            false,
            json!({ "target": 3e38, "amount": 10.0 }),
        ),
        (
            "mask_lerp amount overflow",
            "mask_lerp",
            false,
            json!({ "target": 0.5, "amount": 1e300 }),
        ),
        (
            "crop 0x0",
            "crop",
            false,
            json!({ "x": 0, "y": 0, "width": 0, "height": 0 }),
        ),
        (
            "crop 0x5",
            "crop",
            false,
            json!({ "x": 0, "y": 0, "width": 0, "height": 5 }),
        ),
        (
            "crop 5x0",
            "crop",
            false,
            json!({ "x": 0, "y": 0, "width": 5, "height": 0 }),
        ),
        (
            "crop neg x",
            "crop",
            false,
            json!({ "x": -1, "y": 0, "width": 4, "height": 4 }),
        ),
        (
            "crop oob",
            "crop",
            false,
            json!({ "x": 10, "y": 10, "width": 10, "height": 10 }),
        ),
        (
            "crop u32 overflow",
            "crop",
            false,
            json!({ "x": u32::MAX, "y": 0, "width": 1, "height": 1 }),
        ),
        (
            "resize 0x0",
            "bilinear_resize",
            false,
            json!({ "dst_width": 0, "dst_height": 0 }),
        ),
        (
            "resize neg",
            "bilinear_resize",
            false,
            json!({ "dst_width": -8, "dst_height": 8 }),
        ),
        (
            "resize bad border",
            "bilinear_resize",
            false,
            json!({ "dst_width": 4, "dst_height": 4, "border": "wrap" }),
        ),
        ("box_blur neg", "box_blur", false, json!({ "radius": -3 })),
        (
            "box_blur float",
            "box_blur",
            false,
            json!({ "radius": 1.5 }),
        ),
        ("box_blur 513", "box_blur", false, json!({ "radius": 513 })),
        (
            "box_blur u32::MAX",
            "box_blur",
            false,
            json!({ "radius": u32::MAX }),
        ),
        (
            "box_blur u64::MAX",
            "box_blur",
            false,
            json!({ "radius": u64::MAX }),
        ),
        (
            "gaussian neg",
            "gaussian_blur",
            false,
            json!({ "sigma": -1.0 }),
        ),
        (
            "gaussian 256.1",
            "gaussian_blur",
            false,
            json!({ "sigma": 256.1 }),
        ),
        (
            "gaussian 1e10",
            "gaussian_blur",
            false,
            json!({ "sigma": 1e10 }),
        ),
        (
            "gaussian 1e300",
            "gaussian_blur",
            false,
            json!({ "sigma": 1e300 }),
        ),
        (
            "gaussian bad mode",
            "gaussian_blur",
            false,
            json!({ "sigma": 1.0, "mode": "mirror" }),
        ),
        (
            "convolve overflow",
            "convolve_3x3",
            false,
            json!({ "kernel": [[1e300, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]] }),
        ),
        (
            "pd cov neg",
            "porter_duff_over",
            true,
            json!({ "coverage": -0.01 }),
        ),
        (
            "pd cov >1",
            "porter_duff_over",
            true,
            json!({ "coverage": 1.01 }),
        ),
        (
            "pd cov 1e300",
            "porter_duff_over",
            true,
            json!({ "coverage": 1e300 }),
        ),
        ("unknown op", "magic_enhance", false, json!({})),
    ];
    let never_out = dir.path().join("must_not_exist.png");
    for (label, op, binary, params) in bad_ops {
        let dag = single_op_dag(op, params, binary, src.clone());
        let pr = mcp_call(&ctx, "plan", json!({ "dag": dag }));
        assert_tool_err(&pr, &format!("plan {label}"));
        let rr = mcp_call(
            &ctx,
            "run",
            json!({ "dag": dag, "output": never_out.to_str().unwrap() }),
        );
        assert_tool_err(&rr, &format!("run {label}"));
        assert!(!never_out.exists(), "{label} created output file on error");
    }

    // 5. Invalid masks, source dims, and DAG topology.
    let mut deep_mask = json!({ "kind": "full" });
    for _ in 0..=ctx.budget().max_recursion_depth + 1 {
        deep_mask = json!({ "kind": "invert", "inner": deep_mask });
    }
    let too_many_nodes: Vec<Value> = (0..=ctx.budget().max_recursion_depth)
        .map(|i| json!({ "id": format!("n{i}"), "op": "invert", "params": {} }))
        .collect();
    let bad_dags = vec![
        (
            "wrong version",
            json!({ "version": "libimg.dag@v99", "source": { "width": 8, "height": 8 }, "nodes": [] }),
        ),
        (
            "0x0 source",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 0, "height": 0 }, "nodes": [] }),
        ),
        (
            "missing source",
            json!({ "version": DAG_SCHEMA_VERSION, "nodes": [] }),
        ),
        (
            "unknown dag field",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "nodes": [], "exec": "rm" }),
        ),
        (
            "empty node id",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "nodes": [{ "id": "  ", "op": "invert" }] }),
        ),
        (
            "reserved source id",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "nodes": [{ "id": "source", "op": "invert" }] }),
        ),
        (
            "dup node id",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "nodes": [{ "id": "a", "op": "invert" }, { "id": "a", "op": "invert" }] }),
        ),
        (
            "self cycle",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "nodes": [{ "id": "a", "inputs": ["a"], "op": "invert" }] }),
        ),
        (
            "2-cycle",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "nodes": [{ "id": "a", "inputs": ["b"], "op": "invert" }, { "id": "b", "inputs": ["a"], "op": "invert" }] }),
        ),
        (
            "dangling input",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "nodes": [{ "id": "a", "inputs": ["ghost"], "op": "invert" }] }),
        ),
        (
            "multi sink",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "nodes": [{ "id": "a", "inputs": ["source"], "op": "invert" }, { "id": "b", "inputs": ["source"], "op": "invert" }] }),
        ),
        (
            "pd dim mismatch",
            json!({
                "version": DAG_SCHEMA_VERSION,
                "source": { "width": 8, "height": 8 },
                "nodes": [
                    { "id": "c", "inputs": ["source"], "op": "crop", "params": { "width": 4, "height": 4 } },
                    { "id": "p", "inputs": ["c", "source"], "op": "porter_duff_over", "params": {} }
                ]
            }),
        ),
        (
            "mask 0x0 rect",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "mask": { "kind": "rect", "x": 0, "y": 0, "width": 0, "height": 0 }, "nodes": [] }),
        ),
        (
            "mask dilate huge",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "mask": { "kind": "dilate", "radius": 513, "inner": { "kind": "full" } }, "nodes": [] }),
        ),
        (
            "mask erode u32::MAX",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "mask": { "kind": "erode", "radius": u32::MAX, "inner": { "kind": "full" } }, "nodes": [] }),
        ),
        (
            "mask feather 1e300",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "mask": { "kind": "feather_gaussian", "sigma": 1e300, "inner": { "kind": "full" } }, "nodes": [] }),
        ),
        (
            "mask too deep",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "mask": deep_mask, "nodes": [] }),
        ),
        (
            "too many nodes",
            json!({ "version": DAG_SCHEMA_VERSION, "source": { "width": 8, "height": 8 }, "nodes": too_many_nodes }),
        ),
    ];
    for (label, dag) in bad_dags {
        let r = mcp_call(&ctx, "plan", json!({ "dag": dag }));
        // Deeply nested JSON may hit serde_json's recursion limit (-32700) or tool error.
        if label == "mask too deep" && r.get("error").is_some() {
            assert_eq!(r["error"]["code"], -32700);
        } else {
            assert_tool_err(&r, label);
        }
    }

    // 6. Bad paths across probe, plan, run, convert, preview, diff + bad preview/diff args.
    let missing = dir.path().join("does_not_exist.png");
    let bad_parent = dir.path().join("no_such_dir").join("out.png");
    let dir_str = dir.path().to_str().unwrap().to_owned();
    for bad_path in [
        String::new(),
        missing.to_str().unwrap().to_owned(),
        dir_str,
        format!("{in_str}\0evil"),
    ] {
        assert_tool_err(
            &mcp_call(&ctx, "probe", json!({ "path": bad_path })),
            "probe bad path",
        );
        let dag = single_op_dag("invert", json!({}), false, json!({ "path": bad_path }));
        assert_tool_err(
            &mcp_call(&ctx, "plan", json!({ "dag": dag })),
            "plan bad path",
        );
        assert_tool_err(
            &mcp_call(&ctx, "run", json!({ "dag": dag })),
            "run bad path",
        );
        assert_tool_err(
            &mcp_call(
                &ctx,
                "convert",
                json!({ "input": bad_path, "output": never_out.to_str().unwrap() }),
            ),
            "convert bad input",
        );
        assert_tool_err(
            &mcp_call(&ctx, "preview", json!({ "input": bad_path })),
            "preview bad path",
        );
        assert_tool_err(
            &mcp_call(&ctx, "diff", json!({ "left": bad_path, "right": in_str })),
            "diff bad left",
        );
    }
    assert_tool_err(
        &mcp_call(
            &ctx,
            "convert",
            json!({ "input": in_str, "output": bad_parent.to_str().unwrap() }),
        ),
        "convert missing parent dir",
    );
    assert_tool_err(
        &mcp_call(&ctx, "preview", json!({ "input": in_str, "max_edge": 0 })),
        "preview max_edge 0",
    );
    assert_tool_err(
        &mcp_call(
            &ctx,
            "preview",
            json!({ "input": in_str, "max_edge": MAX_PREVIEW_EDGE + 1 }),
        ),
        "preview max_edge huge",
    );
    assert_tool_err(
        &mcp_call(
            &ctx,
            "diff",
            json!({ "left": in_str, "right": in_str, "abs_tol": -0.5 }),
        ),
        "diff neg abs_tol",
    );
    assert_tool_err(
        &mcp_call(
            &ctx,
            "diff",
            json!({ "left": in_str, "right": in_str, "abs_tol": "NaN" }),
        ),
        "diff str NaN abs_tol",
    );

    // 7. JSON-RPC framing edge cases: oversized id, huge unknown method, missing jsonrpc,
    //    notification (no reply), explicit null id (must reply), oversized request line.
    let huge_id = "x".repeat(4096);
    let huge_method = "m".repeat(MAX_MCP_RESPONSE_BYTES + 1024);
    let framing = format!(
        "{}\n{}\n{}\n{}\n{}\n",
        json!({ "jsonrpc": "2.0", "id": huge_id, "method": "ping" }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": huge_method }),
        json!({ "id": 3, "method": "ping" }),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        json!({ "jsonrpc": "2.0", "id": null, "method": "ping" }),
    );
    let resps = mcp_raw_lines(&ctx, framing.as_bytes());
    assert_eq!(resps.len(), 4);
    assert!(
        resps[0]["id"].is_null(),
        "oversized id must sanitize to null"
    );
    assert_eq!(resps[1]["error"]["code"], -32601);
    assert_eq!(resps[2]["error"]["code"], -32600);
    assert!(resps[3]["id"].is_null());
    assert!(resps[3]["result"].is_object());

    // Streamed line strictly exceeding MAX_MCP_REQUEST_BYTES followed by a valid ping.
    let oversized = std::io::repeat(b'a')
        .take((MAX_MCP_REQUEST_BYTES + 16) as u64)
        .chain(Cursor::new(
            b"\n{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\"}\n".as_slice(),
        ));
    let mut out = Vec::new();
    run_mcp_stdio(&ctx, BufReader::new(oversized), &mut out).unwrap();
    let lines: Vec<Value> = std::str::from_utf8(&out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["error"]["code"], -32600);
    assert_eq!(lines[1]["id"], 9);
    assert!(lines[1]["result"].is_object());
}

#[test]
fn mcp_rejects_bomb_budgets_and_never_escalates_server_budget() {
    let dir = TempDir::new().unwrap();
    let ctx = AgentContext::default_context().unwrap();

    // Header bombs & TIFF IFD cycle must never execute or panic.
    let bombs = vec![
        (
            "bomb.png",
            build_png_header_bomb(200_000, 200_000, 8, 6, &[]),
        ),
        ("bomb.jpg", build_jpeg_sof0_bomb(65_000, 65_000, 3)),
        (
            "bomb.ppm",
            build_pnm_header_bomb("P6", 200_000, 200_000, 255),
        ),
        ("bomb.qoi", build_qoi_header_bomb(200_000, 200_000, 4)),
        ("cycle_le.tif", build_tiff_ifd_cycle(false)),
        ("cycle_be.tif", build_tiff_ifd_cycle(true)),
    ];
    let never_out = dir.path().join("bomb_out.png");
    for (name, bytes) in bombs {
        let p = dir.path().join(name);
        std::fs::write(&p, &bytes).unwrap();
        let ps = p.to_str().unwrap();
        let dag = single_op_dag("invert", json!({}), false, json!({ "path": ps }));

        // plan either returns a structured tool error or a BudgetVerdict::Fail.
        let pr = mcp_call(
            &ctx,
            "plan",
            json!({ "dag": dag, "max_width": 4096, "max_height": 4096, "max_mem": 1_048_576 }),
        );
        if pr["result"]["isError"] == false {
            assert_eq!(
                pr["result"]["structuredContent"]["verdict"]["status"], "fail",
                "{name}: expected fail verdict, got {pr}"
            );
        }
        // run, convert, preview must all reject cleanly without creating output.
        assert_tool_err(
            &mcp_call(
                &ctx,
                "run",
                json!({ "dag": dag, "output": never_out.to_str().unwrap(), "max_width": 4096, "max_height": 4096, "max_mem": 1_048_576 }),
            ),
            &format!("run {name}"),
        );
        assert_tool_err(
            &mcp_call(
                &ctx,
                "convert",
                json!({ "input": ps, "output": never_out.to_str().unwrap(), "max_width": 4096, "max_height": 4096, "max_mem": 1_048_576 }),
            ),
            &format!("convert {name}"),
        );
        assert_tool_err(
            &mcp_call(
                &ctx,
                "preview",
                json!({ "input": ps, "max_width": 4096, "max_height": 4096, "max_mem": 1_048_576 }),
            ),
            &format!("preview {name}"),
        );
        assert!(!never_out.exists(), "{name} wrote output");
    }

    // Small valid image + resize bomb (100_000 x 100_000) must fail plan verdict & run.
    let small_path = dir.path().join("small.png");
    write_image(
        &small_path,
        &make_image(32, 32, PixelFormat::RGBA8, 9),
        CodecFormat::Png,
    );
    let small_str = small_path.to_str().unwrap();
    let resize_bomb = single_op_dag(
        "bilinear_resize",
        json!({ "dst_width": 100_000, "dst_height": 100_000 }),
        false,
        json!({ "path": small_str }),
    );
    let pr = mcp_call(&ctx, "plan", json!({ "dag": resize_bomb }));
    let psc = assert_tool_ok(&pr, "plan resize bomb");
    assert_eq!(psc["verdict"]["status"], "fail");
    assert_tool_err(
        &mcp_call(
            &ctx,
            "run",
            json!({ "dag": resize_bomb, "output": never_out.to_str().unwrap() }),
        ),
        "run resize bomb",
    );

    // 1x129 -> 4096x1 lanczos3_resize: in + src_f32 + dst_f32 (~68 KiB) fits in 256 KiB,
    // but the 129-row resample ring + tap tables (~8.25 MiB) must trigger BUDGET_EXCEEDED
    // in both `plan` and `run`.
    let tall_path = dir.path().join("tall_1x129.png");
    write_image(
        &tall_path,
        &make_image(1, 129, PixelFormat::GRAY8, 17),
        CodecFormat::Png,
    );
    let scratch_bomb = single_op_dag(
        "lanczos3_resize",
        json!({ "dst_width": 4096, "dst_height": 1 }),
        false,
        json!({ "path": tall_path.to_str().unwrap() }),
    );
    let tight_ctx = AgentContext::new(ResourceBudget {
        max_live_bytes: 256 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let spr = mcp_call(&tight_ctx, "plan", json!({ "dag": scratch_bomb }));
    let spsc = assert_tool_ok(&spr, "plan lanczos3 scratch bomb");
    assert_eq!(spsc["verdict"]["status"], "fail");
    let scratch_doc: DagDocument = serde_json::from_value(scratch_bomb).unwrap();
    let run_err = run_dag_path(
        &scratch_doc,
        Some(&tall_path),
        Some(&never_out),
        Some("png"),
        &tight_ctx,
    )
    .unwrap_err();
    assert_eq!(run_err.code.as_ref(), "BUDGET_EXCEEDED", "got {run_err:?}");
    assert!(!never_out.exists(), "lanczos3 scratch bomb wrote output");

    // Zero / negative budget overrides rejected cleanly.
    for bad_budget in [
        json!({ "path": small_str, "max_width": 0 }),
        json!({ "path": small_str, "max_height": 0 }),
        json!({ "path": small_str, "max_mem": 0 }),
        json!({ "path": small_str, "max_bytes_read": 0 }),
        json!({ "path": small_str, "timeout_ms": 0 }),
        json!({ "path": small_str, "max_mem": -1 }),
    ] {
        assert_tool_err(
            &mcp_call(&ctx, "probe", bad_budget.clone()),
            &format!("budget {bad_budget}"),
        );
    }

    // Per-call budget args MUST NOT escalate above the server's AgentContext ceiling.
    let tight = ResourceBudget {
        max_width: 16,
        max_height: 16,
        max_live_bytes: 1024,
        ..ResourceBudget::default()
    };
    let tight_ctx = AgentContext::new(tight).unwrap();
    let dag = single_op_dag("invert", json!({}), false, json!({ "path": small_str }));
    let escalated = mcp_call(
        &tight_ctx,
        "run",
        json!({
            "dag": dag,
            "max_width": u32::MAX,
            "max_height": u32::MAX,
            "max_mem": u64::MAX,
            "max_bytes_read": u64::MAX,
            "timeout_ms": u64::MAX,
        }),
    );
    assert_tool_err(&escalated, "budget escalation must remain clamped and fail");
}

#[test]
fn cli_plan_dry_run_cost_accuracy_matches_formula_and_execution() {
    let dir = TempDir::new().unwrap();
    let ctx = AgentContext::default_context().unwrap();

    // 1. Exact analytical cost on synthetic source (RGBA8, 4 B/px) + fusion adds 0 extra bytes.
    let (w, h) = (130u64, 70u64);
    let px = w * h;
    let in_raster = px * 4;
    let dag_1 = json!({
        "version": DAG_SCHEMA_VERSION,
        "source": { "width": w, "height": h },
        "nodes": [{ "id": "a", "op": "exposure", "params": { "ev": -0.5 } }]
    });
    let dag_3 = json!({
        "version": DAG_SCHEMA_VERSION,
        "source": { "width": w, "height": h },
        "nodes": [
            { "id": "a", "op": "exposure", "params": { "ev": -0.5 } },
            { "id": "b", "op": "gamma", "params": { "gamma": 1.2 } },
            { "id": "c", "op": "invert", "params": {} }
        ]
    });
    let p1 = dry_run_bytes(&serde_json::from_value(dag_1).unwrap(), None, &ctx).unwrap();
    let p3 = dry_run_bytes(&serde_json::from_value(dag_3).unwrap(), None, &ctx).unwrap();
    assert_eq!(p1.peak_live_bytes, in_raster + px * 16);
    assert_eq!(p1.total_alloc_bytes, in_raster + px * 16 + in_raster);
    assert_eq!(
        p3.peak_live_bytes, p1.peak_live_bytes,
        "fused ops add 0 peak bytes"
    );
    assert_eq!(
        p3.total_alloc_bytes, p1.total_alloc_bytes,
        "fused ops add 0 alloc bytes"
    );
    assert_eq!(p3.fusion_plan.raw_op_count, 3);
    assert_eq!(p3.fusion_plan.fused_stage_count, 1);
    assert_eq!(p3.estimated_bytes_read, 0);

    // 2. Real QOI (8-bit, 4 B/px) and PNG (16-bit max_bit_depth, 8 B/px) via `libimg plan --dry-run --json`.
    let img = make_image(65, 33, PixelFormat::RGBA8, 2026);
    let qoi_path = dir.path().join("src.qoi");
    let qoi_bytes = write_image(&qoi_path, &img, CodecFormat::Qoi);
    let dag_json = json!({
        "version": DAG_SCHEMA_VERSION,
        "nodes": [
            { "id": "e", "op": "exposure", "params": { "ev": -0.25 } },
            { "id": "i", "op": "invert", "params": {} },
            { "id": "b", "op": "box_blur", "params": { "radius": 2, "border": "clamp" } },
            { "id": "c", "op": "crop", "params": { "x": 3, "y": 4, "width": 20, "height": 15 } }
        ]
    });
    let dag_path = dir.path().join("pipe.json");
    std::fs::write(&dag_path, serde_json::to_vec(&dag_json).unwrap()).unwrap();

    let out = Command::new(libimg_bin())
        .args([
            "--json",
            "plan",
            "--dry-run",
            dag_path.to_str().unwrap(),
            "--input",
            qoi_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn libimg plan --dry-run");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cli_plan: DryRunPlan = serde_json::from_slice(&out.stdout).expect("parse DryRunPlan");

    let doc: DagDocument = serde_json::from_value(dag_json).unwrap();
    let api_plan = dry_run_path(&doc, Some(&qoi_path), &ctx).unwrap();
    assert_eq!(cli_plan, api_plan);
    assert!(cli_plan.verdict.is_pass());
    assert_eq!(
        (cli_plan.input_spec.width, cli_plan.input_spec.height),
        (65, 33)
    );
    assert_eq!(
        (cli_plan.output_spec.width, cli_plan.output_spec.height),
        (20, 15)
    );
    assert_eq!(cli_plan.fusion_plan.raw_op_count, 4);
    assert_eq!(cli_plan.fusion_plan.fused_stage_count, 3); // (e+i), b, c
    assert_eq!(cli_plan.halo_plan.total_halo_radius, (2, 2));
    assert_eq!(cli_plan.estimated_bytes_read, qoi_bytes.len() as u64);

    let in_px = 65u64 * 33;
    let out_px = 20u64 * 15;
    let bpp = cli_plan.input_spec.format.bytes_per_pixel().unwrap() as u64;
    // box_blur(radius=2, clamp) holds in_raster + src_f32 + dst_f32 + 5-row ring scratch.
    let blur_scratch = 5u64 * 65 * 16;
    let expected_peak = in_px * bpp + 32 * in_px + blur_scratch;
    let expected_total =
        in_px * bpp + 16 * in_px + 32 * in_px + blur_scratch + 16 * (in_px + out_px) + out_px * bpp;
    assert_eq!(cli_plan.peak_live_bytes, expected_peak);
    assert_eq!(cli_plan.total_alloc_bytes, expected_total);
    assert!(cli_plan.total_alloc_bytes >= cli_plan.peak_live_bytes);

    // Compare against actual execution telemetry.
    let out_png = dir.path().join("out.png");
    let run_rep: RunReport =
        run_dag_path(&doc, Some(&qoi_path), Some(&out_png), Some("png"), &ctx).unwrap();
    assert_eq!(run_rep.content_hash, cli_plan.content_hash);
    assert_eq!(
        (run_rep.output_spec.width, run_rep.output_spec.height),
        (cli_plan.output_spec.width, cli_plan.output_spec.height)
    );
    assert_eq!(
        run_rep.io_snapshot.bytes_read,
        cli_plan.estimated_bytes_read
    );

    // 3. Tight `--max-mem` just below `peak_live_bytes` exits 2 with Fail verdict;
    //    exact `peak_live_bytes` exits 0 with Pass verdict.
    let fail_out = Command::new(libimg_bin())
        .args([
            "--json",
            "--max-mem",
            &(cli_plan.peak_live_bytes - 1).to_string(),
            "plan",
            "--dry-run",
            dag_path.to_str().unwrap(),
            "--input",
            qoi_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(fail_out.status.code(), Some(2));
    let fail_plan: DryRunPlan = serde_json::from_slice(&fail_out.stdout).unwrap();
    assert!(matches!(fail_plan.verdict, BudgetVerdict::Fail { .. }));

    let pass_out = Command::new(libimg_bin())
        .args([
            "--json",
            "--max-mem",
            &cli_plan.peak_live_bytes.to_string(),
            "plan",
            "--dry-run",
            dag_path.to_str().unwrap(),
            "--input",
            qoi_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(pass_out.status.code(), Some(0));
}

#[test]
fn json_dag_matches_pipeline_for_all_8_spatial_ops() {
    let dir = TempDir::new().unwrap();
    let ctx = AgentContext::default_context().unwrap();
    let img = make_image(17, 13, PixelFormat::RGBA8, 555);
    let in_path = dir.path().join("in.png");
    write_image(&in_path, &img, CodecFormat::Png);

    let cases: Vec<(&str, Value, SpatialOp, u8)> = vec![
        (
            "box_blur",
            json!({ "radius": 2, "border": "reflect" }),
            SpatialOp::BoxBlur {
                radius: 2,
                border: BorderMode::Reflect,
            },
            0,
        ),
        (
            "gaussian_blur",
            json!({ "sigma": 1.1, "mode": "read_through" }),
            SpatialOp::SeparableGaussian {
                sigma: 1.1,
                border: BorderMode::Clamp,
            },
            1,
        ),
        (
            "sobel",
            json!({ "border": "zero" }),
            SpatialOp::Sobel {
                border: BorderMode::Zero,
            },
            0,
        ),
        (
            "convolve_3x3",
            json!({ "kernel": [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], "border": "clamp" }),
            SpatialOp::Convolve3x3 {
                kernel: [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]],
                border: BorderMode::Clamp,
            },
            0,
        ),
        (
            "flip",
            json!({ "horizontal": true, "vertical": true }),
            SpatialOp::Flip {
                horizontal: true,
                vertical: true,
            },
            0,
        ),
        (
            "rotate90",
            json!({ "quarter_turns": 3 }),
            SpatialOp::Rotate90 { quarter_turns: 3 },
            0,
        ),
        (
            "crop",
            json!({ "x": 2, "y": 3, "width": 9, "height": 7 }),
            SpatialOp::Crop {
                x: 2,
                y: 3,
                width: 9,
                height: 7,
            },
            0,
        ),
        (
            "bilinear_resize",
            json!({ "dst_width": 11, "dst_height": 19, "border": "clamp" }),
            SpatialOp::BilinearResize {
                dst_width: 11,
                dst_height: 19,
                border: BorderMode::Clamp,
            },
            0,
        ),
    ];

    for (op_id, params, sp, max_lsb) in cases {
        let dag_val = single_op_dag(
            op_id,
            params,
            false,
            json!({ "path": in_path.to_str().unwrap() }),
        );
        let doc: DagDocument = serde_json::from_value(dag_val).unwrap();
        let out_path = dir.path().join(format!("{op_id}.png"));
        run_dag_path(&doc, None, Some(&out_path), Some("png"), &ctx).unwrap();
        let dag_img = ctx
            .img()
            .decode_bytes(&std::fs::read(&out_path).unwrap())
            .unwrap();
        let pipe_img = img.pipeline_with(ctx.img()).spatial(sp).run().unwrap();
        assert_eq!(dag_img.dimensions(), pipe_img.dimensions(), "{op_id}");
        assert_eq!(dag_img.data.len(), pipe_img.data.len(), "{op_id}");
        for (i, (&a, &b)) in dag_img.data.iter().zip(pipe_img.data.iter()).enumerate() {
            assert!(
                a.abs_diff(b) <= max_lsb,
                "{op_id} byte {i}: dag={a} pipeline={b} (max_lsb={max_lsb})"
            );
        }
    }
}

fn arb_json_point_op() -> impl Strategy<Value = (String, Value, Op)> {
    prop_oneof![
        prop::array::uniform4(-0.4f32..=0.4).prop_map(|v| (
            "add".to_owned(),
            json!({ "value": v }),
            Op::Add { value: v },
        )),
        prop::array::uniform4(0.2f32..=1.5).prop_map(|v| (
            "mul".to_owned(),
            json!({ "value": v }),
            Op::Mul { value: v },
        )),
        (-3.0f32..=2.0).prop_map(|ev| (
            "exposure".to_owned(),
            json!({ "ev": ev }),
            Op::Exposure { ev },
        )),
        prop::array::uniform4(0.5f32..=2.2).prop_map(|g| (
            "gamma".to_owned(),
            json!({ "gamma": g }),
            Op::Gamma { gamma: g },
        )),
        prop::array::uniform3(0.5f32..=1.5).prop_map(|s| (
            "white_balance".to_owned(),
            json!({ "scales": s }),
            Op::WhiteBalance { scales: s },
        )),
        Just(("invert".to_owned(), json!({}), Op::Invert)),
        Just(("srgb_to_linear".to_owned(), json!({}), Op::SrgbToLinear)),
        Just(("linear_to_srgb".to_owned(), json!({}), Op::LinearToSrgb)),
        Just(("rgb_to_luma".to_owned(), json!({}), Op::RgbToLuma)),
        Just(("premul".to_owned(), json!({}), Op::Premul)),
        Just(("unpremul".to_owned(), json!({}), Op::Unpremul)),
        prop::array::uniform4(0u8..4).prop_map(|order| (
            "swizzle".to_owned(),
            json!({ "order": order }),
            Op::Swizzle { order },
        )),
        (0.1f32..=0.9).prop_map(|t| (
            "threshold".to_owned(),
            json!({ "threshold": t }),
            Op::threshold_scalar(t),
        )),
        (2u16..=64, any::<u64>()).prop_map(|(levels, seed)| (
            "dither".to_owned(),
            json!({ "levels": levels, "seed": seed }),
            Op::Dither { levels, seed },
        )),
        Just((
            "depth_convert".to_owned(),
            json!({ "from": "f32", "to": "u8" }),
            Op::DepthConvert {
                from: SampleType::F32,
                to: SampleType::U8
            },
        )),
        (prop::array::uniform4(0.0f32..=1.0), 0.0f32..=1.0).prop_map(|(target, amount)| (
            "mask_lerp".to_owned(),
            json!({ "target": target, "amount": amount }),
            Op::MaskLerp { target, amount },
        )),
    ]
}

fn arb_llm_json_value() -> impl Strategy<Value = Value> {
    let leaf = prop_oneof![
        Just(Value::Null),
        any::<bool>().prop_map(Value::Bool),
        any::<i64>().prop_map(|n| json!(n)),
        any::<u64>().prop_map(|n| json!(n)),
        prop::sample::select(vec![
            0.0f64, -0.0, -1.0, -20.1, -1e30, -1e300, 1e39, 1e300, 256.1, 0.5,
        ])
        .prop_map(|f| json!(f)),
        prop::sample::select(vec![
            "",
            "NaN",
            "Inf",
            "Infinity",
            "-Infinity",
            "clamp",
            "u8",
            "source",
            "../etc",
            "a\0b",
        ])
        .prop_map(|s| json!(s)),
    ];
    leaf.prop_recursive(2, 16, 4, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..=4).prop_map(Value::Array),
            prop::collection::btree_map(
                prop::sample::select(vec![
                    "ev", "radius", "sigma", "x", "y", "width", "height", "value", "gamma", "min",
                    "max", "border", "mode", "coverage", "amount", "target", "bogus",
                ])
                .prop_map(str::to_owned),
                inner,
                0..=4,
            )
            .prop_map(|m: BTreeMap<String, Value>| Value::Object(m.into_iter().collect())),
        ]
    })
}

proptest! {
    #![proptest_config(prop_config(64))]

    #[test]
    fn prop_mcp_arbitrary_llm_op_params_never_panic_or_exceed_cap(
        op_idx in 0usize..41,
        params in arb_llm_json_value(),
        binary in any::<bool>(),
        w in prop::sample::select(vec![0u32, 1, 13, 65, u32::MAX]),
        h in prop::sample::select(vec![0u32, 1, 17, 33, u32::MAX]),
    ) {
        let ctx = AgentContext::default_context().unwrap();
        let catalog = build_ops_catalog(&ctx, None);
        let op_name = catalog
            .ops
            .get(op_idx)
            .map_or("nonexistent_op", |o| o.id.as_str());
        let dag = single_op_dag(op_name, params, binary, json!({ "width": w, "height": h }));
        let resp = mcp_call(&ctx, "plan", json!({ "dag": dag }));
        prop_assert!(resp.get("error").is_none());
        let is_err = resp["result"]["isError"].as_bool().unwrap();
        if !is_err {
            let plan: DryRunPlan =
                serde_json::from_value(resp["result"]["structuredContent"].clone()).unwrap();
            prop_assert!(plan.total_alloc_bytes >= plan.peak_live_bytes);
            if w == u32::MAX || h == u32::MAX {
                prop_assert!(!plan.verdict.is_pass());
            }
        }
    }

    #[test]
    fn prop_mcp_arbitrary_raw_bytes_never_panic(
        bytes in prop::collection::vec(any::<u8>(), 0..=256),
    ) {
        let ctx = AgentContext::default_context().unwrap();
        let _ = mcp_raw_lines(&ctx, &bytes);
    }

    #[test]
    fn prop_dry_run_cost_invariants_across_dims_and_fusion(
        w in 1u32..=257,
        h in 1u32..=257,
        n_point in 1usize..=6,
        radius in 0u32..=8,
        (fx, fy, fw, fh) in (any::<u8>(), any::<u8>(), any::<u8>(), any::<u8>()),
    ) {
        let ctx = AgentContext::default_context().unwrap();
        let rx = u32::from(fx) % w;
        let ry = u32::from(fy) % h;
        let rw = 1 + (u32::from(fw) % (w - rx));
        let rh = 1 + (u32::from(fh) % (h - ry));

        let mut nodes = Vec::new();
        for i in 0..n_point {
            nodes.push(json!({ "id": format!("p{i}"), "op": "invert", "params": {} }));
        }
        nodes.push(json!({ "id": "b", "op": "box_blur", "params": { "radius": radius } }));
        nodes.push(json!({
            "id": "c",
            "op": "crop",
            "params": { "x": rx, "y": ry, "width": rw, "height": rh }
        }));
        let doc: DagDocument = serde_json::from_value(json!({
            "version": DAG_SCHEMA_VERSION,
            "source": { "width": w, "height": h },
            "nodes": nodes,
        }))
        .unwrap();
        let plan = dry_run_bytes(&doc, None, &ctx).unwrap();
        let in_px = u64::from(w) * u64::from(h);
        let out_px = u64::from(rw) * u64::from(rh);
        let blur_scratch = if radius == 0 {
            0
        } else {
            (u64::from(radius) * 2 + 1).min(u64::from(h)) * u64::from(w) * 16
        };
        prop_assert_eq!(plan.fusion_plan.raw_op_count, n_point + 2);
        prop_assert_eq!(plan.fusion_plan.fused_stage_count, 3);
        prop_assert_eq!(plan.halo_plan.total_halo_radius, (radius, radius));
        prop_assert_eq!(plan.peak_live_bytes, in_px * 4 + 32 * in_px + blur_scratch);
        prop_assert_eq!(
            plan.total_alloc_bytes,
            in_px * 4
                + 16 * in_px
                + 32 * in_px
                + blur_scratch
                + 16 * (in_px + out_px)
                + out_px * 4
        );
        prop_assert!(plan.total_alloc_bytes >= plan.peak_live_bytes);
        prop_assert_eq!(
            plan.halo_plan.required_source_tiles + plan.halo_plan.skipped_source_tiles,
            plan.halo_plan.total_source_tiles
        );
    }
}

proptest! {
    #![proptest_config(prop_config(32))]

    #[test]
    fn prop_json_dag_matches_pipeline_pointwise_and_permutation(
        w in prop::sample::select(vec![1u32, 3, 13, 17, 33, 65]),
        h in prop::sample::select(vec![1u32, 5, 11, 19, 33]),
        seed in any::<u64>(),
        ops in prop::collection::vec(arb_json_point_op(), 1..=6),
        tail_kind in 0u8..4,
        (fx, fy, fw, fh) in (any::<u8>(), any::<u8>(), any::<u8>(), any::<u8>()),
    ) {
        let dir = TempDir::new().unwrap();
        let ctx = AgentContext::default_context().unwrap();
        let img = make_image(w, h, PixelFormat::RGBA8, seed);
        let in_path = dir.path().join("in.qoi");
        write_image(&in_path, &img, CodecFormat::Qoi);

        let mut nodes = Vec::new();
        let mut pipe = img.pipeline_with(ctx.img());
        for (i, (op_id, params, op)) in ops.into_iter().enumerate() {
            nodes.push(json!({ "id": format!("p{i}"), "op": op_id, "params": params }));
            pipe = pipe.op(op);
        }
        match tail_kind {
            0 => {}
            1 => {
                nodes.push(json!({ "id": "t", "op": "flip", "params": { "horizontal": true, "vertical": false } }));
                pipe = pipe.flip(true, false);
            }
            2 => {
                nodes.push(json!({ "id": "t", "op": "rotate90", "params": { "quarter_turns": 1 } }));
                pipe = pipe.rotate90(1);
            }
            _ => {
                let rx = u32::from(fx) % w;
                let ry = u32::from(fy) % h;
                let rw = 1 + (u32::from(fw) % (w - rx));
                let rh = 1 + (u32::from(fh) % (h - ry));
                nodes.push(json!({
                    "id": "t",
                    "op": "crop",
                    "params": { "x": rx, "y": ry, "width": rw, "height": rh }
                }));
                pipe = pipe.crop(rx, ry, rw, rh);
            }
        }

        let doc: DagDocument = serde_json::from_value(json!({
            "version": DAG_SCHEMA_VERSION,
            "source": { "path": in_path.to_str().unwrap() },
            "nodes": nodes,
        }))
        .unwrap();
        let out_path = dir.path().join("out.qoi");
        let rep = run_dag_path(&doc, None, Some(&out_path), Some("qoi"), &ctx).unwrap();
        let dag_img = ctx.img().decode_bytes(&std::fs::read(&out_path).unwrap()).unwrap();
        let pipe_img = pipe.run().unwrap();
        prop_assert_eq!((rep.output_spec.width, rep.output_spec.height), pipe_img.dimensions());
        prop_assert_eq!(dag_img.dimensions(), pipe_img.dimensions());
        prop_assert_eq!(dag_img.data, pipe_img.data);
    }
}
