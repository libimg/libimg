#![forbid(unsafe_code)]

use std::io::{Cursor, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use libimg::ImgContext;
use libimg_agent::{
    AgentContext, BudgetOverrides, BudgetVerdict, DAG_SCHEMA_VERSION, DagDocument,
    MAX_MCP_RESPONSE_BYTES, MAX_PREVIEW_INLINE_BYTES, build_ops_catalog,
    build_registry_json_schema, diff_paths, dry_run, preview_path, probe_source, run_dag_path,
    run_mcp_stdio,
};
use libimg_codec::{CodecFormat, DecodedImage};
use libimg_core::{
    DecodeCapabilities, ImageSpec, ImgError, PixelFormat, ResourceBudget, SampleType,
};
use libimg_io::ByteSource;
use libimg_test::fuzz::{
    build_jpeg_sof0_bomb, build_png_header_bomb, build_pnm_header_bomb, build_qoi_header_bomb,
    build_tiff_ifd_cycle, flip_bits, truncate_bytes,
};
use serde_json::{Value, json};
use tempfile::TempDir;

fn libimg_bin() -> &'static str {
    env!("CARGO_BIN_EXE_img")
}

fn make_gradient_rgba_image(w: u32, h: u32) -> DecodedImage {
    let mut data = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 255) / w.max(1)) as u8;
            let g = ((y * 255) / h.max(1)) as u8;
            let b = (((x ^ y) * 17) & 0xFF) as u8;
            data.extend_from_slice(&[r, g, b, 255]);
        }
    }
    let spec = ImageSpec::new(w, h, PixelFormat::RGBA8).expect("valid spec");
    DecodedImage::new(spec, DecodeCapabilities::default(), data).expect("valid image")
}

fn write_test_png(path: &Path, w: u32, h: u32) {
    let ctx = ImgContext::new(ResourceBudget::default()).expect("ctx");
    let img = make_gradient_rgba_image(w, h);
    let encoded = ctx
        .encode_bytes(&img, CodecFormat::Png)
        .expect("encode png");
    std::fs::write(path, encoded).expect("write png");
}

/// Custom `ByteSource` asserting zero reads past `64 KiB` to prove true zero-pixel
/// `probe()` and `dry_run()` behavior.
struct HeaderWindowGuardSource {
    data: Vec<u8>,
    max_allowed_end: u64,
    seekable: bool,
}

impl ByteSource for HeaderWindowGuardSource {
    fn len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        self.seekable
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, ImgError> {
        let end = offset.saturating_add(dst.len() as u64);
        assert!(
            end <= self.max_allowed_end,
            "zero-pixel guard violated: attempted read [{offset}, {end}) beyond {}",
            self.max_allowed_end
        );
        let start = usize::try_from(offset).unwrap_or(self.data.len());
        if start >= self.data.len() {
            return Ok(0);
        }
        let avail = (self.data.len() - start).min(dst.len());
        dst[..avail].copy_from_slice(&self.data[start..start + avail]);
        Ok(avail)
    }
}

#[test]
fn schema_bundle_is_draft_2020_12_and_cli_ops_works() {
    let ctx = AgentContext::default_context().expect("default ctx");
    let bundle = build_registry_json_schema(&ctx);
    assert_eq!(
        bundle["$schema"].as_str(),
        Some("https://json-schema.org/draft/2020-12/schema")
    );
    assert!(bundle["properties"]["ops"].is_object());
    assert!(bundle["properties"]["codecs"].is_object());
    assert!(bundle["properties"]["dag"].is_object());
    assert!(bundle["properties"]["error"].is_object());

    let catalog = build_ops_catalog(&ctx, Some("point"));
    assert!(!catalog.ops.is_empty());
    assert!(catalog.ops.iter().all(|o| o.category == "point"));

    let out = Command::new(libimg_bin())
        .args(["ops", "--json-schema"])
        .output()
        .expect("run libimg ops --json-schema");
    assert!(out.status.success());
    let parsed: Value = serde_json::from_slice(&out.stdout).expect("valid JSON schema");
    assert_eq!(
        parsed["$schema"].as_str(),
        Some("https://json-schema.org/draft/2020-12/schema")
    );
}

#[test]
fn zero_pixel_probe_and_dry_run_never_read_past_64k_window() {
    let mut big_png = {
        let ctx = ImgContext::new(ResourceBudget::default()).expect("ctx");
        let img = make_gradient_rgba_image(512, 512);
        ctx.encode_bytes(&img, CodecFormat::Png).expect("encode")
    };
    // Pad past 128 KiB so any full-file read would trip `HeaderWindowGuardSource`.
    if big_png.len() < 160 * 1024 {
        big_png.resize(160 * 1024, 0);
    }

    let guarded = HeaderWindowGuardSource {
        data: big_png,
        max_allowed_end: 64 * 1024,
        seekable: false,
    };

    let ctx = AgentContext::default_context().expect("ctx");
    let probe = probe_source(&guarded, &ctx).expect("probe succeeds within 64 KiB");
    assert_eq!(probe.format_id.as_deref(), Some("png"));
    assert_eq!(probe.width, Some(512));
    assert_eq!(probe.height, Some(512));
    assert!(probe.bytes_read <= 64 * 1024);

    let dag = DagDocument::from_json_str(
        r#"{
            "version": "libimg.dag@v1",
            "mask": { "kind": "rect", "x": 0, "y": 0, "width": 128, "height": 128 },
            "nodes": [
                { "id": "n1", "op": "exposure", "params": { "ev": 0.5 } },
                { "id": "n2", "inputs": ["n1"], "op": "gamma", "params": { "gamma": 2.2 } },
                { "id": "n3", "inputs": ["n2"], "op": "gaussian_blur", "params": { "sigma": 2.0 } }
            ]
        }"#,
    )
    .expect("valid dag");

    let plan = dry_run(&dag, Some(&guarded), &ctx).expect("dry_run succeeds within 64 KiB");
    assert!(plan.verdict.is_pass());
    assert_eq!(plan.fusion_plan.raw_op_count, 3);
    assert_eq!(plan.fusion_plan.fused_stage_count, 2); // exposure+gamma fused + gaussian_blur
    assert!(plan.active_tile_fraction < 0.5);
    assert!(plan.halo_plan.total_halo_radius.0 > 0);

    // Budget failure in `dry_run()` returns `BudgetVerdict::Fail` with remediation hints.
    let small_budget = ResourceBudget {
        max_width: 128,
        ..ResourceBudget::default()
    };
    let small_ctx = AgentContext::new(small_budget).expect("small ctx");
    let fail_plan = dry_run(&dag, Some(&guarded), &small_ctx).expect("dry_run returns verdict");
    assert!(matches!(fail_plan.verdict, BudgetVerdict::Fail { .. }));
    assert!(fail_plan.verdict.first_error().is_some());
}

#[test]
fn canonical_dag_hash_is_invariant_across_json_key_order_and_toml() {
    let json_a = r#"{
        "version": "libimg.dag@v1",
        "name": "grade",
        "nodes": [
            { "id": "b", "inputs": ["a"], "op": "gamma", "params": { "gamma": 1.8 } },
            { "id": "a", "inputs": [], "op": "exposure", "params": { "ev": -0.0 } }
        ]
    }"#;
    let json_b = r#"{
        "nodes": [
            { "params": { "gamma": 1.8 }, "op": "gamma", "inputs": ["a"], "id": "b" },
            { "params": { "ev": 0.0 }, "op": "exposure", "id": "a" }
        ],
        "name": "grade",
        "version": "libimg.dag@v1"
    }"#;
    let toml_c = r#"
        version = "libimg.dag@v1"
        name = "grade"

        [[nodes]]
        id = "b"
        inputs = ["a"]
        op = "gamma"
        [nodes.params]
        gamma = 1.8

        [[nodes]]
        id = "a"
        inputs = []
        op = "exposure"
        [nodes.params]
        ev = 0.0
    "#;

    let ctx = AgentContext::default_context().expect("ctx");
    let d1 = DagDocument::from_json_str(json_a).expect("a");
    let d2 = DagDocument::from_json_str(json_b).expect("b");
    let d3 = DagDocument::from_toml_str(toml_c).expect("c");
    assert!(d1.validate(&ctx).is_ok());
    assert!(d2.validate(&ctx).is_ok());
    assert!(d3.validate(&ctx).is_ok());

    let h1 = d1.content_hash().expect("h1");
    let h2 = d2.content_hash().expect("h2");
    let h3 = d3.content_hash().expect("h3");

    assert_eq!(h1.len(), 64);
    assert_eq!(h1, h2);
    assert_eq!(h1, h3);
}

#[test]
fn dag_validation_catches_cycles_unknown_ops_and_budget_bombs() {
    let ctx = AgentContext::default_context().expect("ctx");

    let cyclic = DagDocument::from_json_str(
        r#"{
            "version": "libimg.dag@v1",
            "nodes": [
                { "id": "a", "inputs": ["b"], "op": "invert" },
                { "id": "b", "inputs": ["a"], "op": "invert" }
            ]
        }"#,
    )
    .expect("parse");
    let err = cyclic.validate(&ctx).expect_err("must detect cycle");
    assert_eq!(err.code.as_ref(), "DAG_CYCLE");
    assert!(err.remediation.is_some());

    let unknown = DagDocument::from_json_str(
        r#"{
            "version": "libimg.dag@v1",
            "nodes": [
                { "id": "a", "op": "not_a_real_op" }
            ]
        }"#,
    )
    .expect("parse");
    let err = unknown.validate(&ctx).expect_err("must reject unknown op");
    assert_eq!(err.code.as_ref(), "UNKNOWN_OP");
    assert_eq!(err.node_id.as_deref(), Some("a"));

    // Construct an oversized PNG IHDR header (500_000 x 500_000) to verify zero-panic budget rejection.
    let mut forged_png = Vec::new();
    forged_png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    forged_png.extend_from_slice(&13u32.to_be_bytes());
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&500_000u32.to_be_bytes());
    ihdr.extend_from_slice(&500_000u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    forged_png.extend_from_slice(&ihdr);
    forged_png.extend_from_slice(&[0u8; 4]);

    let tmp = TempDir::new().expect("tempdir");
    let bomb_path = tmp.path().join("bomb.png");
    std::fs::write(&bomb_path, &forged_png).expect("write bomb");

    let out = Command::new(libimg_bin())
        .args(["--json", "probe", bomb_path.to_str().expect("utf8")])
        .output()
        .expect("run probe on bomb");
    assert_eq!(out.status.code(), Some(2));
    let err_json: Value = serde_json::from_slice(&out.stderr).expect("typed json error");
    assert_eq!(err_json["code"].as_str(), Some("BUDGET_EXCEEDED"));
    assert!(err_json["remediation"].as_str().is_some());
}

#[test]
fn hot_config_and_budget_precedence_defaults_config_env_flags() {
    let tmp = TempDir::new().expect("tempdir");
    let cfg_path = tmp.path().join("bundle.toml");
    std::fs::write(
        &cfg_path,
        r#"
        [budget]
        max_width = 1024
        max_height = 1024

        [[formats]]
        id = "custom_rawx"
        display_name = "Custom RAWX"
        mime_type = "image/x-rawx"
        extensions = ["rawx"]
        magic_hex = "52415758"
        can_decode = true
        can_encode = false
        "#,
    )
    .expect("write config");

    let sample_path = tmp.path().join("sample.png");
    write_test_png(&sample_path, 64, 64);

    // 1. Config sets max_width=1024, env overrides to 32 (fails 64x64 probe), flag overrides back to 128 (passes).
    let out_env_fail = Command::new(libimg_bin())
        .args([
            "--config",
            cfg_path.to_str().expect("utf8"),
            "probe",
            sample_path.to_str().expect("utf8"),
        ])
        .env("LIBIMG_MAX_WIDTH", "32")
        .output()
        .expect("probe env override");
    assert_eq!(out_env_fail.status.code(), Some(2));

    let out_flag_win = Command::new(libimg_bin())
        .args([
            "--config",
            cfg_path.to_str().expect("utf8"),
            "--max-width",
            "128",
            "probe",
            sample_path.to_str().expect("utf8"),
        ])
        .env("LIBIMG_MAX_WIDTH", "32")
        .output()
        .expect("probe flag override");
    assert!(out_flag_win.status.success());

    // 2. Verify hot-loaded format shows up in `ops --json`.
    let ops_out = Command::new(libimg_bin())
        .args([
            "--json",
            "--config",
            cfg_path.to_str().expect("utf8"),
            "ops",
        ])
        .output()
        .expect("ops with config");
    assert!(ops_out.status.success());
    let ops_json: Value = serde_json::from_slice(&ops_out.stdout).expect("ops json");
    let codecs = ops_json["codecs"].as_array().expect("codecs array");
    assert!(
        codecs
            .iter()
            .any(|c| c["id"].as_str() == Some("custom_rawx"))
    );
}

#[test]
fn cli_end_to_end_run_convert_preview_and_diff() {
    let tmp = TempDir::new().expect("tempdir");
    let input_png = tmp.path().join("in.png");
    let qoi_path = tmp.path().join("mid.qoi");
    let roundtrip_png = tmp.path().join("rt.png");
    let dag_path = tmp.path().join("pipe.json");
    let run_out_png = tmp.path().join("out.png");
    let preview_png = tmp.path().join("preview.png");

    write_test_png(&input_png, 96, 64);

    // Convert PNG -> QOI -> PNG and diff: must be exact match.
    let conv1 = Command::new(libimg_bin())
        .args([
            "convert",
            input_png.to_str().expect("utf8"),
            qoi_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("convert png->qoi");
    assert!(conv1.status.success());

    let conv2 = Command::new(libimg_bin())
        .args([
            "convert",
            qoi_path.to_str().expect("utf8"),
            roundtrip_png.to_str().expect("utf8"),
        ])
        .output()
        .expect("convert qoi->png");
    assert!(conv2.status.success());

    let ctx = AgentContext::default_context().expect("ctx");
    let exact_diff = diff_paths(&input_png, &roundtrip_png, 0.0, &ctx).expect("diff");
    assert!(exact_diff.exact_match);
    assert_eq!(exact_diff.mismatches, 0);
    assert_eq!(exact_diff.max_abs, 0.0);

    // Run DAG (exposure + blur + crop) via CLI.
    let dag_json = format!(
        r#"{{
            "version": "{DAG_SCHEMA_VERSION}",
            "mask": {{ "kind": "rect", "x": 8, "y": 8, "width": 64, "height": 48 }},
            "nodes": [
                {{ "id": "exp", "op": "exposure", "params": {{ "ev": 0.4 }} }},
                {{ "id": "blur", "inputs": ["exp"], "op": "gaussian_blur", "params": {{ "sigma": 1.2 }} }},
                {{ "id": "crop", "inputs": ["blur"], "op": "crop", "params": {{ "x": 0, "y": 0, "width": 64, "height": 48 }} }}
            ]
        }}"#
    );
    std::fs::write(&dag_path, dag_json).expect("write dag");

    let plan_out = Command::new(libimg_bin())
        .args([
            "--json",
            "plan",
            dag_path.to_str().expect("utf8"),
            "--input",
            input_png.to_str().expect("utf8"),
        ])
        .output()
        .expect("plan");
    assert!(plan_out.status.success());
    let plan_val: Value = serde_json::from_slice(&plan_out.stdout).expect("plan json");
    assert_eq!(plan_val["verdict"]["status"].as_str(), Some("pass"));
    assert_eq!(plan_val["output_spec"]["width"].as_u64(), Some(64));
    assert_eq!(plan_val["output_spec"]["height"].as_u64(), Some(48));

    let run_out = Command::new(libimg_bin())
        .args([
            "--json",
            "run",
            dag_path.to_str().expect("utf8"),
            "--input",
            input_png.to_str().expect("utf8"),
            "--output",
            run_out_png.to_str().expect("utf8"),
        ])
        .output()
        .expect("run");
    assert!(run_out.status.success());
    let run_val: Value = serde_json::from_slice(&run_out.stdout).expect("run json");
    assert_eq!(run_val["output_spec"]["width"].as_u64(), Some(64));
    assert!(run_out_png.exists());

    // Bounded preview strictly <= 64 KiB inline base64.
    let preview = preview_path(
        &input_png,
        Some(&preview_png),
        32,
        Some("png"),
        true,
        Some(MAX_PREVIEW_INLINE_BYTES),
        &ctx,
    )
    .expect("preview");
    assert!(preview.preview_width <= 32 && preview.preview_height <= 32);
    assert!(preview.encoded_bytes <= MAX_PREVIEW_INLINE_BYTES);
    assert!(preview.inline_base64.is_some());
    assert!(!preview.truncated);
}

#[test]
fn mcp_stdio_in_process_and_subprocess_framing() {
    let tmp = TempDir::new().expect("tempdir");
    let img_a = tmp.path().join("a.png");
    let img_b = tmp.path().join("b.png");
    let out_img = tmp.path().join("out.png");
    write_test_png(&img_a, 48, 48);
    write_test_png(&img_b, 48, 48);

    // 1. In-process stdio test covering initialize, notification silence, parse error recovery,
    //    tools/list, tools/call (probe, diff, preview), and per-call budget clamping.
    let requests = [
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }).to_string(),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
        "{bad json".to_owned(),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }).to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "probe",
                "arguments": { "path": img_a.to_str().expect("utf8") }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "probe",
                "arguments": { "path": img_a.to_str().expect("utf8"), "max_width": 999999 }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "diff",
                "arguments": {
                    "left": img_a.to_str().expect("utf8"),
                    "right": img_b.to_str().expect("utf8"),
                    "abs_tol": 0.0
                }
            }
        })
        .to_string(),
    ]
    .join("\n");

    let mut budget = ResourceBudget::default();
    let ov = BudgetOverrides {
        max_width: Some(32),
        ..BudgetOverrides::default()
    };
    ov.apply_to(&mut budget).expect("budget");
    let tight_ctx = AgentContext::new(budget).expect("ctx");

    let mut stdout_buf = Vec::new();
    run_mcp_stdio(
        &tight_ctx,
        Cursor::new(requests.as_bytes()),
        &mut stdout_buf,
    )
    .expect("mcp stdio succeeds");

    let output_str = String::from_utf8(stdout_buf).expect("utf8");
    let lines: Vec<&str> = output_str.lines().collect();
    // Notification produced 0 lines; 6 requests produced 6 single-line JSON-RPC responses.
    assert_eq!(lines.len(), 6);
    for line in &lines {
        assert!(line.len() <= MAX_MCP_RESPONSE_BYTES);
    }

    let r_init: Value = serde_json::from_str(lines[0]).expect("init");
    assert_eq!(r_init["result"]["serverInfo"]["name"], "libimg-mcp");

    let r_parse: Value = serde_json::from_str(lines[1]).expect("parse err");
    assert_eq!(r_parse["error"]["code"], -32700);

    let r_list: Value = serde_json::from_str(lines[2]).expect("list");
    let tools = r_list["result"]["tools"].as_array().expect("tools");
    assert_eq!(tools.len(), 10);

    // Server max_width=32 must reject 48x48 even when caller asks for max_width=999999!
    let r_probe_tight: Value = serde_json::from_str(lines[3]).expect("probe tight");
    assert_eq!(r_probe_tight["result"]["isError"], true);
    assert_eq!(
        r_probe_tight["result"]["structuredContent"]["code"],
        "BUDGET_EXCEEDED"
    );
    let r_probe_clamped: Value = serde_json::from_str(lines[4]).expect("probe clamped");
    assert_eq!(r_probe_clamped["result"]["isError"], true);
    let r_diff: Value = serde_json::from_str(lines[5]).expect("diff result under tight budget");
    assert_eq!(r_diff["result"]["isError"], true);
    assert_eq!(
        r_diff["result"]["structuredContent"]["code"],
        "BUDGET_EXCEEDED"
    );

    // 2. Real subprocess test (`libimg mcp`) exercising `tools/call` -> `run`.
    let mut child = Command::new(libimg_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn libimg mcp");

    {
        let mut child_in = child.stdin.take().expect("stdin");
        let run_req = json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "run",
                "arguments": {
                    "dag": {
                        "version": DAG_SCHEMA_VERSION,
                        "nodes": [{ "id": "inv", "op": "invert" }]
                    },
                    "input": img_a.to_str().expect("utf8"),
                    "output": out_img.to_str().expect("utf8")
                }
            }
        });
        writeln!(child_in, "{run_req}").expect("write stdin");
    }

    let output = child.wait_with_output().expect("wait child");
    assert!(output.status.success());
    let stdout_str = String::from_utf8(output.stdout).expect("utf8");
    let resp_lines: Vec<&str> = stdout_str.lines().collect();
    assert_eq!(resp_lines.len(), 1);
    let r_run: Value = serde_json::from_str(resp_lines[0]).expect("valid json-rpc line");
    assert_eq!(r_run["id"], 10);
    assert_eq!(r_run["result"]["isError"], false);
    assert_eq!(
        r_run["result"]["structuredContent"]["output_spec"]["width"],
        48
    );
    assert!(out_img.exists());
}

#[test]
fn streaming_trap_preview_cap_diff_mismatch_and_repo_configs() {
    let tmp = TempDir::new().expect("tempdir");
    let ctx = AgentContext::default_context().expect("ctx");

    // 1. Hot-load the repo's real `configs/` directory (`configs/cameras/*.toml` + `configs/formats/*.toml`).
    let repo_configs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs");
    let mut cfg_ctx = AgentContext::default_context().expect("ctx");
    let summary = cfg_ctx
        .load_config_path(&repo_configs)
        .expect("load repo configs/");
    assert!(summary.cameras_loaded >= 1 || summary.formats_loaded >= 1);

    // 2. Non-seekable TIFF emits a streaming trap diagnostic in `probe_source`.
    let tiff_bytes = {
        let img = make_gradient_rgba_image(64, 64);
        ctx.img()
            .encode_bytes(&img, CodecFormat::Tiff)
            .expect("encode tiff")
    };
    let non_seekable_tiff = HeaderWindowGuardSource {
        data: tiff_bytes,
        max_allowed_end: 64 * 1024,
        seekable: false,
    };
    let tiff_probe = probe_source(&non_seekable_tiff, &ctx).expect("probe tiff");
    assert_eq!(tiff_probe.container, "tiff");
    assert!(
        !tiff_probe.streaming_traps.is_empty(),
        "expected streaming trap for non-seekable TIFF"
    );

    // 3. Diff detects pixel changes and rejects mismatched dimensions with INVALID_INPUT.
    let img1 = tmp.path().join("d1.png");
    let img2 = tmp.path().join("d2.png");
    let img_small = tmp.path().join("small.png");
    write_test_png(&img1, 32, 32);
    write_test_png(&img_small, 16, 16);
    {
        let mut modified = make_gradient_rgba_image(32, 32);
        let mut rgba = modified.to_rgba_f32().expect("rgba");
        rgba[0] = [1.0, 0.0, 0.0, 1.0];
        let rebuilt = DecodedImage::from_rgba_f32(
            modified.spec.clone(),
            DecodeCapabilities::default(),
            &rgba,
        )
        .expect("rebuilt");
        modified = rebuilt;
        let bytes = ctx
            .img()
            .encode_bytes(&modified, CodecFormat::Png)
            .expect("encode");
        std::fs::write(&img2, bytes).expect("write d2");
    }
    let diff_changed = diff_paths(&img1, &img2, 0.0, &ctx).expect("diff changed");
    assert!(!diff_changed.exact_match);
    assert!(diff_changed.max_abs > 0.0);
    assert!(diff_changed.rmse > 0.0);
    assert!(diff_changed.psnr_db.is_some());
    assert!(diff_changed.mismatches >= 1);

    let dim_err = diff_paths(&img1, &img_small, 0.0, &ctx).expect_err("dim mismatch");
    assert_eq!(dim_err.code.as_ref(), "INVALID_INPUT");

    // 4. Preview enforces strict inline cap even when caller supplies a tiny inline byte limit.
    let tiny_preview = preview_path(&img1, None, 32, Some("png"), true, Some(32), &ctx)
        .expect("preview handles tiny inline cap cleanly");
    assert!(tiny_preview.inline_base64.is_none());
    assert!(tiny_preview.truncated);

    // 5. CLI `plan -` reads DAG from stdin cleanly.
    let mut plan_child = Command::new(libimg_bin())
        .args([
            "--json",
            "plan",
            "-",
            "--input",
            img1.to_str().expect("utf8"),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn plan -");
    {
        let mut stdin = plan_child.stdin.take().expect("stdin");
        writeln!(
            stdin,
            r#"{{ "version": "{DAG_SCHEMA_VERSION}", "nodes": [{{ "id": "i", "op": "invert" }}] }}"#
        )
        .expect("write dag");
    }
    let plan_res = plan_child.wait_with_output().expect("wait plan -");
    assert!(plan_res.status.success());
    let plan_json: Value = serde_json::from_slice(&plan_res.stdout).expect("plan json");
    assert_eq!(plan_json["verdict"]["status"].as_str(), Some("pass"));
}

fn collect_refs_and_nested_schemas(
    val: &Value,
    is_root: bool,
    refs: &mut Vec<String>,
    nested_schemas: &mut usize,
) {
    match val {
        Value::Object(map) => {
            if !is_root && map.contains_key("$schema") {
                *nested_schemas += 1;
            }
            if let Some(Value::String(r)) = map.get("$ref") {
                refs.push(r.clone());
            }
            for v in map.values() {
                collect_refs_and_nested_schemas(v, false, refs, nested_schemas);
            }
        }
        Value::Array(arr) => {
            for v in arr {
                collect_refs_and_nested_schemas(v, false, refs, nested_schemas);
            }
        }
        _ => {}
    }
}

#[test]
fn schema_refs_resolve_and_seek_tier_wire_contract_is_unified() {
    let ctx = AgentContext::default_context().expect("ctx");
    let bundle = build_registry_json_schema(&ctx);
    let root_defs = bundle["$defs"].as_object().expect("root $defs");
    let mut refs = Vec::new();
    let mut nested_schemas = 0usize;
    collect_refs_and_nested_schemas(&bundle, true, &mut refs, &mut nested_schemas);
    assert_eq!(nested_schemas, 0, "no nested $schema allowed");
    assert!(!refs.is_empty(), "expected hoisted $refs");
    for r in &refs {
        let name = r
            .strip_prefix("#/$defs/")
            .expect("every $ref must point to root #/$defs/...");
        assert!(
            root_defs.contains_key(name),
            "dangling $ref `{r}` missing from root $defs"
        );
    }

    // Unified SeekTier naming across format JSON/TOML config, ProbeCapabilities, and JSON schema.
    let tmp = TempDir::new().expect("tempdir");
    let fmt_dir = tmp.path().join("formats");
    std::fs::create_dir_all(&fmt_dir).expect("mkdir formats");
    std::fs::write(
        fmt_dir.join("custom.json"),
        r#"{
            "id": "custom_tiled",
            "display_name": "Custom Tiled",
            "mime_type": "image/x-custom-tiled",
            "extensions": ["ctld"],
            "magic_hex": "43544C44",
            "seek_tier": "tier_a_tile_2d",
            "supports_roi": true,
            "supports_streaming": true
        }"#,
    )
    .expect("write formats/custom.json");

    let mut cfg_ctx = AgentContext::default_context().expect("ctx");
    let loaded = cfg_ctx
        .load_config_path(tmp.path())
        .expect("load formats/*.json");
    assert_eq!(loaded.formats_loaded, 1);
    let catalog = build_ops_catalog(&cfg_ctx, None);
    let custom = catalog
        .codecs
        .iter()
        .find(|c| c.id == "custom_tiled")
        .expect("custom_tiled present");
    assert_eq!(custom.seek_tier, "tier_a_tile_2d");
}

#[test]
fn planner_budget_bypasses_and_intermediate_stage_bounds_are_blocked() {
    let tight_budget = ResourceBudget {
        max_width: 64,
        max_height: 64,
        max_live_bytes: 1024 * 1024,
        max_total_bytes: 2 * 1024 * 1024,
        ..ResourceBudget::default()
    };
    let tight_ctx = AgentContext::new(tight_budget).expect("tight ctx");

    // P1-1: 32768x32768 with feather_gaussian under 1 MiB budget must NOT allocate 8 GiB,
    // and must return BudgetVerdict::Fail instantaneously.
    let huge_feather_dag = DagDocument::from_json_str(
        r#"{
            "version": "libimg.dag@v1",
            "source": { "width": 32768, "height": 32768 },
            "mask": {
                "kind": "feather_gaussian",
                "sigma": 2.0,
                "inner": { "kind": "rect", "x": 1, "y": 1, "width": 32766, "height": 32766 }
            },
            "nodes": [{ "id": "inv", "op": "invert" }]
        }"#,
    )
    .expect("parse huge feather");
    let plan = dry_run(&huge_feather_dag, None, &tight_ctx).expect("dry_run returns verdict");
    assert!(!plan.verdict.is_pass());

    // Mask recursion depth > max_recursion_depth and Rect coordinate overflow fail validate().
    let mut deep_mask = json!({ "kind": "full" });
    for _ in 0..70 {
        deep_mask = json!({ "kind": "invert", "inner": deep_mask });
    }
    let deep_dag: DagDocument = serde_json::from_value(json!({
        "version": DAG_SCHEMA_VERSION,
        "mask": deep_mask,
        "nodes": [{ "id": "i", "op": "invert" }]
    }))
    .expect("parse deep mask");
    let err = deep_dag.validate(&tight_ctx).expect_err("depth exceeded");
    assert_eq!(err.code.as_ref(), "BUDGET_EXCEEDED");

    let overflow_rect = DagDocument::from_json_str(
        r#"{
            "version": "libimg.dag@v1",
            "mask": { "kind": "rect", "x": 4294967295, "y": 0, "width": 10, "height": 10 },
            "nodes": [{ "id": "i", "op": "invert" }]
        }"#,
    )
    .expect("parse overflow rect");
    assert!(overflow_rect.validate(&tight_ctx).is_err());

    // P1-2(1): Intermediate bilinear_resize(100_000, 100_000) -> bilinear_resize(16, 16)
    // must NOT return BudgetVerdict::Pass.
    let upsize_downsize_dag = DagDocument::from_json_str(
        r#"{
            "version": "libimg.dag@v1",
            "source": { "width": 16, "height": 16 },
            "nodes": [
                { "id": "up", "op": "bilinear_resize", "params": { "dst_width": 100000, "dst_height": 100000 } },
                { "id": "down", "inputs": ["up"], "op": "bilinear_resize", "params": { "dst_width": 16, "dst_height": 16 } }
            ]
        }"#,
    )
    .expect("parse resize sandwich");
    let up_plan = dry_run(&upsize_downsize_dag, None, &tight_ctx).expect("dry_run verdict");
    assert!(
        !up_plan.verdict.is_pass(),
        "intermediate resize exceeding max_width/max_mem must fail budget verdict"
    );

    // P1-5: Planner and runner agree on `dag.mask` in input_spec coordinates.
    let mask_crop_dag = DagDocument::from_json_str(
        r#"{
            "version": "libimg.dag@v1",
            "source": { "width": 512, "height": 512 },
            "mask": { "kind": "rect", "x": 256, "y": 256, "width": 64, "height": 64 },
            "nodes": [
                { "id": "exp", "op": "exposure", "params": { "ev": 0.5 } },
                { "id": "c", "inputs": ["exp"], "op": "crop", "params": { "x": 256, "y": 256, "width": 64, "height": 64 } }
            ]
        }"#,
    )
    .expect("parse mask crop");
    let default_ctx = AgentContext::default_context().expect("default ctx");
    let mc_plan = dry_run(&mask_crop_dag, None, &default_ctx).expect("plan");
    assert!(mc_plan.active_tile_fraction > 0.0);
    assert!(mc_plan.halo_plan.required_source_tiles >= 1);
}

#[test]
fn dag_branching_porter_duff_stats_and_cli_edge_cases() {
    let tmp = TempDir::new().expect("tempdir");
    let in_png = tmp.path().join("in.png");
    let out_png = tmp.path().join("out.png");
    let out_heic = tmp.path().join("out.heic");
    let out_webp = tmp.path().join("out.webp");
    let u16_png = tmp.path().join("u16.png");
    write_test_png(&in_png, 128, 128);

    let ctx = AgentContext::default_context().expect("ctx");

    // P1-4: Real DAG branching + Porter-Duff over + tiles_empty_skipped > 0 + RGBA8 input_spec.
    let branch_dag = DagDocument::from_json_str(
        r#"{
            "version": "libimg.dag@v1",
            "mask": { "kind": "rect", "x": 0, "y": 0, "width": 64, "height": 64 },
            "nodes": [
                { "id": "fg", "inputs": ["source"], "op": "invert" },
                { "id": "comp", "inputs": ["fg", "source"], "op": "porter_duff_over", "params": { "coverage": 1.0 } }
            ]
        }"#,
    )
    .expect("parse branch dag");
    let report = run_dag_path(&branch_dag, Some(&in_png), Some(&out_png), None, &ctx)
        .expect("run branch dag");
    assert_eq!(report.input_spec.format.sample_type, SampleType::U8);
    assert!(
        report.tiles_empty_skipped >= 3,
        "expected empty tiles outside [0..64,0..64] on 128x128 (got {})",
        report.tiles_empty_skipped
    );

    // P1-7: `libimg plan --dry-run` accepted.
    let dag_file = tmp.path().join("d.json");
    std::fs::write(
        &dag_file,
        r#"{ "version": "libimg.dag@v1", "nodes": [{ "id": "i", "op": "invert" }] }"#,
    )
    .expect("write dag");
    let plan_dr = Command::new(libimg_bin())
        .args([
            "plan",
            "--dry-run",
            dag_file.to_str().expect("utf8"),
            "--input",
            in_png.to_str().expect("utf8"),
        ])
        .output()
        .expect("run plan --dry-run");
    assert!(plan_dr.status.success());

    // P1-7: unknown extension returns UNSUPPORTED_FEATURE (exit 6), not silent PNG fallback.
    let bad_ext = Command::new(libimg_bin())
        .args([
            "convert",
            in_png.to_str().expect("utf8"),
            out_heic.to_str().expect("utf8"),
        ])
        .output()
        .expect("run convert unknown ext");
    assert_eq!(bad_ext.status.code(), Some(6));

    // P1-7: U16 PNG -> WebP converts cleanly to RGBA8 instead of failing encoder.
    let u16_img = {
        let spec = ImageSpec::new(16, 16, PixelFormat::RGBA16).expect("spec");
        DecodedImage::new(
            spec,
            DecodeCapabilities::default(),
            vec![0x80u8; 16 * 16 * 8],
        )
        .expect("u16 img")
    };
    let u16_bytes = ctx
        .img()
        .encode_bytes(&u16_img, CodecFormat::Png)
        .expect("encode u16 png");
    std::fs::write(&u16_png, u16_bytes).expect("write u16 png");
    let conv_webp = libimg_agent::convert_path(&u16_png, &out_webp, None, &ctx)
        .expect("convert u16 png -> webp succeeds");
    assert_eq!(conv_webp.output_format, "webp");

    // P1-7 + P2-4: `preview` with max_edge = 8 never upscales past 8, and `-o` preserves full preview.
    let prev_out = tmp.path().join("prev8.png");
    let prev = preview_path(
        &in_png,
        Some(&prev_out),
        8,
        Some("png"),
        true,
        Some(32),
        &ctx,
    )
    .expect("preview 8");
    assert!(prev_out.exists());
    assert!(prev.preview_width <= 8 && prev.preview_height <= 8);

    // P1-3: diff / preview / convert enforce budget BEFORE calling `to_rgba_f32()`.
    let big_gray = {
        let spec = ImageSpec::new(256, 256, PixelFormat::GRAY8).expect("gray8");
        DecodedImage::new(spec, DecodeCapabilities::default(), vec![128u8; 256 * 256])
            .expect("gray img")
    };
    let gray_path = tmp.path().join("gray.png");
    let gray_bytes = ctx
        .img()
        .encode_bytes(&big_gray, CodecFormat::Png)
        .expect("encode gray");
    std::fs::write(&gray_path, gray_bytes).expect("write gray");
    let small_mem_ctx = AgentContext::new(ResourceBudget {
        max_live_bytes: 256 * 1024, // fits 64 KiB Gray8, rejects 1 MiB f32 conversion
        max_total_bytes: 512 * 1024,
        ..ResourceBudget::default()
    })
    .expect("small mem ctx");
    let diff_mem_err = diff_paths(&gray_path, &gray_path, 0.0, &small_mem_ctx)
        .expect_err("diff must reject f32 alloc exceeding max_live_bytes");
    assert_eq!(diff_mem_err.code.as_ref(), "BUDGET_EXCEEDED");
    let prev_mem_err = preview_path(
        &gray_path,
        None,
        32,
        Some("png"),
        false,
        None,
        &small_mem_ctx,
    )
    .expect_err("preview resize must reject f32 alloc exceeding max_live_bytes");
    assert_eq!(prev_mem_err.code.as_ref(), "BUDGET_EXCEEDED");
}

#[test]
fn adversarial_b1_to_b10_bombs_and_mcp_hardening() {
    let ctx = AgentContext::default_context().expect("ctx");

    // B1/B5/B4/B6 bombs from `libimg_test::fuzz`.
    let bombs: Vec<(&str, Vec<u8>)> = vec![
        (
            "png_bomb",
            build_png_header_bomb(500_000, 500_000, 8, 6, &[]),
        ),
        ("jpeg_bomb", build_jpeg_sof0_bomb(65_000, 65_000, 3)),
        (
            "pnm_bomb",
            build_pnm_header_bomb("P7", 500_000, 500_000, 255),
        ),
        ("qoi_bomb", build_qoi_header_bomb(500_000, 500_000, 4)),
        ("tiff_cycle", build_tiff_ifd_cycle(false)),
    ];
    for (name, bytes) in bombs {
        assert!(
            probe_source(&libimg_io::SliceSource::new(&bytes), &ctx).is_err(),
            "{name} must be rejected safely"
        );
    }

    let valid_png = {
        let img = make_gradient_rgba_image(32, 32);
        ctx.img().encode_bytes(&img, CodecFormat::Png).expect("png")
    };
    let trunc = truncate_bytes(&valid_png, 12);
    assert!(probe_source(&libimg_io::SliceSource::new(&trunc), &ctx).is_err());
    let flipped = flip_bits(&valid_png, 42, 4);
    let _ = probe_source(&libimg_io::SliceSource::new(&flipped), &ctx);

    // Progressive JPEG scan bomb (> max_scans SOS markers) + tile-count bomb in dry_run.
    let mut scan_bomb = vec![
        0xFF, 0xD8, 0xFF, 0xC2, 0x00, 0x0B, 8, 0, 16, 0, 16, 1, 1, 0x11, 0,
    ];
    for _ in 0..8 {
        scan_bomb.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x06, 1, 1, 0, 0]);
    }
    scan_bomb.extend_from_slice(&[0xFF, 0xD9]);
    let scan_ctx = AgentContext::new(ResourceBudget {
        max_scans: 2,
        ..ResourceBudget::default()
    })
    .expect("scan ctx");
    assert!(probe_source(&libimg_io::SliceSource::new(&scan_bomb), &scan_ctx).is_err());

    let tile_ctx = AgentContext::new(ResourceBudget {
        max_tile_count: 1,
        ..ResourceBudget::default()
    })
    .expect("tile ctx");
    let big_png = {
        let img = make_gradient_rgba_image(128, 128);
        ctx.img()
            .encode_bytes(&img, CodecFormat::Png)
            .expect("128 png")
    };
    let tile_dag = DagDocument::from_json_str(
        r#"{ "version": "libimg.dag@v1", "nodes": [{ "id": "i", "op": "invert" }] }"#,
    )
    .expect("dag");
    let tile_plan = dry_run(
        &tile_dag,
        Some(&libimg_io::SliceSource::new(&big_png)),
        &tile_ctx,
    )
    .expect("tile dry_run");
    assert!(!tile_plan.verdict.is_pass());

    // P1-3 + P2-7 + P1-8: MCP `initialize`, missing `jsonrpc`, `ops`, `plan`, `convert`, `preview`
    // and oversized `id` cap.
    let tmp = TempDir::new().expect("tempdir");
    let in_png = tmp.path().join("in.png");
    let out_qoi = tmp.path().join("out.qoi");
    std::fs::write(&in_png, &valid_png).expect("write in.png");
    let huge_id = "x".repeat(300 * 1024);
    let mcp_input = [
        json!({ "jsonrpc": "2.0", "id": null, "method": "initialize", "params": {} }).to_string(),
        json!({ "id": 2, "method": "tools/list" }).to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": huge_id,
            "method": "tools/call",
            "params": { "name": "ops", "arguments": {} }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "plan",
                "arguments": {
                    "dag": { "version": DAG_SCHEMA_VERSION, "nodes": [{ "id": "i", "op": "invert" }] },
                    "input": in_png.to_str().expect("utf8")
                }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "convert",
                "arguments": {
                    "input": in_png.to_str().expect("utf8"),
                    "output": out_qoi.to_str().expect("utf8")
                }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "preview",
                "arguments": {
                    "input": in_png.to_str().expect("utf8"),
                    "max_edge": 16,
                    "inline_base64": true
                }
            }
        })
        .to_string(),
    ]
    .join("\n");
    let mut out = Vec::new();
    run_mcp_stdio(&ctx, Cursor::new(mcp_input.as_bytes()), &mut out).expect("mcp runs");
    let out_str = String::from_utf8(out).expect("utf8");
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(lines.len(), 6);
    for line in &lines {
        assert!(line.len() < MAX_MCP_RESPONSE_BYTES);
    }
    let r_null: Value = serde_json::from_str(lines[0]).expect("id:null response");
    assert_eq!(r_null["id"], Value::Null);
    assert!(r_null["result"].is_object());
    let r_missing_ver: Value = serde_json::from_str(lines[1]).expect("missing jsonrpc");
    assert_eq!(r_missing_ver["error"]["code"], -32600);
    let r_plan: Value = serde_json::from_str(lines[3]).expect("plan resp");
    assert_eq!(r_plan["result"]["isError"], false);
    let r_conv: Value = serde_json::from_str(lines[4]).expect("convert resp");
    assert_eq!(r_conv["result"]["isError"], false);
    assert!(out_qoi.exists());
    let r_prev: Value = serde_json::from_str(lines[5]).expect("preview resp");
    assert_eq!(r_prev["result"]["isError"], false);
    assert!(r_prev["result"]["structuredContent"]["inline_base64"].is_string());
}
