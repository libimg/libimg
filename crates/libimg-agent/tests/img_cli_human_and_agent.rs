#![forbid(unsafe_code)]

//! Integration tests for the `img` CLI binary:
//! - Default human-readable output across commands and errors
//! - `img info` alias for `probe` and grouped `--help`
//! - `--no-color`, `NO_COLOR`, and non-TTY ANSI-free guarantees
//! - `IMG_*` environment variables with `LIBIMG_*` fallback and strict parsing
//! - Strict ANSI-free, deterministic `--agent` / `--json` / `--ndjson` / `img mcp` parity

use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use libimg_agent::{
    AGENT_PROBE_SCHEMA_VERSION, AgentContext, AgentProbeRecord, DAG_SCHEMA_VERSION,
    ExportManifestEntry,
};
use libimg_codec::{CodecFormat, DecodedImage};
use libimg_core::{DecodeCapabilities, ImageSpec, PixelFormat};
use serde_json::{Value, json};
use tempfile::TempDir;

const CLI_ENV_VARS: &[&str] = &[
    "IMG_AGENT",
    "LIBIMG_AGENT",
    "IMG_FORMAT",
    "LIBIMG_FORMAT",
    "IMG_CONFIG",
    "LIBIMG_CONFIG",
    "IMG_MAX_MEM",
    "LIBIMG_MAX_MEM",
    "IMG_MAX_BYTES_READ",
    "LIBIMG_MAX_BYTES_READ",
    "IMG_MAX_WIDTH",
    "LIBIMG_MAX_WIDTH",
    "IMG_MAX_HEIGHT",
    "LIBIMG_MAX_HEIGHT",
    "IMG_TIMEOUT_MS",
    "LIBIMG_TIMEOUT_MS",
    "NO_COLOR",
    "CLICOLOR_FORCE",
];

fn img_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_img"));
    for key in CLI_ENV_VARS {
        cmd.env_remove(key);
    }
    cmd
}

fn write_png(path: &Path, w: u32, h: u32, bias: u8) {
    let mut data = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for y in 0..h {
        for x in 0..w {
            let r = (((x * 255) / w.max(1)) as u8).wrapping_add(bias);
            let g = (((y * 255) / h.max(1)) as u8).wrapping_add(bias);
            let b = (((x ^ y) * 17) & 0xFF) as u8;
            data.extend_from_slice(&[r, g, b, 255]);
        }
    }
    let spec = ImageSpec::new(w, h, PixelFormat::RGBA8).expect("spec");
    let img = DecodedImage::new(spec, DecodeCapabilities::default(), data).expect("image");
    let ctx = AgentContext::default_context().expect("ctx");
    let bytes = ctx
        .img()
        .encode_bytes(&img, CodecFormat::Png)
        .expect("encode png");
    std::fs::write(path, bytes).expect("write png");
}

fn assert_ok_no_ansi(out: &Output, label: &str) -> String {
    assert!(
        out.status.success(),
        "{label} failed (code={:?})\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(
        !out.stdout.contains(&0x1b),
        "{label} stdout contained ANSI ESC: {:?}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        !out.stderr.contains(&0x1b),
        "{label} stderr contained ANSI ESC: {:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout.clone()).expect("utf8 stdout")
}

#[test]
fn binary_name_grouped_help_and_info_alias() {
    let exe_name = Path::new(env!("CARGO_BIN_EXE_img"))
        .file_stem()
        .and_then(|s| s.to_str());
    assert_eq!(exe_name, Some("img"));

    let help = assert_ok_no_ansi(
        &img_cmd().arg("--help").output().expect("help"),
        "img --help",
    );
    assert!(help.starts_with("img "), "{help}");
    assert!(help.contains("Usage: img [OPTIONS] <COMMAND>"), "{help}");
    for section in [
        "Inspect:",
        "Transform:",
        "Style:",
        "Pipeline & Agent:",
        "Maintenance:",
        "Examples:",
        "Environment:",
    ] {
        assert!(help.contains(section), "missing {section} in:\n{help}");
    }

    // `--no-color` and `NO_COLOR=1` keep `--help` ANSI-free even under CLICOLOR_FORCE=1.
    for out in [
        img_cmd()
            .env("CLICOLOR_FORCE", "1")
            .args(["--no-color", "--help"])
            .output()
            .expect("help --no-color"),
        img_cmd()
            .env("CLICOLOR_FORCE", "1")
            .env("NO_COLOR", "1")
            .arg("--help")
            .output()
            .expect("help NO_COLOR"),
        img_cmd()
            .env("CLICOLOR_FORCE", "1")
            .args(["--agent", "--help"])
            .output()
            .expect("help --agent"),
    ] {
        assert_ok_no_ansi(&out, "help no-color");
    }

    let tmp = TempDir::new().expect("tempdir");
    let a = tmp.path().join("alpha.png");
    let b = tmp.path().join("beta.png");
    write_png(&a, 96, 64, 0);
    write_png(&b, 64, 64, 10);

    let probe_txt = assert_ok_no_ansi(
        &img_cmd().arg("probe").arg(&a).output().expect("probe"),
        "probe single",
    );
    let info_txt = assert_ok_no_ansi(
        &img_cmd().arg("info").arg(&a).output().expect("info"),
        "info single",
    );
    assert_eq!(probe_txt, info_txt);
    assert!(
        serde_json::from_str::<Value>(&probe_txt).is_err(),
        "default output must be human, not JSON"
    );
    assert!(
        probe_txt.contains("Format") && probe_txt.contains("png"),
        "{probe_txt}"
    );
    assert!(probe_txt.contains("96×64 · <0.01 MP · 3:2"), "{probe_txt}");
    assert!(
        probe_txt.contains("Budget") && probe_txt.contains("free)"),
        "{probe_txt}"
    );

    // Multi-file aligned summary table is sorted deterministically.
    let table = assert_ok_no_ansi(
        &img_cmd()
            .env("NO_COLOR", "1")
            .args(["info", "--no-color"])
            .args([&b, &a])
            .output()
            .expect("info multi"),
        "info multi",
    );
    assert!(table.contains("FILE") && table.contains("EST. LIVE") && table.contains("BUDGET"));
    assert!(table.contains("2 files ·"), "{table}");
    let pos_a = table.find("alpha.png").expect("alpha row");
    let pos_b = table.find("beta.png").expect("beta row");
    assert!(pos_a < pos_b, "expected deterministic sort:\n{table}");
}

#[test]
fn human_default_views_across_commands_and_errors() {
    let tmp = TempDir::new().expect("tempdir");
    let src = tmp.path().join("src.png");
    let alt = tmp.path().join("alt.png");
    let qoi = tmp.path().join("out.qoi");
    let prev = tmp.path().join("prev.png");
    let geom = tmp.path().join("geom.png");
    let styled = tmp.path().join("styled.png");
    let run_out = tmp.path().join("run.png");
    let dag_path = tmp.path().join("pipe.json");
    let export_dir = tmp.path().join("dist");
    let manifest_path = tmp.path().join("manifest.json");

    write_png(&src, 96, 64, 0);
    write_png(&alt, 96, 64, 25);

    // convert
    let conv = assert_ok_no_ansi(
        &img_cmd()
            .arg("convert")
            .args([&src, &qoi])
            .output()
            .expect("convert"),
        "convert",
    );
    assert!(conv.starts_with("✓ ") && conv.contains(" → "), "{conv}");
    assert!(
        conv.contains("qoi") && conv.contains("ms") && conv.contains("%)"),
        "{conv}"
    );

    // preview
    let pv = assert_ok_no_ansi(
        &img_cmd()
            .arg("preview")
            .arg(&src)
            .args(["--max-edge", "32", "-o"])
            .arg(&prev)
            .output()
            .expect("preview"),
        "preview",
    );
    assert!(pv.starts_with("✓ ") && pv.contains("96×64 → 32×"), "{pv}");

    // diff: match and differ
    let diff_same = assert_ok_no_ansi(
        &img_cmd()
            .arg("diff")
            .args([&src, &src])
            .output()
            .expect("diff same"),
        "diff same",
    );
    assert!(diff_same.starts_with("✓ MATCH"), "{diff_same}");
    assert!(
        diff_same.contains("∞ dB") && diff_same.contains("0 / 24,576 RGBA samples"),
        "{diff_same}"
    );

    let diff_bad = assert_ok_no_ansi(
        &img_cmd()
            .arg("diff")
            .args([&src, &alt])
            .output()
            .expect("diff bad"),
        "diff bad",
    );
    assert!(diff_bad.starts_with("✗ DIFFER"), "{diff_bad}");
    assert!(
        diff_bad.contains("Max |Δ|") && diff_bad.contains("RMSE") && diff_bad.contains("PSNR"),
        "{diff_bad}"
    );

    // plan (pass + budget exceeded) and run
    let dag = json!({
        "version": DAG_SCHEMA_VERSION,
        "nodes": [
            { "id": "e1", "op": "exposure", "params": { "ev": 0.25 } },
            { "id": "inv", "inputs": ["e1"], "op": "invert" },
            { "id": "crop", "inputs": ["inv"], "op": "crop", "params": { "x": 0, "y": 0, "width": 64, "height": 48 } }
        ]
    });
    std::fs::write(&dag_path, dag.to_string()).expect("write dag");

    let plan_ok = assert_ok_no_ansi(
        &img_cmd()
            .arg("plan")
            .arg(&dag_path)
            .arg("--input")
            .arg(&src)
            .output()
            .expect("plan ok"),
        "plan ok",
    );
    assert!(plan_ok.starts_with("✓ PASS"), "{plan_ok}");
    assert!(plan_ok.contains("96×64 → 64×48"), "{plan_ok}");
    assert!(
        plan_ok.contains("3 ops → ") && plan_ok.contains("fused stage"),
        "{plan_ok}"
    );
    assert!(plan_ok.contains("Hash"), "{plan_ok}");

    let plan_fail = img_cmd()
        .args(["--max-mem", "1024", "plan"])
        .arg(&dag_path)
        .arg("--input")
        .arg(&src)
        .output()
        .expect("plan fail");
    assert_eq!(plan_fail.status.code(), Some(2));
    assert!(!plan_fail.stdout.contains(&0x1b));
    let plan_fail_txt = String::from_utf8_lossy(&plan_fail.stdout);
    assert!(
        plan_fail_txt.starts_with("✗ BUDGET EXCEEDED") && plan_fail_txt.contains("hint:"),
        "{plan_fail_txt}"
    );

    let run_txt = assert_ok_no_ansi(
        &img_cmd()
            .arg("run")
            .arg(&dag_path)
            .arg("--input")
            .arg(&src)
            .arg("-o")
            .arg(&run_out)
            .output()
            .expect("run"),
        "run",
    );
    assert!(
        run_txt.starts_with("✓ ") && run_txt.contains("96×64 → 64×48"),
        "{run_txt}"
    );
    assert!(
        run_txt.contains("fused stage") && run_txt.contains("sha256"),
        "{run_txt}"
    );

    // export
    let exp_txt = assert_ok_no_ansi(
        &img_cmd()
            .arg("export")
            .arg(&src)
            .arg("-o")
            .arg(&export_dir)
            .args(["--widths", "32,64", "--formats", "png,jpeg", "--manifest"])
            .arg(&manifest_path)
            .output()
            .expect("export"),
        "export",
    );
    assert!(
        exp_txt.starts_with("✓ ") && exp_txt.contains("→ 4 outputs"),
        "{exp_txt}"
    );
    assert!(
        exp_txt.contains("1 decode") && exp_txt.contains("OUTPUT"),
        "{exp_txt}"
    );
    assert!(manifest_path.is_file());

    // geometry
    let geom_txt = assert_ok_no_ansi(
        &img_cmd()
            .arg("geometry")
            .arg(&src)
            .arg("-o")
            .arg(&geom)
            .args(["--aspect", "1:1"])
            .output()
            .expect("geometry"),
        "geometry",
    );
    assert!(
        geom_txt.starts_with("✓ ") && geom_txt.contains("96×64 → 64×64"),
        "{geom_txt}"
    );
    assert!(geom_txt.contains("identity warp"), "{geom_txt}");

    // apply-style (standalone override)
    let style_txt = assert_ok_no_ansi(
        &img_cmd()
            .arg("apply-style")
            .arg(&src)
            .arg("-o")
            .arg(&styled)
            .args(["--ev", "0.5", "--sharpen", "0.2"])
            .output()
            .expect("apply-style"),
        "apply-style",
    );
    assert!(
        style_txt.starts_with("✓ ") && style_txt.contains("96×64 → 96×64 · png"),
        "{style_txt}"
    );
    assert!(
        style_txt.contains("EV +0.500") && style_txt.contains("sharpen"),
        "{style_txt}"
    );

    // ops (full + filtered + --json-schema always JSON)
    let ops_txt = assert_ok_no_ansi(&img_cmd().arg("ops").output().expect("ops"), "ops");
    assert!(ops_txt.starts_with("img ops "), "{ops_txt}");
    assert!(
        ops_txt.contains("point (") && ops_txt.contains("codecs ("),
        "{ops_txt}"
    );
    assert!(ops_txt.contains("img ops --json-schema"), "{ops_txt}");

    let ops_none = assert_ok_no_ansi(
        &img_cmd()
            .args(["ops", "--kind", "nonexistent"])
            .output()
            .expect("ops empty"),
        "ops empty",
    );
    assert!(
        ops_none.contains("no operators matched kind `nonexistent`"),
        "{ops_none}"
    );
    assert!(!ops_none.contains("codecs ("), "{ops_none}");

    let schema_txt = assert_ok_no_ansi(
        &img_cmd()
            .args(["ops", "--json-schema"])
            .output()
            .expect("ops schema"),
        "ops schema",
    );
    let schema_val: Value = serde_json::from_str(&schema_txt).expect("valid schema JSON");
    assert_eq!(
        schema_val["$schema"].as_str(),
        Some("https://json-schema.org/draft/2020-12/schema")
    );

    // Human error on stderr with updated `img` hint.
    let bad = img_cmd()
        .args(["--max-width", "32", "probe"])
        .arg(&src)
        .output()
        .expect("bad probe");
    assert_eq!(bad.status.code(), Some(2));
    assert!(!bad.stderr.contains(&0x1b));
    let err_txt = String::from_utf8_lossy(&bad.stderr);
    assert!(
        err_txt.starts_with("✗ error [BUDGET_EXCEEDED]: "),
        "{err_txt}"
    );
    assert!(err_txt.contains("hint: "), "{err_txt}");

    let bad_dag = tmp.path().join("bad.json");
    std::fs::write(&bad_dag, "{not json").expect("write bad dag");
    let bad_dag_out = img_cmd()
        .arg("plan")
        .arg(&bad_dag)
        .output()
        .expect("bad dag");
    assert!(!bad_dag_out.status.success());
    let bad_dag_err = String::from_utf8_lossy(&bad_dag_out.stderr);
    assert!(
        bad_dag_err.contains("img ops --json-schema"),
        "{bad_dag_err}"
    );
    assert!(!bad_dag_err.contains("libimg ops"), "{bad_dag_err}");
}

#[test]
fn agent_mode_json_ndjson_parity_and_structured_errors() {
    let tmp = TempDir::new().expect("tempdir");
    let a = tmp.path().join("a.png");
    let b = tmp.path().join("b.png");
    write_png(&a, 64, 48, 0);
    write_png(&b, 64, 48, 5);

    // `--agent` == `IMG_AGENT=1` == `LIBIMG_AGENT=1` == `--ndjson` for `probe`.
    let by_flag = assert_ok_no_ansi(
        &img_cmd()
            .args(["--agent", "probe"])
            .args([&b, &a])
            .output()
            .expect("agent flag"),
        "agent flag",
    );
    let by_img_env = assert_ok_no_ansi(
        &img_cmd()
            .env("IMG_AGENT", "1")
            .arg("probe")
            .args([&a, &b])
            .output()
            .expect("IMG_AGENT"),
        "IMG_AGENT",
    );
    let by_legacy_env = assert_ok_no_ansi(
        &img_cmd()
            .env("LIBIMG_AGENT", "1")
            .arg("probe")
            .args([&a, &b])
            .output()
            .expect("LIBIMG_AGENT"),
        "LIBIMG_AGENT",
    );
    let by_ndjson = assert_ok_no_ansi(
        &img_cmd()
            .args(["--ndjson", "probe"])
            .args([&a, &b])
            .output()
            .expect("ndjson probe"),
        "ndjson probe",
    );
    assert_eq!(by_flag, by_img_env);
    assert_eq!(by_flag, by_legacy_env);
    assert_eq!(by_flag, by_ndjson);
    let recs: Vec<AgentProbeRecord> = by_flag
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid AgentProbeRecord"))
        .collect();
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[0].v, AGENT_PROBE_SCHEMA_VERSION);

    // `IMG_AGENT=0` explicitly overrides `LIBIMG_AGENT=1` back to human default.
    let overridden = assert_ok_no_ansi(
        &img_cmd()
            .env("IMG_AGENT", "0")
            .env("LIBIMG_AGENT", "1")
            .arg("probe")
            .arg(&a)
            .output()
            .expect("IMG_AGENT=0"),
        "IMG_AGENT=0",
    );
    assert!(
        overridden.contains("64×48 · <0.01 MP · 4:3"),
        "{overridden}"
    );

    // Global `--ndjson` works both before and after `export`.
    let exp_dir = tmp.path().join("exp");
    let exp_nd = assert_ok_no_ansi(
        &img_cmd()
            .args(["--ndjson", "export"])
            .arg(&a)
            .arg("-o")
            .arg(&exp_dir)
            .args(["--widths", "32", "--formats", "png,jpeg"])
            .output()
            .expect("export ndjson"),
        "export ndjson",
    );
    let exp_nd_after = assert_ok_no_ansi(
        &img_cmd()
            .arg("export")
            .arg(&a)
            .arg("-o")
            .arg(&exp_dir)
            .args(["--widths", "32", "--formats", "png,jpeg", "--ndjson"])
            .output()
            .expect("export ndjson suffix"),
        "export ndjson suffix",
    );
    assert_eq!(exp_nd, exp_nd_after);
    let entries: Vec<ExportManifestEntry> = exp_nd
        .lines()
        .map(|l| serde_json::from_str(l).expect("manifest entry"))
        .collect();
    assert_eq!(entries.len(), 2);

    // Structured, ANSI-free JSON errors on stderr for --json, --ndjson, --agent,
    // IMG_AGENT=1, clap parse errors, and `img mcp` parse/startup failures.
    let err_cases = [
        img_cmd()
            .args(["--json", "--max-width", "16", "probe"])
            .arg(&a)
            .output()
            .expect("json err"),
        img_cmd()
            .args(["--ndjson", "export", "--widths", "32", "--formats", "png"])
            .arg(tmp.path().join("missing.png"))
            .output()
            .expect("ndjson err"),
        img_cmd()
            .args(["--agent", "no-such-subcommand"])
            .output()
            .expect("agent clap err"),
        img_cmd()
            .env("IMG_AGENT", "1")
            .env("CLICOLOR_FORCE", "1")
            .args(["--format", "--json", "probe"])
            .output()
            .expect("agent format err"),
        img_cmd()
            .args(["mcp", "--bogus"])
            .output()
            .expect("mcp parse err"),
        img_cmd()
            .env("IMG_MAX_WIDTH", "not-a-number")
            .arg("mcp")
            .output()
            .expect("mcp startup err"),
    ];
    for (idx, out) in err_cases.iter().enumerate() {
        assert!(!out.status.success(), "case {idx} unexpectedly succeeded");
        assert!(!out.stderr.contains(&0x1b), "case {idx} stderr had ANSI");
        let parsed: Value = serde_json::from_slice(&out.stderr).unwrap_or_else(|e| {
            panic!(
                "case {idx} stderr was not JSON ({e}): {}",
                String::from_utf8_lossy(&out.stderr)
            )
        });
        assert!(parsed["code"].as_str().is_some(), "case {idx}: {parsed}");
        assert!(parsed["message"].as_str().is_some(), "case {idx}: {parsed}");
    }

    // Missing-argument clap JSON errors preserve the required argument names.
    for (args, expected) in [
        (&["--agent", "probe"][..], &["<PATHS>..."][..]),
        (&["--agent", "export"][..], &["--widths", "--formats"][..]),
    ] {
        let out = img_cmd().args(args).output().expect("missing args");
        assert_eq!(out.status.code(), Some(3));
        assert!(!out.stderr.contains(&0x1b));
        let parsed: Value = serde_json::from_slice(&out.stderr).expect("json err");
        let msg = parsed["message"].as_str().expect("message");
        for needle in expected {
            assert!(msg.contains(needle), "missing {needle} in {msg:?}");
        }
    }

    // `img mcp` responds cleanly over stdio without needing `--agent`.
    let mut child = img_cmd()
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn img mcp");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        writeln!(
            stdin,
            "{}",
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} })
        )
        .expect("write init");
    }
    let mcp_out = child.wait_with_output().expect("wait mcp");
    let mcp_txt = assert_ok_no_ansi(&mcp_out, "img mcp");
    let resp: Value = serde_json::from_str(mcp_txt.trim()).expect("mcp json");
    assert_eq!(resp["id"], 1);
    assert_eq!(resp["result"]["serverInfo"]["name"], "libimg-mcp");
}

#[test]
fn img_env_vars_precedence_and_libimg_fallback() {
    let tmp = TempDir::new().expect("tempdir");
    let src = tmp.path().join("sample.png");
    write_png(&src, 64, 48, 0);

    // IMG_FORMAT overrides LIBIMG_FORMAT; empty IMG_FORMAT falls back; invalid fails loudly.
    let fmt_json = assert_ok_no_ansi(
        &img_cmd()
            .env("IMG_FORMAT", "json")
            .env("LIBIMG_FORMAT", "human")
            .arg("probe")
            .arg(&src)
            .output()
            .expect("IMG_FORMAT=json"),
        "IMG_FORMAT=json",
    );
    let pv: Value = serde_json::from_str(&fmt_json).expect("probe json");
    assert_eq!(pv["width"], 64);

    let fmt_fb = assert_ok_no_ansi(
        &img_cmd()
            .env("IMG_FORMAT", "  ")
            .env("LIBIMG_FORMAT", "json")
            .arg("probe")
            .arg(&src)
            .output()
            .expect("LIBIMG_FORMAT fallback"),
        "LIBIMG_FORMAT fallback",
    );
    assert_eq!(fmt_json, fmt_fb);

    let fmt_bad = img_cmd()
        .env("IMG_FORMAT", "xml")
        .env("LIBIMG_FORMAT", "json")
        .arg("probe")
        .arg(&src)
        .output()
        .expect("bad IMG_FORMAT");
    assert!(!fmt_bad.status.success());
    assert!(String::from_utf8_lossy(&fmt_bad.stderr).contains("IMG_FORMAT"));

    // IMG_CONFIG overrides LIBIMG_CONFIG; LIBIMG_CONFIG still works as fallback.
    let cfg_a = tmp.path().join("a.toml");
    let cfg_b = tmp.path().join("b.toml");
    for (path, id) in [(&cfg_a, "fmt_img_env"), (&cfg_b, "fmt_legacy_env")] {
        std::fs::write(
            path,
            format!(
                "[[formats]]\nid = \"{id}\"\ndisplay_name = \"{id}\"\nmime_type = \"image/x-{id}\"\nextensions = [\"{id}\"]\nmagic_hex = \"52415758\"\ncan_decode = true\ncan_encode = false\n"
            ),
        )
        .expect("write cfg");
    }
    let ops_a = assert_ok_no_ansi(
        &img_cmd()
            .env("IMG_CONFIG", &cfg_a)
            .env("LIBIMG_CONFIG", &cfg_b)
            .args(["--json", "ops"])
            .output()
            .expect("IMG_CONFIG"),
        "IMG_CONFIG",
    );
    assert!(ops_a.contains("fmt_img_env") && !ops_a.contains("fmt_legacy_env"));

    let ops_b = assert_ok_no_ansi(
        &img_cmd()
            .env("LIBIMG_CONFIG", &cfg_b)
            .args(["--json", "ops"])
            .output()
            .expect("LIBIMG_CONFIG"),
        "LIBIMG_CONFIG",
    );
    assert!(ops_b.contains("fmt_legacy_env"));

    // IMG_MAX_WIDTH, IMG_MAX_HEIGHT, IMG_MAX_MEM, IMG_MAX_BYTES_READ, IMG_TIMEOUT_MS
    // take precedence over LIBIMG_* and reject invalid values without falling back.
    for (primary, legacy, tight, loose) in [
        ("IMG_MAX_WIDTH", "LIBIMG_MAX_WIDTH", "32", "128"),
        ("IMG_MAX_HEIGHT", "LIBIMG_MAX_HEIGHT", "32", "128"),
        ("IMG_MAX_MEM", "LIBIMG_MAX_MEM", "64", "64M"),
        ("IMG_MAX_BYTES_READ", "LIBIMG_MAX_BYTES_READ", "8", "1M"),
    ] {
        let fail_primary = img_cmd()
            .env(primary, tight)
            .env(legacy, loose)
            .args(["--json", "probe"])
            .arg(&src)
            .output()
            .expect(primary);
        assert_eq!(
            fail_primary.status.code(),
            Some(2),
            "{primary}={tight} should fail: stdout={} stderr={}",
            String::from_utf8_lossy(&fail_primary.stdout),
            String::from_utf8_lossy(&fail_primary.stderr)
        );

        let pass_primary = img_cmd()
            .env(primary, loose)
            .env(legacy, tight)
            .args(["--json", "probe"])
            .arg(&src)
            .output()
            .expect(primary);
        assert!(
            pass_primary.status.success(),
            "{primary}={loose} should override {legacy}={tight}: {}",
            String::from_utf8_lossy(&pass_primary.stderr)
        );

        let fail_legacy = img_cmd()
            .env(primary, "")
            .env(legacy, tight)
            .args(["--json", "probe"])
            .arg(&src)
            .output()
            .expect(legacy);
        assert_eq!(fail_legacy.status.code(), Some(2), "{legacy} fallback");
    }

    // IMG_TIMEOUT_MS: valid value accepted, invalid value rejected naming IMG_TIMEOUT_MS.
    assert_ok_no_ansi(
        &img_cmd()
            .env("IMG_TIMEOUT_MS", "5000")
            .env("LIBIMG_TIMEOUT_MS", "bogus")
            .args(["--json", "probe"])
            .arg(&src)
            .output()
            .expect("IMG_TIMEOUT_MS valid"),
        "IMG_TIMEOUT_MS valid",
    );
    for (primary, legacy) in [
        ("IMG_MAX_WIDTH", "LIBIMG_MAX_WIDTH"),
        ("IMG_MAX_HEIGHT", "LIBIMG_MAX_HEIGHT"),
        ("IMG_MAX_MEM", "LIBIMG_MAX_MEM"),
        ("IMG_MAX_BYTES_READ", "LIBIMG_MAX_BYTES_READ"),
        ("IMG_TIMEOUT_MS", "LIBIMG_TIMEOUT_MS"),
    ] {
        let bad = img_cmd()
            .env(primary, "nope")
            .env(legacy, "1000")
            .args(["--json", "probe"])
            .arg(&src)
            .output()
            .expect("invalid env");
        assert!(!bad.status.success(), "{primary}=nope should fail");
        let err: Value = serde_json::from_slice(&bad.stderr).expect("json err");
        assert_eq!(err["code"].as_str(), Some("INVALID_INPUT"));
        assert!(
            err["message"].as_str().is_some_and(|m| m.contains(primary)),
            "{primary} missing from error: {err}"
        );
    }
}

#[test]
fn remaining_cli_flags_format_modes_and_term_dumb_contracts() {
    let dir = TempDir::new().unwrap();
    let src_a = dir.path().join("a.png");
    let src_b = dir.path().join("b.png");
    write_png(&src_a, 16, 12, 10);
    write_png(&src_b, 16, 12, 12);

    // Global budget flags: --max-height, --max-bytes-read, --timeout-ms.
    let ok_budget = img_cmd()
        .args([
            "--format",
            "json",
            "--max-height",
            "12",
            "--max-bytes-read",
            "1M",
            "--timeout-ms",
            "5000",
            "probe",
            "--previews",
            "--no-cull",
            "--no-cluster",
        ])
        .arg(&src_a)
        .output()
        .unwrap();
    assert!(
        ok_budget.status.success(),
        "{}",
        String::from_utf8_lossy(&ok_budget.stderr)
    );
    let probe_json: Value = serde_json::from_slice(&ok_budget.stdout).unwrap();
    assert_eq!(probe_json["width"], 16);
    assert_eq!(probe_json["height"], 12);

    let bad_h = img_cmd()
        .args(["--format", "json", "--max-height", "8", "probe"])
        .arg(&src_a)
        .output()
        .unwrap();
    assert!(!bad_h.status.success());
    let bad_h_err: Value = serde_json::from_slice(&bad_h.stderr).unwrap();
    assert_eq!(bad_h_err["code"], "BUDGET_EXCEEDED", "{bad_h_err}");

    let bad_read = img_cmd()
        .args(["--format", "json", "--max-bytes-read", "4", "probe"])
        .arg(&src_a)
        .output()
        .unwrap();
    assert!(!bad_read.status.success());
    let bad_read_err: Value = serde_json::from_slice(&bad_read.stderr).unwrap();
    assert_eq!(bad_read_err["code"], "BUDGET_EXCEEDED", "{bad_read_err}");

    let bad_timeout = img_cmd()
        .args(["--format", "json", "--timeout-ms", "0", "probe"])
        .arg(&src_a)
        .output()
        .unwrap();
    assert!(!bad_timeout.status.success());
    let bad_to_err: Value = serde_json::from_slice(&bad_timeout.stderr).unwrap();
    assert_eq!(bad_to_err["code"], "MALFORMED_CONTAINER", "{bad_to_err}");
    assert!(
        bad_to_err["message"]
            .as_str()
            .is_some_and(|m| m.contains("WallMs")),
        "{bad_to_err}"
    );

    // --format ndjson + probe culling/clustering/noise flags across two images.
    let probe_ndjson = img_cmd()
        .args([
            "--agent",
            "--format",
            "ndjson",
            "probe",
            "--noise",
            "--cull-edge",
            "32",
            "--burst-hamming",
            "8",
            "--burst-gap-s",
            "2.5",
            "--bracket-ev",
            "0.5",
        ])
        .arg(&src_a)
        .arg(&src_b)
        .output()
        .unwrap();
    assert!(
        probe_ndjson.status.success(),
        "{}",
        String::from_utf8_lossy(&probe_ndjson.stderr)
    );
    let nd_text = String::from_utf8(probe_ndjson.stdout).unwrap();
    let nd_lines: Vec<Value> = nd_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(nd_lines.len(), 2, "{nd_text}");
    assert_eq!(nd_lines[0]["v"], AGENT_PROBE_SCHEMA_VERSION, "{nd_text}");
    assert_eq!(nd_lines[1]["v"], AGENT_PROBE_SCHEMA_VERSION, "{nd_text}");

    // Also verify --agent probe --no-cull omits/clears cull metrics and --no-cluster runs cleanly.
    let probe_nocull = img_cmd()
        .args(["--agent", "probe", "--no-cull", "--no-cluster"])
        .arg(&src_a)
        .output()
        .unwrap();
    assert!(
        probe_nocull.status.success(),
        "{}",
        String::from_utf8_lossy(&probe_nocull.stderr)
    );
    let nc_rec: AgentProbeRecord = serde_json::from_slice(&probe_nocull.stdout).unwrap();
    assert!(nc_rec.cull.is_none());

    // TERM=dumb produces ANSI-free human output.
    let dumb = img_cmd()
        .env("TERM", "dumb")
        .arg("probe")
        .arg(&src_a)
        .output()
        .unwrap();
    assert!(
        dumb.status.success(),
        "{}",
        String::from_utf8_lossy(&dumb.stderr)
    );
    let dumb_out = String::from_utf8(dumb.stdout).unwrap();
    assert!(!dumb_out.contains("\x1b["), "unexpected ANSI: {dumb_out:?}");
    assert!(
        dumb_out.contains("16") && dumb_out.contains("12"),
        "{dumb_out}"
    );

    // convert --out-format (explicit format overriding generic .bin extension).
    let conv_out = dir.path().join("converted.bin");
    let conv = img_cmd()
        .args(["--json", "convert", "--out-format", "png"])
        .arg(&src_a)
        .arg(&conv_out)
        .output()
        .unwrap();
    assert!(
        conv.status.success(),
        "{}",
        String::from_utf8_lossy(&conv.stderr)
    );
    assert!(
        std::fs::read(&conv_out)
            .unwrap()
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );

    // preview --inline-base64 --out-format.
    let prev = img_cmd()
        .args([
            "--json",
            "preview",
            "--max-edge",
            "8",
            "--out-format",
            "png",
            "--inline-base64",
        ])
        .arg(&src_a)
        .output()
        .unwrap();
    assert!(
        prev.status.success(),
        "{}",
        String::from_utf8_lossy(&prev.stderr)
    );
    let prev_json: Value = serde_json::from_slice(&prev.stdout).unwrap();
    assert!(
        prev_json["inline_base64"]
            .as_str()
            .is_some_and(|s| s.starts_with("iVBOR")),
        "expected PNG base64 in {prev_json}"
    );

    // diff --abs-tol (strict 0.0 reports mismatches, generous 0.05 reports 0).
    let diff_strict = img_cmd()
        .args(["--json", "diff", "--abs-tol", "0.0"])
        .arg(&src_a)
        .arg(&src_b)
        .output()
        .unwrap();
    assert!(
        diff_strict.status.success(),
        "{}",
        String::from_utf8_lossy(&diff_strict.stderr)
    );
    let ds_json: Value = serde_json::from_slice(&diff_strict.stdout).unwrap();
    assert_eq!(ds_json["exact_match"], false, "{ds_json}");
    assert!(
        ds_json["mismatches"].as_u64().is_some_and(|n| n > 0),
        "{ds_json}"
    );

    let diff_loose = img_cmd()
        .args(["--json", "diff", "--abs-tol", "0.05"])
        .arg(&src_a)
        .arg(&src_b)
        .output()
        .unwrap();
    assert!(
        diff_loose.status.success(),
        "{}",
        String::from_utf8_lossy(&diff_loose.stderr)
    );
    let dl_json: Value = serde_json::from_slice(&diff_loose.stdout).unwrap();
    assert_eq!(dl_json["abs_tol"], 0.05, "{dl_json}");
    assert_eq!(dl_json["mismatches"], 0, "{dl_json}");

    // run --out-format.
    let dag_path = dir.path().join("pipe.json");
    std::fs::write(
        &dag_path,
        serde_json::to_vec(&json!({
            "version": DAG_SCHEMA_VERSION,
            "nodes": [{ "id": "inv", "op": "invert" }]
        }))
        .unwrap(),
    )
    .unwrap();
    let run_out = dir.path().join("ran.bin");
    let ran = img_cmd()
        .args(["--json", "run"])
        .arg(&dag_path)
        .arg("--input")
        .arg(&src_a)
        .arg("-o")
        .arg(&run_out)
        .args(["--out-format", "png"])
        .output()
        .unwrap();
    assert!(
        ran.status.success(),
        "{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    assert!(
        std::fs::read(&run_out)
            .unwrap()
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );

    // export --allow-upscale --embed-icc --metadata.
    let exp_dir = dir.path().join("exp");
    let exp = img_cmd()
        .args(["--json", "export"])
        .arg(&src_a)
        .arg("--out-dir")
        .arg(&exp_dir)
        .args([
            "--widths",
            "32",
            "--formats",
            "png",
            "--metadata",
            "strip-all-except-color",
            "--embed-icc",
            "true",
            "--allow-upscale",
        ])
        .output()
        .unwrap();
    assert!(
        exp.status.success(),
        "{}",
        String::from_utf8_lossy(&exp.stderr)
    );
    let exp_json: Value = serde_json::from_slice(&exp.stdout).unwrap();
    let entries = exp_json["outputs"].as_array().expect("export outputs");
    assert_eq!(entries.len(), 1, "{exp_json}");
    assert_eq!(
        entries[0]["width"], 32,
        "expected upscaled 32px: {exp_json}"
    );
}

#[cfg(unix)]
#[test]
fn human_tty_pty_e2e_emits_ansi_and_respects_term_dumb() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("pty.png");
    write_png(&src, 8, 6, 40);

    let py_runner = r#"
import os, pty, select, subprocess, sys
master, slave = pty.openpty()
env = os.environ.copy()
for k in ("IMG_AGENT", "LIBIMG_AGENT", "IMG_FORMAT", "LIBIMG_FORMAT", "NO_COLOR", "CLICOLOR_FORCE"):
    env.pop(k, None)
env["TERM"] = sys.argv[1]
proc = subprocess.Popen(sys.argv[2:], stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True)
os.close(slave)
chunks = []
try:
    while True:
        r, _, _ = select.select([master], [], [], 10.0)
        if not r:
            proc.kill()
            break
        try:
            data = os.read(master, 4096)
        except OSError:
            break
        if not data:
            break
        chunks.append(data)
finally:
    os.close(master)
rc = proc.wait(timeout=10)
sys.stdout.buffer.write(b"".join(chunks))
sys.exit(rc)
"#;

    let run_pty = |term: &str| -> Output {
        Command::new("python3")
            .args(["-c", py_runner, term, env!("CARGO_BIN_EXE_img"), "probe"])
            .arg(&src)
            .output()
            .expect("spawn python3 pty.openpty runner")
    };

    let color = run_pty("xterm-256color");
    assert!(
        color.status.success(),
        "{}",
        String::from_utf8_lossy(&color.stderr)
    );
    let color_out = String::from_utf8_lossy(&color.stdout);
    assert!(
        color_out.contains("\x1b["),
        "expected ANSI escape sequences on real PTY, got: {color_out:?}"
    );
    assert!(color_out.contains("pty.png"), "{color_out}");

    let dumb = run_pty("dumb");
    assert!(
        dumb.status.success(),
        "{}",
        String::from_utf8_lossy(&dumb.stderr)
    );
    let dumb_out = String::from_utf8_lossy(&dumb.stdout);
    assert!(
        !dumb_out.contains("\x1b["),
        "TERM=dumb must suppress ANSI escapes on real PTY, got: {dumb_out:?}"
    );
    assert!(dumb_out.contains("pty.png"), "{dumb_out}");
}
