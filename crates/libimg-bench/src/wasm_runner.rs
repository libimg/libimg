use crate::doctor::find_in_path;
use crate::memory::run_subprocess_with_memory_probe;
use crate::oracles::OracleImage;
use anyhow::{Context, Result, bail};
use brotli::CompressorWriter;
use flate2::Compression;
use flate2::write::GzEncoder;
use libimg_bench_schema::{WasmArtifactSpec, WasmFeaturesProfile, WasmTimingMetrics};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::TempDir;
use tiny_http::{Header, Method, Response, Server, StatusCode};

/// Inspect a `.wasm` binary and compute exact `raw_bytes`, `gzip_bytes`, and `brotli_bytes`.
pub fn inspect_wasm_artifact(
    wasm_path: &Path,
    features_profile: WasmFeaturesProfile,
    shared_memory: bool,
    max_memory_pages_64k: u32,
    toolchain: &str,
    wasm_opt_flags: &str,
) -> Result<WasmArtifactSpec> {
    let raw = fs::read(wasm_path)
        .with_context(|| format!("reading WASM artifact {}", wasm_path.display()))?;
    inspect_wasm_bytes(
        &raw,
        features_profile,
        shared_memory,
        max_memory_pages_64k,
        toolchain,
        wasm_opt_flags,
    )
}

pub fn inspect_wasm_bytes(
    raw: &[u8],
    features_profile: WasmFeaturesProfile,
    shared_memory: bool,
    max_memory_pages_64k: u32,
    toolchain: &str,
    wasm_opt_flags: &str,
) -> Result<WasmArtifactSpec> {
    if raw.len() < 8 || &raw[..4] != b"\0asm" {
        bail!("artifact does not start with valid WebAssembly magic \\0asm");
    }

    let raw_bytes = u64::try_from(raw.len()).unwrap_or(u64::MAX);

    let mut gz = GzEncoder::new(Vec::new(), Compression::best());
    gz.write_all(raw)?;
    let gz_vec = gz.finish()?;
    let gzip_bytes = u64::try_from(gz_vec.len()).unwrap_or(u64::MAX);

    let mut br_vec = Vec::new();
    {
        let mut br = CompressorWriter::new(&mut br_vec, 4096, 9, 22);
        br.write_all(raw)?;
    }
    let brotli_bytes = u64::try_from(br_vec.len()).unwrap_or(u64::MAX);

    Ok(WasmArtifactSpec {
        toolchain: toolchain.to_string(),
        wasm_opt_flags: wasm_opt_flags.to_string(),
        raw_bytes,
        gzip_bytes,
        brotli_bytes,
        features_profile,
        shared_memory,
        max_memory_pages_64k,
    })
}

#[derive(Debug, Clone)]
pub struct WasmRunOutput {
    pub wasm_timing: WasmTimingMetrics,
    pub samples_ns: Vec<u64>,
    pub vm_hwm_bytes: u64,
    pub simd128: bool,
}

/// Execute a `.wasm` benchmark artifact via `wasmtime` CLI when installed, toggling `-W simd=y/n`,
/// measuring cold compile+instantiate+first-op ms and linear memory HWM.
/// Returns `Ok(None)` cleanly if `wasmtime` is not installed on the host.
pub fn run_wasmtime_bench(
    wasm_path: &Path,
    extra_args: &[String],
    simd128: bool,
    warmup_iters: u32,
    timed_runs: u32,
    timeout: Duration,
) -> Result<Option<WasmRunOutput>> {
    let Some(wt_exe) = find_in_path("wasmtime") else {
        return Ok(None);
    };
    if !wasm_path.is_file() {
        bail!("WASM binary {} does not exist", wasm_path.display());
    }

    let simd_flag = if simd128 { "simd=y" } else { "simd=n" };

    // Cold compile + instantiate probe (minimal overhead invocation)
    let mut compile_args = vec![
        "compile".to_string(),
        "-W".to_string(),
        simd_flag.to_string(),
        "-o".to_string(),
    ];
    let tmp_cwasm = tempfile::NamedTempFile::new()?;
    compile_args.push(tmp_cwasm.path().to_string_lossy().to_string());
    compile_args.push(wasm_path.to_string_lossy().to_string());

    let t_comp = Instant::now();
    let c_sub = run_subprocess_with_memory_probe(&wt_exe, &compile_args, &[], timeout)?;
    let fetch_compile_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
    if !c_sub.status.success() {
        bail!(
            "wasmtime compile failed ({}): {}",
            c_sub.status,
            String::from_utf8_lossy(&c_sub.stderr).trim()
        );
    }

    let mut run_args = vec![
        "run".to_string(),
        "--allow-precompiled".to_string(),
        "-W".to_string(),
        simd_flag.to_string(),
        tmp_cwasm.path().to_string_lossy().to_string(),
        "--".to_string(),
    ];
    run_args.extend(extra_args.iter().cloned());

    let mut first_op_ms = 0.0;
    for i in 0..warmup_iters.max(1) {
        let t0 = Instant::now();
        let sub = run_subprocess_with_memory_probe(&wt_exe, &run_args, &[], timeout)?;
        if !sub.status.success() {
            bail!(
                "wasmtime warmup failed ({}): {}",
                sub.status,
                String::from_utf8_lossy(&sub.stderr).trim()
            );
        }
        if i == 0 {
            first_op_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
    }

    let mut samples_ns = Vec::with_capacity(timed_runs.max(1) as usize);
    let mut max_hwm = 0u64;
    for _ in 0..timed_runs.max(1) {
        let sub = run_subprocess_with_memory_probe(&wt_exe, &run_args, &[], timeout)?;
        if !sub.status.success() {
            bail!(
                "wasmtime run failed ({}): {}",
                sub.status,
                String::from_utf8_lossy(&sub.stderr).trim()
            );
        }
        samples_ns.push(sub.wall_ns.max(1));
        max_hwm = max_hwm.max(sub.mem.vm_hwm_bytes);
    }

    Ok(Some(WasmRunOutput {
        wasm_timing: WasmTimingMetrics {
            fetch_compile_ms,
            instantiate_ms: first_op_ms,
            first_op_ms,
            js_bridge_copy_bytes: 0,
        },
        samples_ns,
        vm_hwm_bytes: max_hwm,
        simd128,
    }))
}

pub fn run_wasmtime_bomb(
    wasm_path: &Path,
    extra_args: &[String],
    simd128: bool,
    timeout: Duration,
) -> Result<Option<crate::memory::SubprocessOutcome>> {
    let Some(wt_exe) = find_in_path("wasmtime") else {
        return Ok(None);
    };
    if !wasm_path.is_file() {
        bail!("WASM binary {} does not exist", wasm_path.display());
    }
    let simd_flag = if simd128 { "simd=y" } else { "simd=n" };
    let mut run_args = vec![
        "run".to_string(),
        "-W".to_string(),
        simd_flag.to_string(),
        wasm_path.to_string_lossy().to_string(),
        "--".to_string(),
    ];
    run_args.extend(extra_args.iter().cloned());
    let sub = run_subprocess_with_memory_probe(&wt_exe, &run_args, &[], timeout)?;
    Ok(Some(sub))
}

#[derive(Debug, Clone)]
pub struct BuiltWasmBundle {
    pub profile: WasmFeaturesProfile,
    pub simd128: bool,
    pub bundle_dir: PathBuf,
    pub wasm_path: PathBuf,
    pub js_path: PathBuf,
    pub artifact_spec: WasmArtifactSpec,
}

fn profile_feature_name(profile: WasmFeaturesProfile) -> &'static str {
    match profile {
        WasmFeaturesProfile::Minimal => "minimal",
        WasmFeaturesProfile::WebDefault => "web_default",
        WasmFeaturesProfile::FullRawHdr => "full_raw_hdr",
    }
}

pub fn parse_wasm_profile(raw: &str) -> Result<WasmFeaturesProfile> {
    match raw.trim() {
        "minimal" => Ok(WasmFeaturesProfile::Minimal),
        "web_default" => Ok(WasmFeaturesProfile::WebDefault),
        "full_raw_hdr" => Ok(WasmFeaturesProfile::FullRawHdr),
        other => bail!("unsupported wasm_features_profile '{other}'"),
    }
}

pub(crate) fn find_workspace_root() -> Result<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")));

    for start in candidates {
        let mut cur = Some(start.as_path());
        while let Some(dir) = cur {
            if dir.join("Cargo.toml").is_file()
                && dir.join("crates/libimg-wasm/Cargo.toml").is_file()
            {
                return Ok(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    bail!("unable to locate libimg workspace root containing crates/libimg-wasm/Cargo.toml")
}

fn find_wasm_bindgen_exe() -> Option<PathBuf> {
    if let Some(p) = find_in_path("wasm-bindgen") {
        return Some(p);
    }
    if let Some(home) = std::env::var_os("HOME") {
        let p = PathBuf::from(home).join(".cargo/bin/wasm-bindgen");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn find_headless_chrome() -> Option<(PathBuf, String)> {
    static CHROME_INFO: OnceLock<Option<(PathBuf, String)>> = OnceLock::new();
    CHROME_INFO
        .get_or_init(|| {
            let candidates = [
                find_in_path("google-chrome"),
                find_in_path("chromium"),
                find_in_path("chromium-browser"),
                Some(PathBuf::from("/usr/bin/google-chrome")).filter(|p| p.is_file()),
            ];
            let exe = candidates.into_iter().flatten().next()?;
            let out = Command::new(&exe).arg("--version").output().ok()?;
            let version = if out.status.success() {
                String::from_utf8_lossy(&out.stdout).trim().to_string()
            } else {
                "chromium-headless".to_string()
            };
            Some((exe, version))
        })
        .clone()
}

pub fn has_wasm_runtime_host() -> bool {
    find_in_path("wasmtime").is_some() || find_headless_chrome().is_some()
}

pub fn has_chrome_wasm_bundle_host() -> bool {
    find_headless_chrome().is_some() && find_wasm_bindgen_exe().is_some()
}

type WasmBundleCache = Mutex<HashMap<(String, bool, bool), BuiltWasmBundle>>;

/// Build (once per process + profile) the real `wasm32-unknown-unknown` `--profile wasm-release`
/// `libimg-wasm` artifact, bind via `wasm-bindgen --target web`, and measure exact raw/gzip/brotli sizes.
pub fn ensure_libimg_wasm_bundle(
    profile: WasmFeaturesProfile,
    simd128: bool,
    shared_memory: bool,
    work_dir: &Path,
) -> Result<BuiltWasmBundle> {
    static CACHE: OnceLock<WasmBundleCache> = OnceLock::new();
    let feat = profile_feature_name(profile);
    let key = (feat.to_string(), simd128, shared_memory);

    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
        && hit.wasm_path.is_file()
        && hit.js_path.is_file()
    {
        return Ok(hit.clone());
    }

    let ws_root = find_workspace_root()?;
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| ws_root.join("target"));

    let mut cmd = Command::new("cargo");
    cmd.current_dir(&ws_root)
        .arg("build")
        .arg("--offline")
        .arg("--locked")
        .arg("-p")
        .arg("libimg-wasm")
        .arg("--target")
        .arg("wasm32-unknown-unknown")
        .arg("--profile")
        .arg("wasm-release")
        .arg("--no-default-features")
        .arg("--features")
        .arg(feat)
        .env("CARGO_TARGET_DIR", &target_dir);

    // Strip host cargo-llvm-cov instrumentation from the nested wasm32-unknown-unknown
    // build: wasm32 lacks `profiler_builtins`, and coverage flags would skew H7 bundle size.
    if std::env::var_os("CARGO_LLVM_COV").is_some()
        || std::env::var_os("__CARGO_LLVM_COV_RUSTC_WRAPPER").is_some()
    {
        for (key, _) in std::env::vars_os() {
            if key.to_str().is_some_and(|k| {
                k.starts_with("__CARGO_LLVM_COV_") || k.starts_with("CARGO_LLVM_COV")
            }) {
                cmd.env_remove(key);
            }
        }
        cmd.env_remove("RUSTC_WRAPPER")
            .env_remove("RUSTC_WORKSPACE_WRAPPER")
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .env_remove("LLVM_PROFILE_FILE");
    }

    let existing_flags = std::env::var("RUSTFLAGS").unwrap_or_default();
    let mut cleaned = existing_flags
        .replace("-C instrument-coverage", "")
        .replace("-Cinstrument-coverage", "")
        .trim()
        .to_string();
    if !cleaned.is_empty() {
        cleaned.push(' ');
    }
    if simd128 {
        cleaned.push_str("-C target-feature=+simd128");
    } else {
        cleaned.push_str("-C target-feature=-simd128");
    }
    cmd.env("RUSTFLAGS", cleaned);

    let build_out = cmd
        .output()
        .with_context(|| format!("building libimg-wasm ({feat}) for wasm32-unknown-unknown"))?;
    if !build_out.status.success() {
        bail!(
            "cargo build libimg-wasm ({feat}) failed ({}): {}",
            build_out.status,
            String::from_utf8_lossy(&build_out.stderr).trim()
        );
    }

    let raw_wasm = target_dir.join("wasm32-unknown-unknown/wasm-release/libimg_wasm.wasm");
    if !raw_wasm.is_file() {
        bail!(
            "expected built wasm artifact at {}, not found",
            raw_wasm.display()
        );
    }

    let simd_tag = if simd128 { "simd128" } else { "scalar" };
    let bundle_dir = work_dir
        .join("wasm_bundles")
        .join(format!("{feat}_{simd_tag}"));
    fs::create_dir_all(&bundle_dir)
        .with_context(|| format!("creating WASM bundle dir {}", bundle_dir.display()))?;

    let (wasm_path, js_path, toolchain, opt_flags) = if let Some(wb_exe) = find_wasm_bindgen_exe() {
        let wb_out = Command::new(&wb_exe)
            .arg(&raw_wasm)
            .arg("--out-dir")
            .arg(&bundle_dir)
            .arg("--target")
            .arg("web")
            .output()
            .with_context(|| format!("running wasm-bindgen on {}", raw_wasm.display()))?;
        if !wb_out.status.success() {
            bail!(
                "wasm-bindgen failed ({}): {}",
                wb_out.status,
                String::from_utf8_lossy(&wb_out.stderr).trim()
            );
        }
        (
            bundle_dir.join("libimg_wasm_bg.wasm"),
            bundle_dir.join("libimg_wasm.js"),
            "rustc+wasm-bindgen",
            if simd128 {
                "profile=wasm-release (opt-level=z,lto=true,+simd128)"
            } else {
                "profile=wasm-release (opt-level=z,lto=true)"
            },
        )
    } else {
        let dst = bundle_dir.join("libimg_wasm.wasm");
        fs::copy(&raw_wasm, &dst)?;
        (
            dst,
            bundle_dir.join("libimg_wasm.js"),
            "rustc",
            if simd128 {
                "profile=wasm-release (opt-level=z,lto=true,+simd128)"
            } else {
                "profile=wasm-release (opt-level=z,lto=true)"
            },
        )
    };

    let artifact_spec = inspect_wasm_artifact(
        &wasm_path,
        profile,
        shared_memory,
        2048,
        toolchain,
        opt_flags,
    )?;

    let built = BuiltWasmBundle {
        profile,
        simd128,
        bundle_dir,
        wasm_path,
        js_path,
        artifact_spec,
    };

    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, built.clone());
    }
    Ok(built)
}

#[derive(Debug, Deserialize)]
struct ChromeBenchPayload {
    ok: bool,
    error: Option<String>,
    rejected: Option<bool>,
    trapped: Option<bool>,
    fetch_compile_ms: Option<f64>,
    instantiate_ms: Option<f64>,
    first_op_ms: Option<f64>,
    samples_ns: Option<Vec<u64>>,
    js_bridge_copy_bytes: Option<u64>,
    wasm_memory_bytes: Option<u64>,
    width: Option<u32>,
    height: Option<u32>,
    rgba_hex: Option<String>,
    abort_ns: Option<u64>,
}

struct ChromeChildGuard(Option<Child>);

impl Drop for ChromeChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

struct ServerThreadGuard {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl Drop for ServerThreadGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn serve_wasm_harness_once(
    bundle: &BuiltWasmBundle,
    input_bytes: &[u8],
    html_page: String,
    chrome_exe: &Path,
    timeout: Duration,
) -> Result<ChromeBenchPayload> {
    if !bundle.js_path.is_file() || !bundle.wasm_path.is_file() {
        bail!(
            "WASM bundle incomplete in {} (need libimg_wasm.js and wasm binary)",
            bundle.bundle_dir.display()
        );
    }
    let js_bytes = fs::read(&bundle.js_path)?;
    let wasm_bytes = fs::read(&bundle.wasm_path)?;
    let html_bytes = html_page.into_bytes();
    let input_vec = input_bytes.to_vec();
    let user_data_dir = TempDir::new().context("creating temporary Chrome user-data-dir")?;

    let server = Server::http("127.0.0.1:0")
        .map_err(|e| anyhow::anyhow!("binding WASM harness tiny_http server: {e}"))?;
    let addr = server
        .server_addr()
        .to_ip()
        .context("tiny_http server missing IP socket address")?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let (tx, rx) = mpsc::channel::<Vec<u8>>();

    let srv_handle = thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            match server.recv_timeout(Duration::from_millis(25)) {
                Ok(Some(mut req)) => {
                    let path = req.url().split('?').next().unwrap_or("/").to_string();
                    if *req.method() == Method::Post && path == "/result" {
                        let mut body = Vec::new();
                        let _ = req
                            .as_reader()
                            .take(64 * 1024 * 1024)
                            .read_to_end(&mut body);
                        let resp =
                            Response::from_data(b"ok".to_vec()).with_status_code(StatusCode(200));
                        let _ = req.respond(resp);
                        let _ = tx.send(body);
                        break;
                    }
                    let (status, mime, body): (u16, &str, Vec<u8>) = match path.as_str() {
                        "/" | "/bench.html" => {
                            (200, "text/html; charset=utf-8", html_bytes.clone())
                        }
                        "/libimg_wasm.js" => (
                            200,
                            "application/javascript; charset=utf-8",
                            js_bytes.clone(),
                        ),
                        "/libimg_wasm_bg.wasm" => (200, "application/wasm", wasm_bytes.clone()),
                        "/input.bin" => (200, "application/octet-stream", input_vec.clone()),
                        _ => (404, "text/plain; charset=utf-8", b"not found".to_vec()),
                    };
                    let mut resp = Response::from_data(body).with_status_code(StatusCode(status));
                    if let Ok(hdr) = Header::from_bytes(&b"Content-Type"[..], mime.as_bytes()) {
                        resp = resp.with_header(hdr);
                    }
                    if let Ok(hdr) = Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]) {
                        resp = resp.with_header(hdr);
                    }
                    if let Ok(hdr) =
                        Header::from_bytes(&b"Cross-Origin-Opener-Policy"[..], &b"same-origin"[..])
                    {
                        resp = resp.with_header(hdr);
                    }
                    if let Ok(hdr) = Header::from_bytes(
                        &b"Cross-Origin-Embedder-Policy"[..],
                        &b"require-corp"[..],
                    ) {
                        resp = resp.with_header(hdr);
                    }
                    let _ = req.respond(resp);
                }
                Ok(None) => {}
                Err(_) => break,
            }
        }
    });
    let _srv_guard = ServerThreadGuard {
        stop: Arc::clone(&stop),
        handle: Some(srv_handle),
    };

    let url = format!("http://127.0.0.1:{}/bench.html", addr.port());
    let child = Command::new(chrome_exe)
        .args([
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            &format!("--user-data-dir={}", user_data_dir.path().display()),
            &url,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("launching headless Chrome at {}", chrome_exe.display()))?;
    let _chrome_guard = ChromeChildGuard(Some(child));

    let wait_budget = timeout.clamp(Duration::from_secs(2), Duration::from_secs(30));
    let raw_bytes = rx.recv_timeout(wait_budget).with_context(|| {
        format!(
            "headless Chrome WASM harness timed out after {}ms waiting for POST /result",
            wait_budget.as_millis()
        )
    })?;

    serde_json::from_slice(&raw_bytes).with_context(|| {
        let preview = String::from_utf8_lossy(&raw_bytes);
        let snippet: String = preview.chars().take(240).collect();
        format!("parsing headless Chrome WASM JSON payload (raw={snippet:?})")
    })
}

pub struct ChromeWasmBenchReq<'a> {
    pub bundle: &'a BuiltWasmBundle,
    pub input_bytes: &'a [u8],
    pub expected_channels: u32,
    pub format_hint: Option<&'a str>,
    pub budget_json: Option<&'a str>,
    pub warmup_iters: u32,
    pub timed_runs: u32,
    pub produce_oracle_output: bool,
    pub timeout: Duration,
}

/// Execute `libimg-wasm` inside real Chromium/V8 WebAssembly (`WebAssembly.compile` +
/// `instantiate` + `WasmEngine.decode_to_rgba8`) over an in-process localhost server.
pub fn run_headless_chrome_wasm_bench(
    req: ChromeWasmBenchReq<'_>,
) -> Result<Option<(WasmRunOutput, Option<OracleImage>, String)>> {
    let Some((chrome_exe, chrome_ver)) = find_headless_chrome() else {
        return Ok(None);
    };

    let format_hint_js = serde_json::to_string(&req.format_hint)?;
    let budget_json_js = serde_json::to_string(&req.budget_json)?;
    let warmup = req.warmup_iters.max(1);
    let runs = req.timed_runs.max(1);
    let emit_b64 = if req.produce_oracle_output {
        "true"
    } else {
        "false"
    };

    let html = format!(
        r#"<!doctype html><html><body><script type="module">
const HEX = Array.from({{ length: 256 }}, (_, i) => i.toString(16).padStart(2, '0'));
function toHex(u8) {{
  const out = new Array(u8.length);
  for (let i = 0; i < u8.length; i++) out[i] = HEX[u8[i]];
  return out.join('');
}}
let payload;
try {{
  const t0 = performance.now();
  const [mod, wasmResp, inResp] = await Promise.all([
    import('./libimg_wasm.js'),
    fetch('./libimg_wasm_bg.wasm'),
    fetch('./input.bin'),
  ]);
  const wasmBytes = await wasmResp.arrayBuffer();
  const compiled = await WebAssembly.compile(wasmBytes);
  const tCompiled = performance.now();
  const wasmMod = await mod.default({{ module_or_path: compiled }});
  const tInst = performance.now();
  const inputBytes = new Uint8Array(await inResp.arrayBuffer());
  const engine = new mod.WasmEngine({budget_json_js});
  const fmtHint = {format_hint_js};
  let firstOpMs = 0;
  let lastDecoded = null;
  for (let i = 0; i < {warmup}; i++) {{
    const op0 = performance.now();
    const probe = engine.probe_bytes(inputBytes);
    probe.free();
    if (lastDecoded) lastDecoded.free();
    lastDecoded = engine.decode_to_rgba8(inputBytes, fmtHint);
    if (i === 0) firstOpMs = performance.now() - op0;
  }}
  const inner = firstOpMs < 2.0 ? 64 : 1;
  const samplesNs = [];
  for (let i = 0; i < {runs}; i++) {{
    const s0 = performance.now();
    for (let k = 0; k < inner; k++) {{
      if (lastDecoded) lastDecoded.free();
      lastDecoded = engine.decode_to_rgba8(inputBytes, fmtHint);
    }}
    const dtMs = Math.max(0.001, (performance.now() - s0) / inner);
    samplesNs.push(Math.max(1, Math.round(dtMs * 1e6)));
  }}
  const rgba = lastDecoded.rgba;
  const w = lastDecoded.width;
  const h = lastDecoded.height;
  const rgbaHex = {emit_b64} ? toHex(rgba) : null;
  lastDecoded.free();
  engine.free();
  payload = {{
    ok: true,
    fetch_compile_ms: Math.max(0.01, tCompiled - t0),
    instantiate_ms: Math.max(0.01, tInst - tCompiled),
    first_op_ms: Math.max(0.01, firstOpMs),
    samples_ns: samplesNs,
    js_bridge_copy_bytes: inputBytes.length + rgba.length,
    wasm_memory_bytes: wasmMod.memory.buffer.byteLength,
    width: w,
    height: h,
    rgba_hex: rgbaHex,
  }};
}} catch (e) {{
  payload = {{ ok: false, error: String(e) }};
}}
await fetch('/result', {{ method: 'POST', body: JSON.stringify(payload) }});
</script></body></html>"#
    );

    let payload =
        serve_wasm_harness_once(req.bundle, req.input_bytes, html, &chrome_exe, req.timeout)?;
    if !payload.ok {
        bail!(
            "headless Chrome WASM workload failed: {}",
            payload
                .error
                .unwrap_or_else(|| "unknown JS error".to_string())
        );
    }

    let samples_ns = payload
        .samples_ns
        .filter(|s| !s.is_empty())
        .context("headless Chrome WASM payload missing samples_ns")?;
    let wasm_timing = WasmTimingMetrics {
        fetch_compile_ms: payload
            .fetch_compile_ms
            .context("headless Chrome WASM payload missing fetch_compile_ms")?,
        instantiate_ms: payload
            .instantiate_ms
            .context("headless Chrome WASM payload missing instantiate_ms")?,
        first_op_ms: payload
            .first_op_ms
            .context("headless Chrome WASM payload missing first_op_ms")?,
        js_bridge_copy_bytes: payload
            .js_bridge_copy_bytes
            .context("headless Chrome WASM payload missing js_bridge_copy_bytes")?,
    };
    let vm_hwm_bytes = payload
        .wasm_memory_bytes
        .context("headless Chrome WASM payload missing wasm_memory_bytes")?;

    let oracle_img = if req.produce_oracle_output {
        let w = payload.width.context("missing decoded width")?;
        let h = payload.height.context("missing decoded height")?;
        let hex_str = payload.rgba_hex.context("missing rgba_hex")?;
        let rgba = hex::decode(&hex_str).context("decoding rgba_hex from headless Chrome")?;
        if req.expected_channels == 3 {
            let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
            for px in rgba.as_chunks::<4>().0 {
                rgb.extend_from_slice(&px[..3]);
            }
            Some(OracleImage::from_u8(w, h, 3, rgb)?)
        } else {
            Some(OracleImage::from_u8(w, h, 4, rgba)?)
        }
    } else {
        None
    };

    Ok(Some((
        WasmRunOutput {
            wasm_timing,
            samples_ns,
            vm_hwm_bytes,
            simd128: req.bundle.simd128,
        },
        oracle_img,
        chrome_ver,
    )))
}

pub struct ChromeWasmBombVerdict {
    pub rejected: bool,
    pub trapped: bool,
    pub abort_ns: u64,
    pub mem_delta_bytes: u64,
    pub reason: String,
}

/// Execute an adversarial bomb against `libimg-wasm` inside headless Chromium V8,
/// verifying deterministic structured error rejection without trapping or hanging.
pub fn run_headless_chrome_wasm_bomb(
    bundle: &BuiltWasmBundle,
    input_bytes: &[u8],
    budget_json: Option<&str>,
    timeout: Duration,
) -> Result<Option<ChromeWasmBombVerdict>> {
    let Some((chrome_exe, _)) = find_headless_chrome() else {
        return Ok(None);
    };
    let budget_json_js = serde_json::to_string(&budget_json)?;
    let html = format!(
        r#"<!doctype html><html><body><script type="module">
let payload;
try {{
  const [mod, wasmResp, inResp] = await Promise.all([
    import('./libimg_wasm.js'),
    fetch('./libimg_wasm_bg.wasm'),
    fetch('./input.bin'),
  ]);
  const compiled = await WebAssembly.compile(await wasmResp.arrayBuffer());
  const wasmMod = await mod.default({{ module_or_path: compiled }});
  const inputBytes = new Uint8Array(await inResp.arrayBuffer());
  const engine = new mod.WasmEngine({budget_json_js});
  const memBefore = wasmMod.memory.buffer.byteLength;
  const t0 = performance.now();
  let rejected = false;
  let trapped = false;
  let msg = '';
  try {{
    const probe = engine.probe_bytes(inputBytes);
    probe.free();
    const dec = engine.decode_to_rgba8(inputBytes, null);
    dec.free();
  }} catch (err) {{
    rejected = true;
    trapped = err instanceof WebAssembly.RuntimeError;
    msg = String(err);
  }}
  const dtNs = Math.max(1, Math.round((performance.now() - t0) * 1e6));
  const memDelta = Math.max(0, wasmMod.memory.buffer.byteLength - memBefore);
  if (!trapped) engine.free();
  payload = {{
    ok: true,
    rejected,
    trapped,
    error: rejected ? msg : 'accepted',
    abort_ns: dtNs,
    wasm_memory_bytes: memDelta,
  }};
}} catch (e) {{
  payload = {{
    ok: false,
    rejected: false,
    trapped: e instanceof WebAssembly.RuntimeError,
    error: String(e),
  }};
}}
await fetch('/result', {{ method: 'POST', body: JSON.stringify(payload) }});
</script></body></html>"#
    );

    let payload = serve_wasm_harness_once(bundle, input_bytes, html, &chrome_exe, timeout)?;
    if !payload.ok {
        return Ok(Some(ChromeWasmBombVerdict {
            rejected: false,
            trapped: payload.trapped.unwrap_or(false),
            abort_ns: 0,
            mem_delta_bytes: 0,
            reason: payload
                .error
                .unwrap_or_else(|| "JS harness error".to_string()),
        }));
    }
    let trapped = payload.trapped.unwrap_or(false);
    let rejected = payload.rejected.unwrap_or(false) && !trapped;
    Ok(Some(ChromeWasmBombVerdict {
        rejected,
        trapped,
        abort_ns: payload
            .abort_ns
            .context("headless Chrome WASM bomb payload missing abort_ns")?,
        mem_delta_bytes: payload
            .wasm_memory_bytes
            .context("headless Chrome WASM bomb payload missing wasm_memory_bytes")?,
        reason: payload.error.unwrap_or_default(),
    }))
}

/// Canonical `wasm_simd128` SOTA kernel table: `(input_id, inner_iters)`.
///
/// Indices `0..11` preserve the 11 historical M20–M24 `input_id`s verbatim;
/// indices `11..21` add the 10 M25 AV1 encode & animated-sequence
/// `wasm32::simd128` kernels; indices `21..28` add the 7 M26 grading,
/// blending, masking, and spatial `wasm32::simd128` kernels. Order must match
/// `assets/wasm_simd128_harness.rs`.
pub const WASM_SIMD128_KERNELS: [(&str, u32); 28] = [
    ("bayer_amaze_hv_row_f32", 400),
    ("bayer_amaze_var_row_f32", 1_000),
    ("bayer_rcd_green_row_f32", 400),
    ("bayer_rcd_vh_dir_row_f32", 400),
    ("crx_clamp_i32_to_u16", 3_000),
    ("crx_dequant_qp_row_i32", 2_000),
    ("crx_dequant_row_i32", 3_000),
    ("crx_inv53_h_i32", 2_000),
    ("crx_inv53_v_even_i32", 3_000),
    ("crx_inv53_v_odd_i32", 3_000),
    ("rw2_unpack_lsb14_9_u16", 1_500),
    ("av1_quantize_block", 4_000),
    ("av1_sad_u16", 15_000),
    ("av1_satd_u16", 4_000),
    ("av1_sse_i32", 3_000),
    ("av1_rgb8_to_yuv444_row", 600),
    ("av1_rgb8_to_yuv420_pair", 400),
    ("rgba_blend_over_u8", 800),
    ("rgba_diff_bounds_u8", 4_000),
    ("rgba_to_rgb_copy", 4_000),
    ("gif_composite_indexed_row", 3_000),
    ("cube_lut_3d_tetra_rgba_f32", 150),
    ("pointwise_grade_rgba_f32", 50),
    ("blend_mode_rgba_f32", 200),
    ("mask_eval_f32", 150),
    ("convolve_sym_h_rgba_f32", 200),
    ("convolve_sym_v_rgba_f32", 200),
    ("median3x3_row_rgba_f32", 200),
];

const WASM_SIMD128_HARNESS_SRC: &str = include_str!("../assets/wasm_simd128_harness.rs");

/// Per-kernel V8 `wasm32::simd128` parity and timing measurement.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct WasmSimd128KernelReport {
    pub input_id: String,
    pub cases_passed: u32,
    pub scalar_mismatches: u64,
    pub simd_mismatches: u64,
    pub checksum_match: bool,
    pub nosimd_ns: Vec<u64>,
    pub same_mod_scalar_ns: Vec<u64>,
    pub simd_ns: Vec<u64>,
}

/// Full Headless Chrome V8 `wasm_simd128` report for one `rustc` toolchain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmSimd128Report {
    pub rustc_version: String,
    pub chrome_version: String,
    pub kernels: Vec<WasmSimd128KernelReport>,
}

#[derive(Deserialize)]
struct WasmSimd128Payload {
    error: Option<String>,
    scalar_is_simd128: Option<u32>,
    simd_is_simd128: Option<u32>,
    kernels: Option<Vec<WasmSimd128KernelReport>>,
}

fn compile_wasm_simd128_module(
    rustc: &str,
    simd_lib_rs: &Path,
    harness_rs: &Path,
    dir: &Path,
    tag: &str,
    enable_simd128: bool,
) -> Result<Vec<u8>> {
    let sub = dir.join(tag);
    fs::create_dir_all(&sub)?;
    let rlib = sub.join("liblibimg_simd.rlib");
    let hrlib = sub.join("libwasm_simd128_harness.rlib");
    let entry_rs = sub.join("entry.rs");
    let wasm = sub.join("harness.wasm");
    let simd_flag = simd128_target_feature_flag(enable_simd128);
    let mut cmd = Command::new(rustc);
    cmd.args([
        "--edition",
        "2024",
        "--crate-name",
        "libimg_simd",
        "--crate-type",
        "rlib",
        "--target",
        "wasm32-unknown-unknown",
        "-C",
        "opt-level=3",
        "-C",
        "panic=abort",
        "-C",
        simd_flag,
    ]);
    let out = cmd
        .arg(simd_lib_rs)
        .arg("-o")
        .arg(&rlib)
        .output()
        .with_context(|| format!("invoking {rustc} to build libimg_simd ({tag})"))?;
    if !out.status.success() {
        bail!(
            "compiling libimg_simd ({tag}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let mut hcmd = Command::new(rustc);
    hcmd.args([
        "--edition",
        "2024",
        "--crate-name",
        "wasm_simd128_harness",
        "--crate-type",
        "rlib",
        "--target",
        "wasm32-unknown-unknown",
        "-C",
        "opt-level=3",
        "-C",
        "panic=abort",
        "--extern",
    ]);
    hcmd.arg(format!("libimg_simd={}", rlib.display()));
    hcmd.args(["-C", simd_flag]);
    let hout = hcmd
        .arg(harness_rs)
        .arg("-o")
        .arg(&hrlib)
        .output()
        .with_context(|| format!("invoking {rustc} to build wasm_simd128 harness ({tag})"))?;
    if !hout.status.success() {
        bail!(
            "compiling wasm_simd128 harness ({tag}) failed: {}",
            String::from_utf8_lossy(&hout.stderr)
        );
    }

    // Link via a minimal `#![forbid(unsafe_code)]` cdylib wrapper using
    // `--export-all` so zero `#[no_mangle]` / `unsafe` attributes are needed.
    fs::write(
        &entry_rs,
        "#![forbid(unsafe_code)]\n\
         #[used] static K0: extern \"C\" fn() -> u32 = wasm_simd128_harness::libimg_v8_is_simd128;\n\
         #[used] static K1: extern \"C\" fn(u32) -> u64 = wasm_simd128_harness::libimg_v8_verify;\n\
         #[used] static K2: extern \"C\" fn(u32, u32, u32) -> u32 = wasm_simd128_harness::libimg_v8_bench;\n",
    )?;
    let mut lcmd = Command::new(rustc);
    lcmd.args([
        "--edition",
        "2024",
        "--crate-name",
        "wasm_simd128_entry",
        "--crate-type",
        "cdylib",
        "--target",
        "wasm32-unknown-unknown",
        "-C",
        "opt-level=3",
        "-C",
        "panic=abort",
        "-C",
        "link-arg=--export-all",
        "-L",
    ]);
    lcmd.arg(format!("dependency={}", sub.display()));
    lcmd.arg("--extern");
    lcmd.arg(format!("wasm_simd128_harness={}", hrlib.display()));
    lcmd.args(["-C", simd_flag]);
    let lout = lcmd
        .arg(&entry_rs)
        .arg("-o")
        .arg(&wasm)
        .output()
        .with_context(|| format!("invoking {rustc} to link wasm_simd128 harness ({tag})"))?;
    if !lout.status.success() {
        bail!(
            "linking wasm_simd128 harness ({tag}) failed: {}",
            String::from_utf8_lossy(&lout.stderr)
        );
    }
    fs::read(&wasm).with_context(|| format!("reading {}", wasm.display()))
}

const fn simd128_target_feature_flag(enable_simd128: bool) -> &'static str {
    if enable_simd128 {
        "target-feature=+simd128"
    } else {
        "target-feature=-simd128"
    }
}

/// Compile `libimg-simd` for `wasm32-unknown-unknown` both with
/// `-C target-feature=-simd128` and with `-C target-feature=+simd128` using
/// `RUSTC` (default `rustc`, honoring
/// `RUSTUP_TOOLCHAIN`) and measure bit-exact parity + interleaved TurboFan
/// (`--js-flags=--no-liftoff`) timings in Headless Chrome for all
/// [`WASM_SIMD128_KERNELS`].
pub fn run_headless_chrome_wasm_simd128(
    warmup: u32,
    runs: u32,
    timeout: Duration,
) -> Result<WasmSimd128Report> {
    let (chrome_exe, chrome_version) = find_headless_chrome()
        .context("headless Chrome/Chromium not found for wasm_simd128 benchmark")?;
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let ver_out = Command::new(&rustc)
        .arg("--version")
        .output()
        .with_context(|| format!("querying {rustc} --version"))?;
    if !ver_out.status.success() {
        bail!("{rustc} --version failed with status {}", ver_out.status);
    }
    let ver_line = String::from_utf8_lossy(&ver_out.stdout);
    let rustc_version = ver_line
        .split_whitespace()
        .nth(1)
        .context("unexpected rustc --version output")?
        .to_string();

    let cwd_candidate = PathBuf::from("crates/libimg-simd/src/lib.rs");
    let manifest_candidate =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../libimg-simd/src/lib.rs");
    let simd_lib_rs = if cwd_candidate.is_file() {
        cwd_candidate
    } else if manifest_candidate.is_file() {
        manifest_candidate
    } else {
        bail!("cannot locate crates/libimg-simd/src/lib.rs");
    };

    let work = TempDir::new().context("creating temporary wasm_simd128 build dir")?;
    let harness_rs = work.path().join("harness.rs");
    fs::write(&harness_rs, WASM_SIMD128_HARNESS_SRC)?;
    let scalar_wasm = compile_wasm_simd128_module(
        &rustc,
        &simd_lib_rs,
        &harness_rs,
        work.path(),
        "scalar",
        false,
    )?;
    let simd_wasm =
        compile_wasm_simd128_module(&rustc, &simd_lib_rs, &harness_rs, work.path(), "simd", true)?;

    let specs_json = serde_json::to_string(&WASM_SIMD128_KERNELS)?;
    let runs = runs.max(1);
    let html = format!(
        r#"<!doctype html><meta charset="utf-8"><script>
(async () => {{
  const post = async (obj) => {{
    await fetch('/result', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(obj) }});
  }};
  try {{
    const specs = {specs_json};
    const warmup = {warmup};
    const runs = {runs};
    const [sb, vb] = await Promise.all([
      fetch('/scalar.wasm').then(r => r.arrayBuffer()),
      fetch('/simd.wasm').then(r => r.arrayBuffer()),
    ]);
    const [sm, vm] = await Promise.all([
      WebAssembly.instantiate(sb, {{}}),
      WebAssembly.instantiate(vb, {{}}),
    ]);
    const bind = (exp) => {{
      const pick = (needle) => {{
        const seg = needle.length + needle;
        const legacyRe = new RegExp(seg + '17h[0-9a-f]{{16}}E$');
        const v0ClosureRe = /^_R(N[a-zA-Z])*NC/;
        const hits = Object.entries(exp).filter(([k, v]) => {{
          if (typeof v !== 'function') return false;
          if (k === needle) return true;
          if (k.startsWith('_R')) return !v0ClosureRe.test(k) && k.endsWith(seg);
          if (k.startsWith('_ZN')) return !k.includes('closure') && legacyRe.test(k);
          return false;
        }});
        if (hits.length === 0) throw new Error('missing export ' + needle);
        if (hits.length !== 1) {{
          throw new Error('ambiguous export ' + needle + ': ' + hits.map(([k]) => k).join(', '));
        }}
        return hits[0][1];
      }};
      return {{
        is_simd128: pick('libimg_v8_is_simd128'),
        verify: pick('libimg_v8_verify'),
        bench: pick('libimg_v8_bench'),
      }};
    }};
    const se = bind(sm.instance.exports);
    const ve = bind(vm.instance.exports);
    const kernels = [];
    const timeOnce = (fn, id, sc, it) => {{
      const t0 = performance.now();
      fn(id, sc, it);
      const t1 = performance.now();
      return Math.max(1, Math.round((t1 - t0) * 1e6));
    }};
    for (let id = 0; id < specs.length; id++) {{
      const [name, iters] = specs[id];
      const sv = BigInt.asUintN(64, se.verify(id));
      const vv = BigInt.asUintN(64, ve.verify(id));
      const scCases = Number(sv >> 32n);
      const scBad = Number(sv & 0xffffffffn);
      const vCases = Number(vv >> 32n);
      const vBad = Number(vv & 0xffffffffn);
      const c0 = se.bench(id, 0, 1) >>> 0;
      const c1 = ve.bench(id, 1, 1) >>> 0;
      const c2 = ve.bench(id, 0, 1) >>> 0;
      for (let w = 0; w < warmup; w++) {{
        se.bench(id, 0, Math.max(1, iters >> 2));
        ve.bench(id, 1, Math.max(1, iters >> 2));
        ve.bench(id, 0, Math.max(1, iters >> 2));
      }}
      const nosimd_ns = [];
      const same_mod_scalar_ns = [];
      const simd_ns = [];
      for (let r = 0; r < runs; r++) {{
        if ((r & 1) === 0) {{
          nosimd_ns.push(timeOnce(se.bench, id, 0, iters));
          same_mod_scalar_ns.push(timeOnce(ve.bench, id, 1, iters));
          simd_ns.push(timeOnce(ve.bench, id, 0, iters));
        }} else {{
          simd_ns.push(timeOnce(ve.bench, id, 0, iters));
          same_mod_scalar_ns.push(timeOnce(ve.bench, id, 1, iters));
          nosimd_ns.push(timeOnce(se.bench, id, 0, iters));
        }}
      }}
      kernels.push({{
        input_id: name,
        cases_passed: Math.min(scCases, vCases) - Math.min(Math.min(scCases, vCases), vBad),
        scalar_mismatches: scBad,
        simd_mismatches: vBad,
        checksum_match: scCases === vCases && c0 === c1 && c0 === c2,
        nosimd_ns,
        same_mod_scalar_ns,
        simd_ns,
      }});
    }}
    await post({{ scalar_is_simd128: se.is_simd128(), simd_is_simd128: ve.is_simd128(), kernels }});
  }} catch (e) {{
    await post({{ error: String(e && e.stack ? e.stack : e) }});
  }}
}})();
</script>"#
    );
    let html_bytes = html.into_bytes();
    let user_data_dir = TempDir::new().context("creating temporary Chrome user-data-dir")?;
    let server = Server::http("127.0.0.1:0")
        .map_err(|e| anyhow::anyhow!("binding wasm_simd128 tiny_http server: {e}"))?;
    let addr = server
        .server_addr()
        .to_ip()
        .context("tiny_http server missing IP socket address")?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let srv_handle = thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            match server.recv_timeout(Duration::from_millis(25)) {
                Ok(Some(mut req)) => {
                    let path = req.url().split('?').next().unwrap_or("/").to_string();
                    if *req.method() == Method::Post && path == "/result" {
                        let mut body = Vec::new();
                        let _ = req.as_reader().take(4 * 1024 * 1024).read_to_end(&mut body);
                        let _ = req.respond(
                            Response::from_data(b"ok".to_vec()).with_status_code(StatusCode(200)),
                        );
                        let _ = tx.send(body);
                        break;
                    }
                    let (status, mime, body): (u16, &str, Vec<u8>) = match path.as_str() {
                        "/" | "/bench.html" => {
                            (200, "text/html; charset=utf-8", html_bytes.clone())
                        }
                        "/scalar.wasm" => (200, "application/wasm", scalar_wasm.clone()),
                        "/simd.wasm" => (200, "application/wasm", simd_wasm.clone()),
                        _ => (404, "text/plain; charset=utf-8", b"not found".to_vec()),
                    };
                    let mut resp = Response::from_data(body).with_status_code(StatusCode(status));
                    for (k, v) in [
                        ("Content-Type", mime),
                        ("Cache-Control", "no-store"),
                        ("Cross-Origin-Opener-Policy", "same-origin"),
                        ("Cross-Origin-Embedder-Policy", "require-corp"),
                    ] {
                        if let Ok(hdr) = Header::from_bytes(k.as_bytes(), v.as_bytes()) {
                            resp = resp.with_header(hdr);
                        }
                    }
                    let _ = req.respond(resp);
                }
                Ok(None) => {}
                Err(_) => break,
            }
        }
    });
    let _srv_guard = ServerThreadGuard {
        stop: Arc::clone(&stop),
        handle: Some(srv_handle),
    };
    let url = format!("http://127.0.0.1:{}/bench.html", addr.port());
    let child = Command::new(&chrome_exe)
        .args([
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--js-flags=--no-liftoff",
            &format!("--user-data-dir={}", user_data_dir.path().display()),
            &url,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("launching headless Chrome at {}", chrome_exe.display()))?;
    let _chrome_guard = ChromeChildGuard(Some(child));

    let wait_budget = timeout.clamp(Duration::from_secs(5), Duration::from_secs(300));
    let raw = rx.recv_timeout(wait_budget).with_context(|| {
        format!(
            "headless Chrome wasm_simd128 harness timed out after {}s",
            wait_budget.as_secs()
        )
    })?;
    let payload: WasmSimd128Payload =
        serde_json::from_slice(&raw).context("parsing wasm_simd128 Chrome JSON payload")?;
    if let Some(err) = payload.error {
        bail!("wasm_simd128 V8 harness error: {err}");
    }
    if payload.scalar_is_simd128 != Some(0) || payload.simd_is_simd128 != Some(1) {
        bail!(
            "unexpected active_isa flags: scalar={:?}, simd={:?}",
            payload.scalar_is_simd128,
            payload.simd_is_simd128
        );
    }
    let kernels = payload
        .kernels
        .context("wasm_simd128 payload missing kernels")?;
    if kernels.len() != WASM_SIMD128_KERNELS.len() {
        bail!(
            "expected {} wasm_simd128 kernels, got {}",
            WASM_SIMD128_KERNELS.len(),
            kernels.len()
        );
    }
    Ok(WasmSimd128Report {
        rustc_version,
        chrome_version,
        kernels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_artifact_inspection_computes_raw_gzip_brotli_sizes() {
        // Minimal valid WASM module: magic + version 1 + empty custom section
        let wasm = b"\0asm\x01\x00\x00\x00\x00\x0a\x04testhello!";
        let spec = inspect_wasm_bytes(
            wasm,
            WasmFeaturesProfile::Minimal,
            false,
            256,
            "rustc+wasm-opt",
            "-O3 --enable-simd",
        )
        .unwrap();
        assert_eq!(spec.raw_bytes, wasm.len() as u64);
        assert!(spec.gzip_bytes > 0);
        assert!(spec.brotli_bytes > 0);
        assert_eq!(spec.features_profile, WasmFeaturesProfile::Minimal);
    }

    #[test]
    fn rejects_invalid_wasm_magic() {
        assert!(
            inspect_wasm_bytes(
                b"not_wasm",
                WasmFeaturesProfile::WebDefault,
                false,
                64,
                "t",
                ""
            )
            .is_err()
        );
    }

    #[test]
    fn simd128_target_feature_flag_is_explicit_both_ways() {
        assert_eq!(simd128_target_feature_flag(true), "target-feature=+simd128");
        assert_eq!(
            simd128_target_feature_flag(false),
            "target-feature=-simd128"
        );
    }
}
