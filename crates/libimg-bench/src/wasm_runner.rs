use crate::doctor::find_in_path;
use crate::memory::run_subprocess_with_memory_probe;
use anyhow::{Context, Result, bail};
use brotli::CompressorWriter;
use flate2::Compression;
use flate2::write::GzEncoder;
use libimg_bench_schema::{WasmArtifactSpec, WasmFeaturesProfile, WasmTimingMetrics};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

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
        let mut br = CompressorWriter::new(&mut br_vec, 4096, 11, 22);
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
}
