//! Unified M20 SOTA comparative benchmark engine (`libimg-bench sota`).
//!
//! Runs `libimg` (safe, SIMD, multi-threaded, and optional 2D-tiled `wgpu`),
//! in-process `image-rs` baselines, and optional black-box `djxl`/`cjxl` CLI
//! baselines across Classic Codecs (including QOI), Native Modular JXL, the
//! 14-vendor 37-RAW CC0 matrix, Color Science Quality+Speed, 2D-tiled 50+ MP
//! `wgpu` SmartRAW, and pure-image Burst HDR RAW merge, emitting validated
//! [`BenchRecord`] JSONL (`HostEnv`, `Run`, `SotaResult`) for atomic ingestion
//! into `data/benchmarks.sqlite`. Zero external C-FFI dependencies and zero
//! fabricated rows.

use crate::doctor::{
    CalibrationMode, DoctorOptions, find_in_path, run_doctor, target_capabilities_to_spec,
};
use crate::ingest::{BenchRecord, ingest_paths};
use crate::oracles::{ciede2000, srgb_to_lab};
use crate::procure::{CorpusAssetEntry, CorpusManifest};
use crate::stats::{median_sorted_u64, read_process_cpu_time_ns};
use anyhow::{Context, Result, bail};
use chrono::Utc;
#[cfg(feature = "wgpu")]
use libimg::raw::HotPixelParams;
use libimg::raw::{
    DefringeParams, DemosaicAlgorithm, DevelopParams, DngCameraProfile, DngMetadata,
    DngWriteOptions, HighlightRecoveryMode, HighlightRecoveryParams, HsvLut, HsvLutEncoding,
    ProfileToneCurve, RawMosaicBuffer, RawToneMap, XTransPattern, defringe_rgba_f32,
    demosaic_bayer_with_simd, demosaic_xtrans_with_bands, develop_raw_pixels_with_simd, encode_dng,
    recover_highlights_rgba_f32_with_budget,
};
use libimg::{
    BitDepth, BurstFrame, BurstMergeOptions, CfaPattern, CodecFormat, DecodedImage, ImgContext,
    RayonExecutor, ResourceBudget, SliceSource, TileExecutor, ToneMapRolloffCurve,
    ToneMapRolloffParams, merge_raw_burst,
};
use libimg_bench_schema::{
    CorpusSlice, GpuDeviceSpec, HostEnvSpec, RunMetadata, SCHEMA_VERSION_V1, SotaCategory,
    SotaMethodology, SotaParityStatus, SotaResultSpec, TargetCapabilitiesSpec, UnsafeTier,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

pub const SOTA_SUITE_SCHEMA_VERSION: &str = "libimg.bench.sota_suite.v1";
const LIBIMG_VERSION: &str = env!("CARGO_PKG_VERSION");
const IMAGE_RS_VERSION: &str = "0.25.10";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SotaProtocol {
    pub codec_warmup: u32,
    pub codec_runs: u32,
    pub codec_min_sample_ms: u64,
    pub jxl_warmup: u32,
    pub jxl_runs: u32,
    pub raw_warmup: u32,
    pub raw_runs: u32,
    pub raw_min_sample_ms: u64,
    pub color_warmup: u32,
    pub color_runs: u32,
    pub wgpu_warmup: u32,
    pub wgpu_runs: u32,
    pub burst_warmup: u32,
    pub burst_runs: u32,
    pub mt_threads: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SotaCodecsConfig {
    pub assets: Vec<String>,
    #[serde(default)]
    pub qoi_from_assets: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SotaRawConfig {
    pub assets: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SotaSuiteConfig {
    pub schema_version: String,
    pub suite_id: String,
    pub manifest: PathBuf,
    pub corpus_slice: CorpusSlice,
    pub protocol: SotaProtocol,
    pub codecs: SotaCodecsConfig,
    pub raw: SotaRawConfig,
}

impl SotaSuiteConfig {
    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let cfg: Self = toml::from_str(raw).context("parsing SOTA suite TOML")?;
        if cfg.schema_version != SOTA_SUITE_SCHEMA_VERSION {
            bail!(
                "unsupported SOTA suite schema_version '{}', expected '{}'",
                cfg.schema_version,
                SOTA_SUITE_SCHEMA_VERSION
            );
        }
        if cfg.protocol.mt_threads == 0 {
            bail!("protocol.mt_threads must be >= 1");
        }
        Ok(cfg)
    }
}

/// Schema version emitted by `libimg-bench sota --caps-out`.
pub const SOTA_CAPS_SCHEMA_VERSION: &str = "libimg.bench.target_capabilities.v1";

/// Preferred `wgpu` backend selection for `libimg-bench sota`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SotaGpuBackend {
    /// Prefer Apple Metal (hardware, no software fallback) on macOS, falling
    /// back to `Primary` if unavailable; use `Primary` on all other platforms.
    #[default]
    Auto,
    Primary,
    Metal,
    Vulkan,
}

impl SotaGpuBackend {
    pub fn from_id(id: &str) -> Result<Self> {
        match id.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "primary" => Ok(Self::Primary),
            "metal" => Ok(Self::Metal),
            "vulkan" => Ok(Self::Vulkan),
            other => bail!(
                "unsupported --gpu-backend '{other}' (expected auto, primary, metal, or vulkan)"
            ),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Primary => "primary",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
        }
    }
}

/// Standalone `TargetCapabilities` / `UnifiedMemory` snapshot written alongside
/// `sota_results.jsonl` when `--caps-out` is passed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SotaCapabilitiesSnapshot {
    pub schema_version: String,
    pub host_env_sha256: String,
    pub machine_id: String,
    pub os: String,
    pub arch: String,
    pub cpu_model: String,
    pub ram_bytes: u64,
    pub unified_memory: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unified_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<GpuDeviceSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_capabilities: Option<TargetCapabilitiesSpec>,
}

impl SotaCapabilitiesSnapshot {
    pub fn from_host_env(env: &HostEnvSpec, host_env_sha256: &str) -> Self {
        let unified_memory = env
            .target_capabilities
            .as_ref()
            .map(|tc| tc.unified_memory)
            .or_else(|| env.gpu.as_ref().map(|g| g.unified_memory))
            .unwrap_or(false);
        let unified_memory_bytes = env
            .target_capabilities
            .as_ref()
            .and_then(|tc| tc.unified_memory_bytes)
            .or_else(|| unified_memory.then_some(env.ram_bytes));
        Self {
            schema_version: SOTA_CAPS_SCHEMA_VERSION.to_string(),
            host_env_sha256: host_env_sha256.to_string(),
            machine_id: env.machine_id.clone(),
            os: env.os.clone(),
            arch: env.arch.clone(),
            cpu_model: env.cpu_model.clone(),
            ram_bytes: env.ram_bytes,
            unified_memory,
            unified_memory_bytes,
            gpu: env.gpu.clone(),
            target_capabilities: env.target_capabilities.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SotaRunOptions {
    pub config_path: PathBuf,
    pub cache_dir: PathBuf,
    pub categories: Vec<SotaCategory>,
    pub run_id: Option<String>,
    pub git_sha: Option<String>,
    pub host_env_json: Option<PathBuf>,
    pub djxl_path: Option<PathBuf>,
    pub cjxl_path: Option<PathBuf>,
    pub export_charts_dir: Option<PathBuf>,
    pub out_path: Option<PathBuf>,
    pub db_path: Option<PathBuf>,
    pub runs_override: Option<u32>,
    pub warmup_override: Option<u32>,
    pub mt_threads_override: Option<u32>,
    pub skip_real_assets: bool,
    pub allow_missing: bool,
    pub gpu_backend: SotaGpuBackend,
    pub caps_out_path: Option<PathBuf>,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SotaRunSummary {
    pub run_id: String,
    pub suite_id: String,
    pub git_sha: String,
    pub host_env_sha256: String,
    pub machine_id: String,
    pub categories_run: Vec<String>,
    pub rows_emitted: usize,
    #[serde(default)]
    pub skipped_missing_assets: usize,
    #[serde(default)]
    pub unified_memory: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unified_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simd_level: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_adapter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_capabilities: Option<TargetCapabilitiesSpec>,
    pub out_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caps_out_path: Option<String>,
    pub db_path: Option<String>,
}

#[derive(Clone, Copy)]
struct SampleStats {
    runs: u32,
    median_ns: u64,
    min_ns: u64,
    mad_ns: u64,
    cpu_time_ns: u64,
}

struct InputMeta<'a> {
    category: SotaCategory,
    workload_id: &'a str,
    input_id: &'a str,
    format_family: &'a str,
    format_variant: &'a str,
    vendor: Option<&'a str>,
    width: u32,
    height: u32,
    frames: u32,
    input_bytes: u64,
    input_sha256: Option<&'a str>,
}

struct EngineMeta<'a> {
    id: &'a str,
    label: &'a str,
    version: &'a str,
    is_libimg: bool,
    unsafe_tier: UnsafeTier,
    methodology: SotaMethodology,
    threads: u32,
}

struct SotaCtx {
    run_id: String,
    host_env_sha256: String,
    cache_dir: PathBuf,
    assets: BTreeMap<String, CorpusAssetEntry>,
    protocol: SotaProtocol,
    skip_real_assets: bool,
    allow_missing: bool,
    skipped_missing_assets: usize,
    #[cfg(feature = "wgpu")]
    gpu_backend: SotaGpuBackend,
    rows: Vec<SotaResultSpec>,
}

impl SotaCtx {
    fn base_row(
        &self,
        inp: &InputMeta<'_>,
        eng: &EngineMeta<'_>,
        stats: Option<SampleStats>,
        parity: SotaParityStatus,
    ) -> SotaResultSpec {
        let px = u64::from(inp.width).saturating_mul(u64::from(inp.height));
        let src_mp_s = stats.and_then(|s| {
            if s.median_ns > 0 && px > 0 {
                let v = (px as f64 * 1_000.0) / (s.median_ns as f64);
                v.is_finite().then_some(v)
            } else {
                None
            }
        });
        SotaResultSpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            run_id: self.run_id.clone(),
            host_env_sha256: self.host_env_sha256.clone(),
            recorded_at_utc: Utc::now().to_rfc3339(),
            category: inp.category,
            workload_id: inp.workload_id.to_string(),
            input_id: inp.input_id.to_string(),
            format_family: inp.format_family.to_string(),
            format_variant: inp.format_variant.to_string(),
            vendor: inp.vendor.map(str::to_string),
            width: inp.width,
            height: inp.height,
            frames: inp.frames.max(1),
            input_bytes: inp.input_bytes,
            input_sha256: inp.input_sha256.map(str::to_string),
            engine_id: eng.id.to_string(),
            engine_label: eng.label.to_string(),
            engine_version: eng.version.to_string(),
            is_libimg: eng.is_libimg,
            unsafe_tier: eng.unsafe_tier,
            methodology: eng.methodology,
            threads: eng.threads.max(1),
            runs: stats.map_or(0, |s| s.runs),
            median_ns: stats.map(|s| s.median_ns),
            min_ns: stats.map(|s| s.min_ns),
            mad_ns: stats.map(|s| s.mad_ns),
            cpu_time_ns: stats.map(|s| s.cpu_time_ns),
            src_mp_s,
            peak_rss_bytes: None,
            peak_vram_bytes: None,
            vram_cap_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
            tile_count: None,
            tile_inner_px: None,
            tile_halo_px: None,
            seam_max_err: None,
            wasm_raw_bytes: None,
            wasm_brotli_bytes: None,
            wasm_cap_bytes: None,
            cases_passed: None,
            parity_status: parity,
            output_sha256: None,
            exact_mismatches: None,
            max_abs_err: None,
            rmse: None,
            psnr_db: None,
            stripe_psnr_db: None,
            fc_rms: None,
            de00_mean: None,
            de00_max: None,
            hl_rmse: None,
            notes: None,
        }
    }

    fn push_row(&mut self, row: SotaResultSpec) -> Result<()> {
        row.validate()
            .with_context(|| format!("validating SOTA row {}/{}", row.input_id, row.engine_id))?;
        self.rows.push(row);
        Ok(())
    }

    fn try_load_asset(&mut self, asset_id: &str) -> Result<Option<(CorpusAssetEntry, Vec<u8>)>> {
        let entry = self
            .assets
            .get(asset_id)
            .cloned()
            .with_context(|| format!("asset '{asset_id}' missing from corpus manifest"))?;
        let rel = self.cache_dir.join(&entry.rel_path);
        let cas = self.cache_dir.join("sha256").join(&entry.sha256);
        let path = if rel.is_file() {
            rel
        } else if cas.is_file() {
            cas
        } else {
            let fallback = crate::procure::persistent_corpus_dirs();
            crate::procure::find_verified_corpus_asset(&entry, &fallback).unwrap_or(cas)
        };
        if self.allow_missing && !path.is_file() {
            self.skipped_missing_assets += 1;
            return Ok(None);
        }
        let bytes = fs::read(&path).with_context(|| {
            format!(
                "reading asset '{asset_id}' at {} (run `libimg-bench procure --slice all` or set `{}`)",
                path.display(),
                crate::procure::CORPUS_DIR_ENV
            )
        })?;
        let got_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let got = sha256_hex(&bytes);
        if got != entry.sha256 || got_len != entry.byte_len {
            bail!(
                "asset '{asset_id}' sha256/byte_len mismatch: expected {} ({} B), got {got} ({got_len} B)",
                entry.sha256,
                entry.byte_len
            );
        }
        Ok(Some((entry, bytes)))
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn sha256_u16_le(samples: &[u16]) -> String {
    let mut h = Sha256::new();
    let mut buf = [0u8; 8192];
    for chunk in samples.chunks(4096) {
        for (i, &v) in chunk.iter().enumerate() {
            let le = v.to_le_bytes();
            buf[2 * i] = le[0];
            buf[2 * i + 1] = le[1];
        }
        h.update(&buf[..chunk.len() * 2]);
    }
    hex::encode(h.finalize())
}

fn sha256_f32_le(samples: &[f32]) -> String {
    let mut h = Sha256::new();
    let mut buf = [0u8; 8192];
    for chunk in samples.chunks(2048) {
        for (i, &v) in chunk.iter().enumerate() {
            buf[4 * i..4 * i + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        h.update(&buf[..chunk.len() * 4]);
    }
    hex::encode(h.finalize())
}

fn sha256_rgba_f32_le(pixels: &[[f32; 4]]) -> String {
    let mut h = Sha256::new();
    let mut buf = [0u8; 8192];
    for chunk in pixels.chunks(512) {
        for (i, px) in chunk.iter().enumerate() {
            for (c, &val) in px.iter().enumerate() {
                let off = i * 16 + c * 4;
                buf[off..off + 4].copy_from_slice(&val.to_bits().to_le_bytes());
            }
        }
        h.update(&buf[..chunk.len() * 16]);
    }
    hex::encode(h.finalize())
}

fn time_op<T, F>(warmup: u32, runs: u32, min_sample_ms: u64, mut f: F) -> Result<(SampleStats, T)>
where
    F: FnMut() -> Result<T>,
{
    let runs = runs.max(1);
    let mut probe_ns = 0u64;
    for _ in 0..warmup {
        let t0 = Instant::now();
        let v = f()?;
        black_box(&v);
        probe_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    }
    let target_ns = min_sample_ms.saturating_mul(1_000_000);
    let iters: u64 = if target_ns == 0 {
        1
    } else {
        if probe_ns == 0 {
            let t0 = Instant::now();
            let v = f()?;
            black_box(&v);
            probe_ns = u64::try_from(t0.elapsed().as_nanos())
                .unwrap_or(u64::MAX)
                .max(1);
        }
        target_ns.div_ceil(probe_ns.max(1)).clamp(1, 2000)
    };

    let mut samples = Vec::with_capacity(runs as usize);
    let mut cpu_samples = Vec::with_capacity(runs as usize);
    let mut last: Option<T> = None;
    for _ in 0..runs {
        let c0 = read_process_cpu_time_ns();
        let t0 = Instant::now();
        let mut out = None;
        for _ in 0..iters {
            let v = f()?;
            black_box(&v);
            out = Some(v);
        }
        let dt = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let dc = read_process_cpu_time_ns().saturating_sub(c0);
        samples.push((dt / iters).max(1));
        cpu_samples.push(dc / iters);
        last = out;
    }
    samples.sort_unstable();
    cpu_samples.sort_unstable();
    let median_ns = median_sorted_u64(&samples);
    let min_ns = samples[0];
    let mut devs: Vec<u64> = samples.iter().map(|&s| s.abs_diff(median_ns)).collect();
    devs.sort_unstable();
    let mad_ns = median_sorted_u64(&devs);
    let cpu_time_ns = median_sorted_u64(&cpu_samples);
    let val = last.context("timed loop produced no sample")?;
    Ok((
        SampleStats {
            runs,
            median_ns,
            min_ns,
            mad_ns,
            cpu_time_ns,
        },
        val,
    ))
}

fn large_budget() -> ResourceBudget {
    ResourceBudget {
        max_live_bytes: 4 * 1024 * 1024 * 1024,
        max_total_bytes: 16 * 1024 * 1024 * 1024,
        ..ResourceBudget::default()
    }
}

fn detect_git_sha() -> String {
    Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn raw_vendor_for(asset_id: &str, format_family: &str) -> &'static str {
    if asset_id.contains("sigma") {
        return "Sigma";
    }
    if asset_id.contains("om_system") {
        return "OM System";
    }
    if asset_id.contains("canon") {
        return "Canon";
    }
    match format_family {
        "arw" => "Sony",
        "raf" => "Fujifilm",
        "nef" => "Nikon",
        "cr2" | "cr3" => "Canon",
        "orf" => "Olympus",
        "rw2" => "Panasonic",
        "pef" => "Pentax",
        "srw" => "Samsung",
        "rwl" => "Leica",
        "3fr" => "Hasselblad",
        "mos" => "Leaf",
        "erf" => "Epson",
        "mrw" => "Minolta",
        "dng" => "Adobe DNG",
        _ => "Other",
    }
}

fn psnr_from_mse(mse: f64) -> f64 {
    if mse <= 1e-12 {
        120.0
    } else {
        (-10.0 * mse.log10()).min(120.0)
    }
}

fn linear_to_srgb_f64(v: f64) -> f64 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

fn srgb_to_linear_f64(v: f64) -> f64 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.040_45 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn parse_categories_default(cats: &[SotaCategory]) -> Vec<SotaCategory> {
    if !cats.is_empty() {
        return cats.to_vec();
    }
    vec![
        SotaCategory::Codecs,
        SotaCategory::Jxl,
        SotaCategory::Raw,
        SotaCategory::ColorScience,
        SotaCategory::WgpuTiled,
        SotaCategory::BurstHdr,
    ]
}

fn resolve_host_env(opts: &SotaRunOptions, _probe_wgpu: bool) -> Result<(HostEnvSpec, String)> {
    if let Some(ref p) = opts.host_env_json {
        let raw = fs::read_to_string(p)
            .with_context(|| format!("reading --host-env-json {}", p.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        let env: HostEnvSpec = if let Some(inner) = val.get("host_env") {
            serde_json::from_value(inner.clone())?
        } else if let Some(inner) = val.get("data") {
            serde_json::from_value(inner.clone())?
        } else {
            serde_json::from_value(val)?
        };
        let sha = env.canonical_sha256()?;
        return Ok((env, sha));
    }
    let reports = run_doctor(&DoctorOptions {
        hosts: vec!["local".to_string()],
        calibration: CalibrationMode::None,
        ..DoctorOptions::default()
    })?;
    let mut env = reports
        .hosts
        .into_iter()
        .next()
        .context("doctor returned no local host report")?
        .host_env;
    #[cfg(feature = "wgpu")]
    if _probe_wgpu && let Ok(backend) = init_wgpu_backend(opts.gpu_backend) {
        let info = backend.adapter_info();
        let mut gpu_caps = libimg::gpu_capabilities_from_adapter(info);
        if info.unified_memory && gpu_caps.unified_memory_bytes.is_none() {
            gpu_caps.unified_memory_bytes = Some(env.ram_bytes);
        }
        let target = libimg::TargetCapabilities::detect().with_gpu(gpu_caps);
        env.gpu = Some(GpuDeviceSpec {
            vendor: info.vendor.clone(),
            adapter: info.adapter.clone(),
            backend: info.backend.clone(),
            driver_version: info.driver_version.clone(),
            unified_memory: info.unified_memory,
        });
        env.target_capabilities = Some(target_capabilities_to_spec(
            &target,
            env.gpu.as_ref(),
            env.ram_bytes,
        ));
    }
    if env.target_capabilities.is_none() {
        let target = libimg::TargetCapabilities::detect();
        env.target_capabilities = Some(target_capabilities_to_spec(
            &target,
            env.gpu.as_ref(),
            env.ram_bytes,
        ));
    }
    let sha = env.canonical_sha256()?;
    Ok((env, sha))
}

/// Execute the requested M20 SOTA benchmark categories and optionally write
/// JSONL and/or atomically ingest into SQLite.
pub fn execute_sota(opts: &SotaRunOptions) -> Result<SotaRunSummary> {
    let cfg_raw = fs::read_to_string(&opts.config_path)
        .with_context(|| format!("reading SOTA config {}", opts.config_path.display()))?;
    let mut cfg = SotaSuiteConfig::from_toml_str(&cfg_raw)?;
    if let Some(r) = opts.runs_override {
        let r = r.max(1);
        cfg.protocol.codec_runs = r;
        cfg.protocol.jxl_runs = r;
        cfg.protocol.raw_runs = r;
        cfg.protocol.color_runs = r;
        cfg.protocol.wgpu_runs = r;
        cfg.protocol.burst_runs = r;
        cfg.protocol.codec_min_sample_ms = 0;
        cfg.protocol.raw_min_sample_ms = 0;
    }
    if let Some(w) = opts.warmup_override {
        cfg.protocol.codec_warmup = w;
        cfg.protocol.jxl_warmup = w;
        cfg.protocol.raw_warmup = w;
        cfg.protocol.color_warmup = w;
        cfg.protocol.wgpu_warmup = w;
        cfg.protocol.burst_warmup = w;
    }
    if let Some(t) = opts.mt_threads_override {
        cfg.protocol.mt_threads = t.max(1);
    }

    let manifest_raw = fs::read_to_string(&cfg.manifest)
        .with_context(|| format!("reading corpus manifest {}", cfg.manifest.display()))?;
    let manifest = CorpusManifest::from_toml_str(&manifest_raw)?;
    let assets: BTreeMap<String, CorpusAssetEntry> = manifest
        .assets
        .into_iter()
        .map(|a| (a.asset_id.clone(), a))
        .collect();

    let categories = parse_categories_default(&opts.categories);
    let probe_wgpu = categories.contains(&SotaCategory::WgpuTiled)
        || categories.contains(&SotaCategory::BurstHdr)
        || opts.caps_out_path.is_some();
    let (host_env, host_env_sha256) = resolve_host_env(opts, probe_wgpu)?;
    let started_at = Utc::now();
    let run_id = opts
        .run_id
        .clone()
        .unwrap_or_else(|| format!("run-sota-{}", started_at.format("%Y%m%dT%H%M%SZ")));
    let git_sha = opts.git_sha.clone().unwrap_or_else(detect_git_sha);

    let mut ctx = SotaCtx {
        run_id: run_id.clone(),
        host_env_sha256: host_env_sha256.clone(),
        cache_dir: opts.cache_dir.clone(),
        assets,
        protocol: cfg.protocol.clone(),
        skip_real_assets: opts.skip_real_assets,
        allow_missing: opts.allow_missing,
        skipped_missing_assets: 0,
        #[cfg(feature = "wgpu")]
        gpu_backend: opts.gpu_backend,
        rows: Vec::new(),
    };

    let mut categories_run = Vec::new();
    for &cat in &categories {
        match cat {
            SotaCategory::Codecs => run_codecs(&mut ctx, &cfg.codecs)?,
            SotaCategory::Jxl => run_jxl(
                &mut ctx,
                opts.djxl_path.as_deref(),
                opts.cjxl_path.as_deref(),
            )?,
            SotaCategory::Raw => run_raw_matrix(&mut ctx, &cfg.raw)?,
            SotaCategory::ColorScience => {
                run_color_science(&mut ctx, opts.export_charts_dir.as_deref())?
            }
            SotaCategory::WgpuTiled => run_wgpu_tiled(&mut ctx)?,
            SotaCategory::BurstHdr => run_burst_hdr(&mut ctx)?,
            SotaCategory::WasmSimd128 => run_wasm_simd128(
                &mut ctx,
                opts.warmup_override.unwrap_or(3),
                opts.runs_override.unwrap_or(9),
            )?,
            SotaCategory::WasmBundle => {
                bail!(
                    "category '{}' is ingested from verified WASM/V8 JSONL via `libimg-bench ingest`",
                    cat.as_str()
                );
            }
        }
        categories_run.push(cat.as_str().to_string());
    }

    let run_meta = RunMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: run_id.clone(),
        started_at_utc: started_at.to_rfc3339(),
        finished_at_utc: Some(Utc::now().to_rfc3339()),
        git_sha: git_sha.clone(),
        suite_id: cfg.suite_id.clone(),
        corpus_slice: cfg.corpus_slice,
        notes: opts.notes.clone(),
    };
    run_meta.validate()?;

    let write_jsonl = |path: &Path| -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut f =
            fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        writeln!(
            f,
            "{}",
            serde_json::to_string(&BenchRecord::HostEnv(Box::new(host_env.clone())))?
        )?;
        writeln!(
            f,
            "{}",
            serde_json::to_string(&BenchRecord::Run(Box::new(run_meta.clone())))?
        )?;
        for row in &ctx.rows {
            writeln!(
                f,
                "{}",
                serde_json::to_string(&BenchRecord::SotaResult(Box::new(row.clone())))?
            )?;
        }
        f.flush()?;
        Ok(())
    };

    if let Some(ref out) = opts.out_path {
        write_jsonl(out)?;
        if let Some(ref db) = opts.db_path {
            ingest_paths(std::slice::from_ref(out), db, None)?;
        }
    } else if let Some(ref db) = opts.db_path {
        let tmp = tempfile::Builder::new()
            .suffix(".jsonl")
            .tempfile()
            .context("creating temp SOTA JSONL")?;
        write_jsonl(tmp.path())?;
        ingest_paths(&[tmp.path().to_path_buf()], db, None)?;
    }

    let caps_snapshot = SotaCapabilitiesSnapshot::from_host_env(&host_env, &host_env_sha256);
    if let Some(ref caps_path) = opts.caps_out_path {
        if let Some(parent) = caps_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut raw = serde_json::to_string_pretty(&caps_snapshot)?;
        raw.push('\n');
        fs::write(caps_path, raw)
            .with_context(|| format!("writing --caps-out {}", caps_path.display()))?;
    }

    Ok(SotaRunSummary {
        run_id,
        suite_id: cfg.suite_id,
        git_sha,
        host_env_sha256,
        machine_id: host_env.machine_id,
        categories_run,
        rows_emitted: ctx.rows.len(),
        skipped_missing_assets: ctx.skipped_missing_assets,
        unified_memory: caps_snapshot.unified_memory,
        unified_memory_bytes: caps_snapshot.unified_memory_bytes,
        simd_level: caps_snapshot
            .target_capabilities
            .as_ref()
            .map(|tc| tc.simd_level.clone()),
        gpu_backend: caps_snapshot.gpu.as_ref().map(|g| g.backend.clone()),
        gpu_adapter: caps_snapshot.gpu.as_ref().map(|g| g.adapter.clone()),
        target_capabilities: caps_snapshot.target_capabilities,
        out_path: opts.out_path.as_ref().map(|p| p.display().to_string()),
        caps_out_path: opts.caps_out_path.as_ref().map(|p| p.display().to_string()),
        db_path: opts.db_path.as_ref().map(|p| p.display().to_string()),
    })
}

// ============================================================================
// 1. Classic Codecs (PNG/JPEG/WebP/GIF/AVIF/EXR/TIFF/BMP/TGA/PNM/HDR/ICO/QOI/DNG)
// ============================================================================

fn image_rs_format(family: &str) -> Option<image::ImageFormat> {
    match family {
        "png" => Some(image::ImageFormat::Png),
        "jpeg" => Some(image::ImageFormat::Jpeg),
        "webp" => Some(image::ImageFormat::WebP),
        "tiff" => Some(image::ImageFormat::Tiff),
        "exr" => Some(image::ImageFormat::OpenExr),
        "gif" => Some(image::ImageFormat::Gif),
        "bmp" => Some(image::ImageFormat::Bmp),
        "tga" => Some(image::ImageFormat::Tga),
        "pnm" => Some(image::ImageFormat::Pnm),
        "hdr" => Some(image::ImageFormat::Hdr),
        "ico" => Some(image::ImageFormat::Ico),
        "qoi" => Some(image::ImageFormat::Qoi),
        _ => None,
    }
}

fn bench_single_codec_input(ctx: &mut SotaCtx, inp: &InputMeta<'_>, bytes: &[u8]) -> Result<()> {
    let budget = large_budget();
    let w = ctx.protocol.codec_warmup;
    let r = ctx.protocol.codec_runs;
    let ms = ctx.protocol.codec_min_sample_ms;
    let ctx_safe = ImgContext::new(budget.clone())?.with_simd_enabled(false);
    let ctx_simd = ImgContext::new(budget)?.with_simd_enabled(true);

    let (st_safe, dec_safe) = time_op(w, r, ms, || Ok(ctx_safe.decode_bytes(bytes)?))?;
    let safe_sha = sha256_hex(&dec_safe.data);
    let mut row_safe = ctx.base_row(
        inp,
        &EngineMeta {
            id: "libimg-safe",
            label: "libimg Safe",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_safe),
        SotaParityStatus::Verified,
    );
    row_safe.output_sha256 = Some(safe_sha.clone());
    ctx.push_row(row_safe)?;

    if cfg!(feature = "simd") {
        let (st_simd, dec_simd) = time_op(w, r, ms, || Ok(ctx_simd.decode_bytes(bytes)?))?;
        let simd_sha = sha256_hex(&dec_simd.data);
        let exact = simd_sha == safe_sha;
        let parity = if exact {
            SotaParityStatus::BitExact
        } else {
            SotaParityStatus::WithinTol
        };
        let mut row_simd = ctx.base_row(
            inp,
            &EngineMeta {
                id: "libimg-simd",
                label: "libimg SIMD",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::IsolatedSimdAsm,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_simd),
            parity,
        );
        row_simd.output_sha256 = Some(simd_sha);
        if exact {
            row_simd.exact_mismatches = Some(0);
        } else if inp.format_family == "dng" && dec_safe.data.len() == dec_simd.data.len() {
            let mut max_d = 0.0f64;
            for (a, b) in dec_safe
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dec_simd.data.as_chunks::<4>().0.iter())
            {
                let d = f64::from((f32::from_ne_bytes(*a) - f32::from_ne_bytes(*b)).abs());
                if d > max_d {
                    max_d = d;
                }
            }
            row_simd.max_abs_err = Some(max_d);
            row_simd.notes = Some("f32 DNG SIMD vs safe".to_string());
        }
        ctx.push_row(row_simd)?;
    }

    if let Some(fmt) = image_rs_format(inp.format_family) {
        let (st_img, dyn_img) = time_op(w, r, ms, || {
            let img = image::load_from_memory_with_format(bytes, fmt)?;
            Ok(img)
        })?;
        let img_sha = sha256_hex(dyn_img.as_bytes());
        let img_parity = if img_sha == safe_sha {
            SotaParityStatus::BitExact
        } else {
            SotaParityStatus::Verified
        };
        let mut row_img = ctx.base_row(
            inp,
            &EngineMeta {
                id: "image-rs-0.25",
                label: "image-rs 0.25.10",
                version: IMAGE_RS_VERSION,
                is_libimg: false,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_img),
            img_parity,
        );
        row_img.output_sha256 = Some(img_sha);
        ctx.push_row(row_img)?;
    }
    Ok(())
}

fn run_codecs(ctx: &mut SotaCtx, cfg: &SotaCodecsConfig) -> Result<()> {
    for aid in &cfg.assets {
        if ctx.skip_real_assets && aid.starts_with("real_") {
            continue;
        }
        let Some((entry, bytes)) = ctx.try_load_asset(aid)? else {
            continue;
        };
        let inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "decode",
            input_id: &entry.asset_id,
            format_family: &entry.format_family,
            format_variant: &entry.format_variant,
            vendor: None,
            width: entry.width,
            height: entry.height,
            frames: entry.frames,
            input_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            input_sha256: Some(&entry.sha256),
        };
        bench_single_codec_input(ctx, &inp, &bytes)?;
    }

    let enc_ctx = ImgContext::new(large_budget())?;
    for src_id in &cfg.qoi_from_assets {
        if ctx.skip_real_assets && src_id.starts_with("real_") {
            continue;
        }
        let Some((entry, bytes)) = ctx.try_load_asset(src_id)? else {
            continue;
        };
        let decoded = enc_ctx.decode_bytes(&bytes)?;
        let qoi_bytes = enc_ctx.encode_bytes(&decoded, CodecFormat::Qoi)?;
        let qoi_sha = sha256_hex(&qoi_bytes);
        let qoi_id = src_id
            .strip_suffix("_png")
            .map_or_else(|| format!("{src_id}_qoi"), |s| format!("{s}_qoi"));
        let inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "decode",
            input_id: &qoi_id,
            format_family: "qoi",
            format_variant: &entry.format_variant,
            vendor: None,
            width: entry.width,
            height: entry.height,
            frames: 1,
            input_bytes: u64::try_from(qoi_bytes.len()).unwrap_or(u64::MAX),
            input_sha256: Some(&qoi_sha),
        };
        bench_single_codec_input(ctx, &inp, &qoi_bytes)?;
    }

    run_exr_dwa_and_ultrahdr(ctx)?;
    Ok(())
}

// ============================================================================
// 2. Native Modular JXL (decode & encode vs optional black-box djxl/cjxl CLI)
// ============================================================================

fn probe_tool_version(bin: &Path, fallback: &str) -> String {
    Command::new(bin)
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| {
            let s = String::from_utf8_lossy(&o.stdout);
            let first = s.lines().next()?.trim();
            first
                .split_whitespace()
                .nth(1)
                .map(|v| v.trim_start_matches('v').to_string())
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

fn write_pam_for_jxl(path: &Path, img: &DecodedImage) -> Result<()> {
    let w = img.spec.width;
    let h = img.spec.height;
    let px = (w as usize).saturating_mul(h as usize);
    let bpp = img.data.len() / px.max(1);
    let (depth, maxval, tupl, is_16) = match bpp {
        1 => (1, 255, "GRAYSCALE", false),
        3 => (3, 255, "RGB", false),
        4 => (4, 255, "RGB_ALPHA", false),
        6 => (3, 65535, "RGB", true),
        8 => (4, 65535, "RGB_ALPHA", true),
        other => bail!("unsupported JXL PAM bytes-per-pixel {other}"),
    };
    let mut f = fs::File::create(path)?;
    write!(
        f,
        "P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH {depth}\nMAXVAL {maxval}\nTUPLTYPE {tupl}\nENDHDR\n"
    )?;
    if is_16 {
        let mut be = Vec::with_capacity(img.data.len());
        for pair in img.data.as_chunks::<2>().0 {
            let v = u16::from_ne_bytes(*pair);
            be.extend_from_slice(&v.to_be_bytes());
        }
        f.write_all(&be)?;
    } else {
        f.write_all(&img.data)?;
    }
    f.flush()?;
    Ok(())
}

fn read_pam_pixels_ne(path: &Path) -> Result<Vec<u8>> {
    let raw = fs::read(path).with_context(|| format!("reading PAM {}", path.display()))?;
    let needle = b"ENDHDR\n";
    let pos = raw
        .windows(needle.len())
        .position(|w| w == needle)
        .context("PAM missing ENDHDR")?;
    let hdr = std::str::from_utf8(&raw[..pos]).context("PAM header not UTF-8")?;
    let mut maxval = 255u32;
    for line in hdr.lines() {
        if let Some(rest) = line.strip_prefix("MAXVAL ") {
            maxval = rest.trim().parse().context("parsing PAM MAXVAL")?;
        }
    }
    let body = &raw[pos + needle.len()..];
    if maxval > 255 {
        let mut ne = Vec::with_capacity(body.len());
        for pair in body.as_chunks::<2>().0 {
            let v = u16::from_be_bytes(*pair);
            ne.extend_from_slice(&v.to_ne_bytes());
        }
        Ok(ne)
    } else {
        Ok(body.to_vec())
    }
}

fn make_synth_rgb8_image(w: u32, h: u32) -> Result<DecodedImage> {
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    ppm.reserve((w as usize) * (h as usize) * 3);
    for y in 0..h {
        for x in 0..w {
            let r = ((x.wrapping_mul(3).wrapping_add(y)) & 0xff) as u8;
            let g = ((x.wrapping_add(y.wrapping_mul(5)) ^ ((x >> 3) & 0x1f)) & 0xff) as u8;
            let b = (((x ^ y).wrapping_add(y >> 1)) & 0xff) as u8;
            ppm.extend_from_slice(&[r, g, b]);
        }
    }
    Ok(libimg::decode_bytes(&ppm)?)
}

fn run_jxl(ctx: &mut SotaCtx, djxl_opt: Option<&Path>, cjxl_opt: Option<&Path>) -> Result<()> {
    let djxl = djxl_opt
        .map(Path::to_path_buf)
        .or_else(|| find_in_path("djxl"));
    let cjxl = cjxl_opt
        .map(Path::to_path_buf)
        .or_else(|| find_in_path("cjxl"));
    let djxl_ver = djxl
        .as_deref()
        .map(|p| probe_tool_version(p, "unknown"))
        .unwrap_or_else(|| "unknown".to_string());
    let cjxl_ver = cjxl
        .as_deref()
        .map(|p| probe_tool_version(p, "unknown"))
        .unwrap_or_else(|| "unknown".to_string());

    let budget = large_budget();
    let ctx_safe = ImgContext::new(budget.clone())?.with_simd_enabled(false);
    let tmp = tempfile::TempDir::new().context("creating JXL scratch dir")?;
    let w = ctx.protocol.jxl_warmup;
    let r = ctx.protocol.jxl_runs;

    let mut sources: Vec<(String, String, DecodedImage)> = vec![(
        "synth_rgb8_600x300".to_string(),
        "modular_rgb8_multigrp".to_string(),
        make_synth_rgb8_image(600, 300)?,
    )];
    if !ctx.skip_real_assets {
        for (aid, tag, var) in [
            ("real_s0_dji_16bit_png", "real_dji_16bit", "modular_rgb16"),
            (
                "real_s0_wesaturate_photo_png",
                "real_keong_500",
                "modular_rgb8",
            ),
            (
                "real_s0_wesaturate_alpha_png",
                "real_alpha_500",
                "modular_rgba8",
            ),
        ] {
            let Some((_entry, bytes)) = ctx.try_load_asset(aid)? else {
                continue;
            };
            sources.push((
                tag.to_string(),
                var.to_string(),
                ctx_safe.decode_bytes(&bytes)?,
            ));
        }
    }

    for (tag, variant, img) in &sources {
        let ref_sha = sha256_hex(&img.data);
        let pam_in = tmp.path().join(format!("{tag}.pam"));
        write_pam_for_jxl(&pam_in, img)?;

        // 1. Lossless encode: libimg native vs cjxl -d 0 -e 3 (1T)
        let (st_enc, lib_jxl) =
            time_op(
                w,
                r,
                0,
                || Ok(ctx_safe.encode_bytes(img, CodecFormat::Jxl)?),
            )?;
        let lib_jxl_path = tmp.path().join(format!("{tag}_libimg.jxl"));
        fs::write(&lib_jxl_path, &lib_jxl)?;
        let rt_dec = ctx_safe.decode_bytes(&lib_jxl)?;
        let mut enc_parity_sha = sha256_hex(&rt_dec.data);
        if enc_parity_sha != ref_sha {
            bail!("native JXL round-trip mismatch on {tag}");
        }
        if let Some(ref dj) = djxl {
            let pam_chk = tmp.path().join(format!("{tag}_libimg_chk.pam"));
            let st = Command::new(dj)
                .args(["--num_threads=1"])
                .arg(&lib_jxl_path)
                .arg(&pam_chk)
                .output()
                .context("running djxl verify")?;
            if !st.status.success() {
                bail!("djxl failed verifying libimg-encoded {tag}");
            }
            enc_parity_sha = sha256_hex(&read_pam_pixels_ne(&pam_chk)?);
            if enc_parity_sha != ref_sha {
                bail!("djxl pixel mismatch on libimg-encoded {tag}");
            }
        }
        let enc_inp = InputMeta {
            category: SotaCategory::Jxl,
            workload_id: "jxl_encode_lossless",
            input_id: tag,
            format_family: "jxl",
            format_variant: variant,
            vendor: None,
            width: img.spec.width,
            height: img.spec.height,
            frames: 1,
            input_bytes: u64::try_from(img.data.len()).unwrap_or(u64::MAX),
            input_sha256: Some(&ref_sha),
        };
        let mut row_enc = ctx.base_row(
            &enc_inp,
            &EngineMeta {
                id: "libimg-jxl-safe",
                label: "libimg JXL (native)",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_enc),
            SotaParityStatus::BitExact,
        );
        row_enc.output_sha256 = Some(enc_parity_sha);
        row_enc.exact_mismatches = Some(0);
        row_enc.notes = Some(format!(
            "encoded {} B (bit-exact vs djxl/self)",
            lib_jxl.len()
        ));
        ctx.push_row(row_enc)?;

        let mut decode_cases: Vec<(String, String, PathBuf, Vec<u8>)> = vec![(
            format!("{tag}_libimg"),
            format!("{variant}_native"),
            lib_jxl_path,
            lib_jxl,
        )];

        if let Some(ref cj) = cjxl {
            let cj_e3 = tmp.path().join(format!("{tag}_e3.jxl"));
            let (st_cj, ()) = time_op(w, r, 0, || {
                let out = Command::new(cj)
                    .args(["-d", "0", "-e", "3", "--num_threads=1"])
                    .arg(&pam_in)
                    .arg(&cj_e3)
                    .output()
                    .context("running cjxl -d 0 -e 3")?;
                if !out.status.success() {
                    bail!(
                        "cjxl failed on {tag}: {}",
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
                Ok(())
            })?;
            let cj_e3_bytes = fs::read(&cj_e3)?;
            let cj_id = format!("cjxl-{cjxl_ver}");
            let cj_lbl = format!("cjxl {cjxl_ver} (-d 0 -e 3 CLI)");
            let mut row_cj = ctx.base_row(
                &enc_inp,
                &EngineMeta {
                    id: &cj_id,
                    label: &cj_lbl,
                    version: &cjxl_ver,
                    is_libimg: false,
                    unsafe_tier: UnsafeTier::NativeCCpp,
                    methodology: SotaMethodology::CliSubprocess,
                    threads: 1,
                },
                Some(st_cj),
                SotaParityStatus::Reference,
            );
            row_cj.output_sha256 = Some(ref_sha.clone());
            row_cj.notes = Some(format!(
                "CLI incl. spawn+PAM; encoded {} B",
                cj_e3_bytes.len()
            ));
            ctx.push_row(row_cj)?;

            let cj_e5 = tmp.path().join(format!("{tag}_e5.jxl"));
            let out_e5 = Command::new(cj)
                .args(["-d", "0", "-e", "5", "--num_threads=1"])
                .arg(&pam_in)
                .arg(&cj_e5)
                .output()
                .context("running cjxl -d 0 -e 5")?;
            if !out_e5.status.success() {
                bail!("cjxl -e 5 failed on {tag}");
            }
            let cj_e5_bytes = fs::read(&cj_e5)?;
            decode_cases.push((
                format!("{tag}_cjxl_e5"),
                format!("{variant}_e5"),
                cj_e5,
                cj_e5_bytes,
            ));
        }

        // 2. Lossless decode: libimg native vs djxl CLI (1T)
        for (case_id, case_var, jxl_path, jxl_bytes) in &decode_cases {
            let jxl_sha = sha256_hex(jxl_bytes);
            let dec_inp = InputMeta {
                category: SotaCategory::Jxl,
                workload_id: "jxl_decode_lossless",
                input_id: case_id,
                format_family: "jxl",
                format_variant: case_var,
                vendor: None,
                width: img.spec.width,
                height: img.spec.height,
                frames: 1,
                input_bytes: u64::try_from(jxl_bytes.len()).unwrap_or(u64::MAX),
                input_sha256: Some(&jxl_sha),
            };
            let (st_dec, dec) = time_op(w, r, 0, || Ok(ctx_safe.decode_bytes(jxl_bytes)?))?;
            let dec_sha = sha256_hex(&dec.data);
            if dec_sha != ref_sha {
                bail!("native JXL decode mismatch on {case_id}");
            }
            let mut row_d = ctx.base_row(
                &dec_inp,
                &EngineMeta {
                    id: "libimg-jxl-safe",
                    label: "libimg JXL (native)",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::ForbidUnsafe,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_dec),
                SotaParityStatus::BitExact,
            );
            row_d.output_sha256 = Some(dec_sha);
            row_d.exact_mismatches = Some(0);
            ctx.push_row(row_d)?;

            if let Some(ref dj) = djxl {
                let pam_out = tmp.path().join(format!("{case_id}_out.pam"));
                let (st_dj, ()) = time_op(w, r, 0, || {
                    let out = Command::new(dj)
                        .args(["--num_threads=1"])
                        .arg(jxl_path)
                        .arg(&pam_out)
                        .output()
                        .context("running djxl")?;
                    if !out.status.success() {
                        bail!("djxl failed on {case_id}");
                    }
                    Ok(())
                })?;
                let dj_sha = sha256_hex(&read_pam_pixels_ne(&pam_out)?);
                if dj_sha != ref_sha {
                    bail!("djxl output mismatch on {case_id}");
                }
                let dj_id = format!("djxl-{djxl_ver}");
                let dj_lbl = format!("djxl {djxl_ver} (CLI)");
                let mut row_dj = ctx.base_row(
                    &dec_inp,
                    &EngineMeta {
                        id: &dj_id,
                        label: &dj_lbl,
                        version: &djxl_ver,
                        is_libimg: false,
                        unsafe_tier: UnsafeTier::NativeCCpp,
                        methodology: SotaMethodology::CliSubprocess,
                        threads: 1,
                    },
                    Some(st_dj),
                    SotaParityStatus::Reference,
                );
                row_dj.output_sha256 = Some(dj_sha);
                row_dj.notes = Some("CLI incl. spawn+PAM write".to_string());
                ctx.push_row(row_dj)?;
            }
        }
    }

    // 3. Locked JXL conformance fixtures: XYB Modular (native) + ReferenceOnly/patches (fail-closed)
    if !ctx.skip_real_assets {
        for (aid, expect_ok) in [
            ("real_s1_bicycles_jxl", true),
            ("real_s1_patches_jxl", false),
        ] {
            let Some((entry, bytes)) = ctx.try_load_asset(aid)? else {
                continue;
            };
            let (stats, status, out_sha, max_err, note) = if expect_ok {
                let (st_dec, dec) = time_op(w, r, 0, || {
                    ctx_safe
                        .decode_bytes(&bytes)
                        .map_err(|e| anyhow::anyhow!("expected {aid} to decode natively: {e}"))
                })?;
                let sha = sha256_hex(&dec.data);
                if let Some(ref dj) = djxl {
                    if dec.spec.format.sample_type != libimg::SampleType::U8 {
                        bail!(
                            "expected U8 samples for byte-wise djxl diff on {aid}, got {:?}",
                            dec.spec.format.sample_type
                        );
                    }
                    let jxl_in = tmp.path().join(format!("{aid}.jxl"));
                    let pam_out = tmp.path().join(format!("{aid}_djxl.pam"));
                    fs::write(&jxl_in, &bytes)?;
                    let out = Command::new(dj)
                        .args(["--num_threads=1"])
                        .arg(&jxl_in)
                        .arg(&pam_out)
                        .output()
                        .context("running djxl on conformance fixture")?;
                    if !out.status.success() {
                        bail!("djxl failed on {aid}");
                    }
                    let dj_px = read_pam_pixels_ne(&pam_out)?;
                    if dj_px.len() != dec.data.len() {
                        bail!(
                            "djxl byte-length mismatch on {aid}: {} vs {}",
                            dj_px.len(),
                            dec.data.len()
                        );
                    }
                    let md = dec
                        .data
                        .iter()
                        .zip(&dj_px)
                        .map(|(&a, &b)| a.abs_diff(b))
                        .max()
                        .unwrap_or(0);
                    if md > 1 {
                        bail!("native JXL {aid} max_abs_err={md} > 1 vs djxl");
                    }
                    (
                        Some(st_dec),
                        SotaParityStatus::WithinTol,
                        Some(sha),
                        Some(f64::from(md)),
                        format!(
                            "native XYB Modular decode (verified max_abs_err={md} <= 1 LSB vs djxl {djxl_ver})"
                        ),
                    )
                } else {
                    (
                        Some(st_dec),
                        SotaParityStatus::Verified,
                        Some(sha),
                        None,
                        "native XYB Modular decode (decoded cleanly; djxl oracle absent)"
                            .to_string(),
                    )
                }
            } else {
                if ctx_safe.decode_bytes(&bytes).is_ok() {
                    bail!("expected {aid} to fail closed on native JXL");
                }
                (
                    None,
                    SotaParityStatus::Unsupported,
                    None,
                    None,
                    "fail-closed UnsupportedFeature (ReferenceOnly frame_type 2 / patches; handled via libimg-plugin-jxl)"
                        .to_string(),
                )
            };
            let inp = InputMeta {
                category: SotaCategory::Jxl,
                workload_id: "jxl_conformance",
                input_id: &entry.asset_id,
                format_family: "jxl",
                format_variant: &entry.format_variant,
                vendor: None,
                width: entry.width,
                height: entry.height,
                frames: 1,
                input_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                input_sha256: Some(&entry.sha256),
            };
            let mut row_u = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-jxl-safe",
                    label: "libimg JXL (native)",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::ForbidUnsafe,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                stats,
                status,
            );
            row_u.output_sha256 = out_sha;
            row_u.max_abs_err = max_err;
            row_u.notes = Some(note);
            ctx.push_row(row_u)?;
        }
    }

    // 4. Lossy XYB VarDCT JXL decode (cjxl -d 1.0 -e 3 vs black-box djxl CLI)
    if let Some(ref cj) = cjxl {
        run_jxl_vardct(
            ctx,
            &ctx_safe,
            tmp.path(),
            cj,
            djxl.as_deref(),
            &cjxl_ver,
            &djxl_ver,
        )?;
    }
    Ok(())
}

// ============================================================================
// 3. 14-Vendor 37-RAW Matrix (Safe 1T, SIMD 1T, SIMD 8T)
// ============================================================================

fn decode_raw_mosaic_1t(
    bytes: &[u8],
    family: &str,
    budget: &ResourceBudget,
    simd: bool,
) -> Result<RawMosaicBuffer> {
    if family == "dng" {
        Ok(libimg::raw::decode_dng_with_simd(bytes, budget, simd)?.mosaic)
    } else {
        Ok(libimg::raw::decode_camera_raw_with_simd(bytes, budget, simd)?.mosaic)
    }
}

fn decode_raw_mosaic_mt(
    bytes: &[u8],
    family: &str,
    ctx: &ImgContext,
    exec: &RayonExecutor,
) -> Result<RawMosaicBuffer> {
    let src = SliceSource::new(bytes);
    if family == "dng" {
        Ok(ctx.decode_dng_source_with(&src, exec)?.mosaic)
    } else {
        Ok(ctx.decode_camera_raw_source_with(&src, exec)?.mosaic)
    }
}

fn run_raw_matrix(ctx: &mut SotaCtx, cfg: &SotaRawConfig) -> Result<()> {
    if ctx.skip_real_assets {
        return Ok(());
    }
    let budget = large_budget();
    let w = ctx.protocol.raw_warmup;
    let r = ctx.protocol.raw_runs;
    let ms = ctx.protocol.raw_min_sample_ms;
    let mt = ctx.protocol.mt_threads.max(1);
    let exec = RayonExecutor::new(mt as usize)?;
    let simd_ctx = ImgContext::new(budget.clone())?.with_simd_enabled(cfg!(feature = "simd"));

    for aid in &cfg.assets {
        let Some((entry, bytes)) = ctx.try_load_asset(aid)? else {
            continue;
        };
        let vendor = raw_vendor_for(&entry.asset_id, &entry.format_family);
        let (st_safe, mos_safe) = time_op(w, r, ms, || {
            decode_raw_mosaic_1t(&bytes, &entry.format_family, &budget, false)
        })?;
        let safe_sha = sha256_u16_le(&mos_safe.samples);
        let inp = InputMeta {
            category: SotaCategory::Raw,
            workload_id: "raw_unpack",
            input_id: &entry.asset_id,
            format_family: &entry.format_family,
            format_variant: &entry.format_variant,
            vendor: Some(vendor),
            width: mos_safe.width(),
            height: mos_safe.height(),
            frames: 1,
            input_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            input_sha256: Some(&entry.sha256),
        };

        let mut r_safe = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-safe",
                label: "libimg Safe",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_safe),
            SotaParityStatus::BitExact,
        );
        r_safe.output_sha256 = Some(safe_sha.clone());
        r_safe.exact_mismatches = Some(0);
        ctx.push_row(r_safe)?;

        if cfg!(feature = "simd") {
            let (st_simd, mos_simd) = time_op(w, r, ms, || {
                decode_raw_mosaic_1t(&bytes, &entry.format_family, &budget, true)
            })?;
            let simd_sha = sha256_u16_le(&mos_simd.samples);
            if simd_sha != safe_sha {
                bail!("RAW SIMD != safe mosaic sha256 on {aid}");
            }
            let mut r_simd = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-simd",
                    label: "libimg SIMD",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::IsolatedSimdAsm,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_simd),
                SotaParityStatus::BitExact,
            );
            r_simd.output_sha256 = Some(simd_sha);
            r_simd.exact_mismatches = Some(0);
            ctx.push_row(r_simd)?;
        }

        if mt > 1 {
            let (st_mt, mos_mt) = time_op(w, r, ms, || {
                decode_raw_mosaic_mt(&bytes, &entry.format_family, &simd_ctx, &exec)
            })?;
            let mt_sha = sha256_u16_le(&mos_mt.samples);
            if mt_sha != safe_sha {
                bail!("RAW {mt}T != safe mosaic sha256 on {aid}");
            }
            let (eng_id, eng_lbl, tier) = if cfg!(feature = "simd") {
                ("libimg-simd", "libimg SIMD", UnsafeTier::IsolatedSimdAsm)
            } else {
                ("libimg-safe", "libimg Safe", UnsafeTier::ForbidUnsafe)
            };
            let mut r_mt = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: eng_id,
                    label: eng_lbl,
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: tier,
                    methodology: SotaMethodology::InProcess,
                    threads: mt,
                },
                Some(st_mt),
                SotaParityStatus::BitExact,
            );
            r_mt.output_sha256 = Some(mt_sha);
            r_mt.exact_mismatches = Some(0);
            ctx.push_row(r_mt)?;
        }

        // Zero-pixel embedded RAW preview extraction (< 1 ms target).
        let prev_src = SliceSource::new(&bytes);
        let prev_probe = libimg::extract_raw_preview(&prev_src, &budget)?;
        let prev_inp = InputMeta {
            workload_id: "raw_preview_extract",
            ..inp
        };
        let prev_eng = EngineMeta {
            id: "libimg-preview-safe",
            label: "libimg RAW preview",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        };
        if let Some(prev) = prev_probe {
            let (st_p, _) = time_op(w, r, 10, || {
                Ok(libimg::extract_raw_preview(&prev_src, &budget)?)
            })?;
            let mut r_p =
                ctx.base_row(&prev_inp, &prev_eng, Some(st_p), SotaParityStatus::Verified);
            r_p.output_sha256 = Some(sha256_hex(&prev.bytes));
            r_p.notes = Some(format!(
                "zero-pixel {:?} preview ({} B)",
                prev.entry.kind,
                prev.bytes.len()
            ));
            ctx.push_row(r_p)?;
        } else {
            let mut r_p = ctx.base_row(&prev_inp, &prev_eng, None, SotaParityStatus::Unsupported);
            r_p.notes = Some("no embedded preview in container".to_string());
            ctx.push_row(r_p)?;
        }
    }
    Ok(())
}

// ============================================================================
// 4. Color Science Quality + Speed (Demosaic, DCP CC24, Highlights, CA, Sigmoid)
// ============================================================================

/// Standard IEC 61966-2-1 XYZ (D65) -> linear sRGB matrix (computed from D65 primaries).
const XYZ_D65_TO_SRGB: [[f32; 3]; 3] = [
    [3.240_454_2, -1.537_138_5, -0.498_531_4],
    [-0.969_266, 1.876_010_8, 0.041_556],
    [0.055_643_4, -0.204_025_9, 1.057_225_2],
];

/// Standard Bradford-adapted linear sRGB -> XYZ (D50) matrix.
const SRGB_TO_XYZ_D50: [[f32; 3]; 3] = [
    [0.436_074_7, 0.385_064_9, 0.143_080_4],
    [0.222_504_5, 0.716_878_6, 0.060_616_9],
    [0.013_932_2, 0.097_104_5, 0.714_173_3],
];

/// Published 24-patch ColorChecker Classic sRGB (D65, 0..255) reference values.
const CC24_SRGB: [[u8; 3]; 24] = [
    [115, 82, 68],
    [194, 150, 130],
    [98, 122, 157],
    [87, 108, 67],
    [133, 128, 177],
    [103, 189, 170],
    [214, 126, 44],
    [80, 91, 166],
    [193, 90, 99],
    [94, 60, 108],
    [157, 188, 64],
    [224, 163, 46],
    [56, 61, 150],
    [70, 148, 73],
    [175, 54, 60],
    [231, 199, 31],
    [187, 86, 149],
    [8, 133, 161],
    [243, 243, 242],
    [200, 200, 200],
    [160, 160, 160],
    [122, 122, 121],
    [85, 85, 85],
    [52, 52, 52],
];

fn synth_demosaic_chart(w: u32, h: u32, x: u32, y: u32) -> [f32; 3] {
    let fx = x as f32 / w as f32;
    let fy = y as f32 / h as f32;
    if x < w / 2 {
        let stripe = if y < h / 2 {
            if (x / 2).is_multiple_of(2) {
                0.85
            } else {
                0.15
            }
        } else if (y / 2).is_multiple_of(2) {
            0.85
        } else {
            0.15
        };
        [stripe, stripe, stripe]
    } else {
        let dx = (fx - 0.75) * 2.0;
        let dy = (fy - 0.5) * 2.0;
        let r2 = dx * dx + dy * dy;
        let zp = 0.5 + 0.35 * (r2 * 45.0).cos();
        [
            (zp * (0.9 + 0.1 * fx)).clamp(0.0, 1.0),
            zp.clamp(0.0, 1.0),
            (zp * (0.9 + 0.1 * fy)).clamp(0.0, 1.0),
        ]
    }
}

fn cfa_rgb_idx(pattern: CfaPattern, x: u32, y: u32) -> usize {
    if pattern == CfaPattern::XTrans6x6 {
        return XTransPattern::STANDARD.rgb_index_at(x as usize, y as usize);
    }
    match (y & 1, x & 1) {
        (0, 0) => 0,
        (1, 1) => 2,
        _ => 1,
    }
}

fn build_chart_mosaic(
    w: u32,
    h: u32,
    pattern: CfaPattern,
    mut f: impl FnMut(u32, u32) -> [f32; 3],
) -> Result<RawMosaicBuffer> {
    let mut samples = Vec::with_capacity((w as usize) * (h as usize));
    for y in 0..h {
        for x in 0..w {
            let rgb = f(x, y);
            let c = cfa_rgb_idx(pattern, x, y);
            samples.push((rgb[c].clamp(0.0, 1.0) * 16383.0).round() as u16);
        }
    }
    let bd = BitDepth::new(14)?;
    if pattern == CfaPattern::XTrans6x6 {
        Ok(RawMosaicBuffer::new_xtrans(
            w,
            h,
            XTransPattern::STANDARD,
            bd,
            samples,
        )?)
    } else {
        Ok(RawMosaicBuffer::new(w, h, pattern, bd, samples)?)
    }
}

fn score_demosaic_chart(w: u32, h: u32, got: &[[f32; 4]]) -> (f64, f64, f64, f64) {
    let m = 16u32;
    let (mut sq, mut n) = (0.0f64, 0u64);
    let (mut s_sq, mut s_n) = (0.0f64, 0u64);
    let (mut fc_sq, mut fc_n) = (0.0f64, 0u64);
    for y in m..h - m {
        for x in m..w - m {
            let gt = synth_demosaic_chart(w, h, x, y);
            let px = got[(y * w + x) as usize];
            let mut p_sq = 0.0f64;
            for c in 0..3 {
                let d = f64::from(px[c] - gt[c]);
                p_sq += d * d;
            }
            sq += p_sq;
            n += 3;
            let in_stripe = x + m < w / 2 && y.abs_diff(h / 2) >= m;
            if in_stripe {
                s_sq += p_sq;
                s_n += 3;
            }
            let drg = f64::from((px[0] - px[1]) - (gt[0] - gt[1]));
            let dbg = f64::from((px[2] - px[1]) - (gt[2] - gt[1]));
            fc_sq += drg * drg + dbg * dbg;
            fc_n += 2;
        }
    }
    let mse = sq / (n.max(1) as f64);
    let s_mse = s_sq / (s_n.max(1) as f64);
    let fc_rms = (fc_sq / (fc_n.max(1) as f64)).sqrt();
    (psnr_from_mse(mse), psnr_from_mse(s_mse), fc_rms, mse.sqrt())
}

fn export_chart_dng(
    dir: &Path,
    stem: &str,
    mosaic: &RawMosaicBuffer,
    write_gt: bool,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut meta = DngMetadata::from_mosaic(mosaic)?;
    meta.make = Some("libimg".to_string());
    meta.model = Some("SynthChart".to_string());
    meta.unique_camera_model = Some("libimg SynthChart".to_string());
    meta.black_level = Some([0.0; 4]);
    meta.white_level = Some([16383.0; 4]);
    meta.as_shot_neutral = Some([1.0, 1.0, 1.0]);
    meta.calibration_illuminant1 = Some(21);
    meta.color_matrix_1 = Some(XYZ_D65_TO_SRGB);
    let dng = encode_dng(mosaic, &meta, &DngWriteOptions::default())?;
    fs::write(dir.join(format!("{stem}.dng")), &dng)?;
    if write_gt {
        let (w, h) = (mosaic.width(), mosaic.height());
        let mut buf = Vec::with_capacity((w as usize) * (h as usize) * 12);
        for y in 0..h {
            for x in 0..w {
                for c in synth_demosaic_chart(w, h, x, y) {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        fs::write(dir.join(format!("{stem}.gt.f32")), &buf)?;
    }
    Ok(())
}

fn run_color_science(ctx: &mut SotaCtx, export_dir: Option<&Path>) -> Result<()> {
    let budget = large_budget();
    let w = ctx.protocol.color_warmup;
    let r = ctx.protocol.color_runs;
    let mt = ctx.protocol.mt_threads.max(1);
    let exec = RayonExecutor::new(mt as usize)?;

    // 4a. Bayer 512x512 demosaic chart
    let bayer = build_chart_mosaic(512, 512, CfaPattern::Rggb, |x, y| {
        synth_demosaic_chart(512, 512, x, y)
    })?;
    if let Some(dir) = export_dir {
        export_chart_dng(dir, "synth_bayer_512", &bayer, true)?;
    }
    let bayer_sha = sha256_u16_le(&bayer.samples);
    let bayer_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "demosaic_bayer_512",
        input_id: "synth_bayer_512",
        format_family: "dng",
        format_variant: "rggb_14bit_chart",
        vendor: None,
        width: 512,
        height: 512,
        frames: 1,
        input_bytes: 512 * 512 * 2,
        input_sha256: Some(&bayer_sha),
    };
    let bayer_algs = [
        (
            DemosaicAlgorithm::Bilinear,
            "libimg-bilinear",
            "libimg Bilinear",
            false,
        ),
        (
            DemosaicAlgorithm::MalvarHeCutler,
            "libimg-mhc",
            "libimg MHC",
            false,
        ),
        (
            DemosaicAlgorithm::Rcd,
            "libimg-rcd-safe",
            "libimg RCD (safe)",
            false,
        ),
        (
            DemosaicAlgorithm::Rcd,
            "libimg-rcd-simd",
            "libimg RCD (SIMD)",
            true,
        ),
        (
            DemosaicAlgorithm::Amaze,
            "libimg-amaze-safe",
            "libimg AMaZE (safe)",
            false,
        ),
        (
            DemosaicAlgorithm::Amaze,
            "libimg-amaze-simd",
            "libimg AMaZE (SIMD)",
            true,
        ),
        (
            DemosaicAlgorithm::DualRcdAmaze,
            "libimg-dual-safe",
            "libimg DualRcdAmaze (safe)",
            false,
        ),
        (
            DemosaicAlgorithm::DualRcdAmaze,
            "libimg-dual-simd",
            "libimg DualRcdAmaze (SIMD)",
            true,
        ),
    ];
    for (alg, id, label, simd) in bayer_algs {
        if simd && !cfg!(feature = "simd") {
            continue;
        }
        let (st, px) = time_op(w, r, 0, || {
            Ok(demosaic_bayer_with_simd(&bayer, alg, &budget, simd)?)
        })?;
        let (psnr, s_psnr, fc, rmse) = score_demosaic_chart(512, 512, &px);
        let mut row = ctx.base_row(
            &bayer_inp,
            &EngineMeta {
                id,
                label,
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: if simd {
                    UnsafeTier::IsolatedSimdAsm
                } else {
                    UnsafeTier::ForbidUnsafe
                },
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st),
            SotaParityStatus::Verified,
        );
        row.output_sha256 = Some(sha256_rgba_f32_le(&px));
        row.psnr_db = Some(psnr);
        row.stripe_psnr_db = Some(s_psnr);
        row.fc_rms = Some(fc);
        row.rmse = Some(rmse);
        ctx.push_row(row)?;
    }

    // 4b. X-Trans 516x516 demosaic chart
    let xtrans = build_chart_mosaic(516, 516, CfaPattern::XTrans6x6, |x, y| {
        synth_demosaic_chart(516, 516, x, y)
    })?;
    if let Some(dir) = export_dir {
        export_chart_dng(dir, "synth_xtrans_516", &xtrans, true)?;
    }
    let xt_sha = sha256_u16_le(&xtrans.samples);
    let xt_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "demosaic_xtrans_516",
        input_id: "synth_xtrans_516",
        format_family: "dng",
        format_variant: "xtrans_6x6_14bit_chart",
        vendor: Some("Fujifilm"),
        width: 516,
        height: 516,
        frames: 1,
        input_bytes: 516 * 516 * 2,
        input_sha256: Some(&xt_sha),
    };
    let mut mk_1t_sha = None;
    for (alg, id, label, thr) in [
        (
            DemosaicAlgorithm::XTransBilinear,
            "libimg-xtrans-bil",
            "libimg X-Trans Bilinear",
            1u32,
        ),
        (
            DemosaicAlgorithm::XTransDirectional,
            "libimg-xtrans-dir",
            "libimg X-Trans Directional",
            1u32,
        ),
        (
            DemosaicAlgorithm::XTransMarkesteijn,
            "libimg-xtrans-mk",
            "libimg XTransMarkesteijn",
            1u32,
        ),
        (
            DemosaicAlgorithm::XTransMarkesteijn,
            "libimg-xtrans-mk",
            "libimg XTransMarkesteijn",
            mt,
        ),
    ] {
        if alg == DemosaicAlgorithm::XTransMarkesteijn && thr == 1 && mk_1t_sha.is_some() {
            continue;
        }
        let (st, px) = time_op(w, r, 0, || {
            if thr > 1 {
                let run = |bands: &mut [&mut [f32]], task: &libimg::raw::RawF32BandTask<'_>| {
                    exec.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
                };
                Ok(demosaic_xtrans_with_bands(
                    &xtrans,
                    alg,
                    &budget,
                    false,
                    thr as usize,
                    Some(&run),
                )?)
            } else {
                Ok(demosaic_xtrans_with_bands(
                    &xtrans, alg, &budget, false, 1, None,
                )?)
            }
        })?;
        let out_sha = sha256_rgba_f32_le(&px);
        let parity = if alg == DemosaicAlgorithm::XTransMarkesteijn && thr == 1 {
            mk_1t_sha = Some(out_sha.clone());
            SotaParityStatus::Verified
        } else if alg == DemosaicAlgorithm::XTransMarkesteijn && thr > 1 {
            if mk_1t_sha.as_deref() != Some(out_sha.as_str()) {
                bail!("XTransMarkesteijn {thr}T != 1T on synth_xtrans_516");
            }
            SotaParityStatus::BitExact
        } else {
            SotaParityStatus::Verified
        };
        let (psnr, s_psnr, fc, rmse) = score_demosaic_chart(516, 516, &px);
        let mut row = ctx.base_row(
            &xt_inp,
            &EngineMeta {
                id,
                label,
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: thr,
            },
            Some(st),
            parity,
        );
        row.output_sha256 = Some(out_sha);
        row.psnr_db = Some(psnr);
        row.stripe_psnr_db = Some(s_psnr);
        row.fc_rms = Some(fc);
        row.rmse = Some(rmse);
        ctx.push_row(row)?;
    }

    // 4c. CC24 Dual-Illuminant Adobe DCP (6x4 patches of 64x64 = 384x256)
    let cc24 = build_chart_mosaic(384, 256, CfaPattern::Rggb, |x, y| {
        let idx = ((y / 64) * 6 + (x / 64)) as usize;
        let s = CC24_SRGB[idx.min(23)];
        [
            srgb_to_linear_f64(f64::from(s[0]) / 255.0) as f32,
            srgb_to_linear_f64(f64::from(s[1]) / 255.0) as f32,
            srgb_to_linear_f64(f64::from(s[2]) / 255.0) as f32,
        ]
    })?;
    if let Some(dir) = export_dir {
        export_chart_dng(dir, "synth_cc24_dcp", &cc24, false)?;
        fs::write(
            dir.join("synth_cc24_dcp.gt.json"),
            serde_json::to_string(&CC24_SRGB)?,
        )?;
    }
    let cc_sha = sha256_u16_le(&cc24.samples);
    let id_lut = HsvLut {
        hue_divs: 6,
        sat_divs: 2,
        val_divs: 1,
        encoding: HsvLutEncoding::Linear,
        data: vec![[0.0, 1.0, 1.0]; 12],
    };
    let id3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let dcp = DngCameraProfile {
        name: Some("sRGB Dual-Illuminant DCP".to_string()),
        calibration_illuminant1: 17,
        calibration_illuminant2: Some(21),
        color_matrix_1: XYZ_D65_TO_SRGB,
        color_matrix_2: Some(XYZ_D65_TO_SRGB),
        camera_calibration_1: Some(id3),
        camera_calibration_2: Some(id3),
        forward_matrix_1: Some(SRGB_TO_XYZ_D50),
        forward_matrix_2: Some(SRGB_TO_XYZ_D50),
        baseline_exposure: 0.0,
        hue_sat_map_1: Some(id_lut.clone()),
        hue_sat_map_2: Some(id_lut.clone()),
        look_table: Some(id_lut),
        tone_curve: Some(ProfileToneCurve::new(vec![[0.0, 0.0], [1.0, 1.0]])?),
        ..DngCameraProfile::default()
    };
    let cc_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "cc24_dcp",
        input_id: "synth_cc24_dcp",
        format_family: "dng",
        format_variant: "rggb_14bit_cc24_dcp",
        vendor: None,
        width: 384,
        height: 256,
        frames: 1,
        input_bytes: 384 * 256 * 2,
        input_sha256: Some(&cc_sha),
    };
    for (alg, id, label) in [
        (
            DemosaicAlgorithm::Amaze,
            "libimg-dcp-amaze",
            "libimg DCP + AMaZE",
        ),
        (DemosaicAlgorithm::Rcd, "libimg-dcp-rcd", "libimg DCP + RCD"),
    ] {
        let mut p = DevelopParams::from_mosaic(&cc24);
        p.algorithm = alg;
        p.as_shot_neutral = [1.0, 1.0, 1.0];
        p.smart_raw.dcp_profile = Some(Box::new(dcp.clone()));
        p.smart_raw.apply_profile_tone_curve = true;
        let (st, px) = time_op(w, r, 0, || {
            Ok(develop_raw_pixels_with_simd(
                &cc24,
                &p,
                &budget,
                cfg!(feature = "simd"),
            )?)
        })?;
        let (mut de_sum, mut de_max) = (0.0f64, 0.0f64);
        for (idx, ref_u8) in CC24_SRGB.iter().enumerate() {
            let py = (idx / 6) * 64 + 32;
            let px_x = (idx % 6) * 64 + 32;
            let mut acc = [0.0f64; 3];
            let mut cnt = 0.0f64;
            for dy in 0..16 {
                for dx in 0..16 {
                    let g = px[(py - 8 + dy) * 384 + (px_x - 8 + dx)];
                    acc[0] += f64::from(g[0]);
                    acc[1] += f64::from(g[1]);
                    acc[2] += f64::from(g[2]);
                    cnt += 1.0;
                }
            }
            let got_srgb = [
                linear_to_srgb_f64(acc[0] / cnt),
                linear_to_srgb_f64(acc[1] / cnt),
                linear_to_srgb_f64(acc[2] / cnt),
            ];
            let ref_srgb = [
                f64::from(ref_u8[0]) / 255.0,
                f64::from(ref_u8[1]) / 255.0,
                f64::from(ref_u8[2]) / 255.0,
            ];
            let de = ciede2000(srgb_to_lab(ref_srgb), srgb_to_lab(got_srgb));
            de_sum += de;
            de_max = de_max.max(de);
        }
        let mut row = ctx.base_row(
            &cc_inp,
            &EngineMeta {
                id,
                label,
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: if cfg!(feature = "simd") {
                    UnsafeTier::IsolatedSimdAsm
                } else {
                    UnsafeTier::ForbidUnsafe
                },
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st),
            SotaParityStatus::Verified,
        );
        row.de00_mean = Some(de_sum / 24.0);
        row.de00_max = Some(de_max);
        row.output_sha256 = Some(sha256_rgba_f32_le(&px));
        row.notes = Some("StdA/D65 ForwardMatrix + HueSatMap + LookTable + ToneCurve".to_string());
        ctx.push_row(row)?;
    }

    // 4d. Clipped highlight recovery (neutral 256x256 & warm sunset 128x128)
    for (case_id, side, tint) in [
        ("synth_hl_neutral_256", 256u32, [1.0f32, 1.0, 1.0]),
        ("synth_hl_warm_128", 128u32, [1.18f32, 1.0, 0.72]),
    ] {
        let wb = [2.0f32, 1.0, 1.6];
        let mut gt = Vec::with_capacity((side * side) as usize);
        let mut clipped = Vec::with_capacity((side * side) as usize);
        let mut mask = Vec::with_capacity((side * side) as usize);
        for y in 0..side {
            for x in 0..side {
                let dx = (x as f32 / side as f32) - 0.5;
                let dy = (y as f32 / side as f32) - 0.5;
                let dist = (dx * dx + dy * dy).sqrt();
                let lum = (1.42 - 1.9 * dist).clamp(0.25, 1.42);
                let g_px = [lum * tint[0], lum * tint[1], lum * tint[2], 1.0];
                let c_px = [
                    g_px[0].min(wb[0]),
                    g_px[1].min(wb[1]),
                    g_px[2].min(wb[2]),
                    1.0,
                ];
                mask.push(g_px[1] > wb[1] * 0.99);
                gt.push(g_px);
                clipped.push(c_px);
            }
        }
        let hl_inp = InputMeta {
            category: SotaCategory::ColorScience,
            workload_id: "highlight_recovery",
            input_id: case_id,
            format_family: "raw",
            format_variant: "rgba_f32_clipped_g",
            vendor: None,
            width: side,
            height: side,
            frames: 1,
            input_bytes: u64::from(side) * u64::from(side) * 16,
            input_sha256: None,
        };
        for (mode, id, label) in [
            (
                HighlightRecoveryMode::None,
                "libimg-hl-none",
                "libimg HL None",
            ),
            (
                HighlightRecoveryMode::Clip,
                "libimg-hl-clip",
                "libimg HL Clip",
            ),
            (
                HighlightRecoveryMode::ColorRatio,
                "libimg-hl-ratio",
                "libimg HL ColorRatio",
            ),
            (HighlightRecoveryMode::Lch, "libimg-hl-lch", "libimg HL LCH"),
            (
                HighlightRecoveryMode::Guided,
                "libimg-hl-guided",
                "libimg HL Guided",
            ),
        ] {
            let params = HighlightRecoveryParams {
                mode,
                threshold: 0.99,
                strength: 1.0,
            };
            let (st, out) = time_op(w, r, 0, || {
                let mut buf = clipped.clone();
                recover_highlights_rgba_f32_with_budget(side, side, &mut buf, wb, params, &budget)?;
                Ok(buf)
            })?;
            let (mut sq, mut cnt) = (0.0f64, 0u64);
            for i in 0..gt.len() {
                if mask[i] {
                    for c in 0..3 {
                        let d = f64::from(out[i][c] - gt[i][c]);
                        sq += d * d;
                        cnt += 1;
                    }
                }
            }
            let hl_rmse = (sq / (cnt.max(1) as f64)).sqrt();
            let mut row = ctx.base_row(
                &hl_inp,
                &EngineMeta {
                    id,
                    label,
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::ForbidUnsafe,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st),
                SotaParityStatus::Verified,
            );
            row.hl_rmse = Some(hl_rmse);
            row.rmse = Some(hl_rmse);
            row.psnr_db = Some(psnr_from_mse(hl_rmse * hl_rmse));
            ctx.push_row(row)?;
        }
    }

    // 4e. Lateral CA / Defringe (512x512) & Sigmoid tone-map (512x512)
    run_ca_and_sigmoid(ctx, &budget, w, r)?;

    // 4f. Real CC0 color science (sigma_fp & fuji_xt2)
    if !ctx.skip_real_assets {
        run_real_color_science(ctx, &budget, &exec, w, r, mt)?;
    }

    // 4g. Mudroom Part-2 pure-image primitives (Cull, LookProfile, SoftProof, Sharpen)
    run_mudroom_primitives(ctx, &budget, w, r)?;

    // 4h. M23 multi-camera RAW ingest & stateless pure-image Mudroom pipeline batch
    //     (placed in `color_science` so the 37-RAW `raw` matrix & fallback stay intact).
    run_m23_raw_ingest_and_pipeline(ctx, &budget, w, r)?;

    // 4i. M25 single-pair StyleProfile fit/apply & single-pass Geometry
    //     (dedicated `style_match_sota` workload & `libimg-*` engine IDs).
    run_m25_style_match_sota(ctx, &budget, w, r, 256)?;

    // 4j. M26 pure-image manipulation primitives: 16 MP PointwiseGradeChain +
    //     baked 65^3 LUT, 24 BlendModes + 10% mask-sparse tiled, and SpatialFx
    //     (dedicated `m26_*_sota` workloads & `libimg-m26-*` engine IDs).
    run_m26_ops_sota(
        ctx,
        &budget,
        M26OpsConfig {
            warmup: w.min(1),
            runs: r.clamp(1, 3),
            mt_threads: mt,
            side: 4096,
            blend24_side: 512,
            lut_size: 65,
        },
    )?;
    Ok(())
}

fn run_ca_and_sigmoid(ctx: &mut SotaCtx, budget: &ResourceBudget, w: u32, r: u32) -> Result<()> {
    let side = 512u32;
    let cx = (side as f32 - 1.0) * 0.5;
    let eval_luma = |x: f32, y: f32| -> f32 {
        let gx = ((x / 24.0).sin() * 6.0).tanh();
        let gy = ((y / 24.0).sin() * 6.0).tanh();
        (0.5 + 0.35 * gx * gy).clamp(0.05, 0.95)
    };
    let mut gt = Vec::with_capacity((side * side) as usize);
    let mut shifted = Vec::with_capacity((side * side) as usize);
    for y in 0..side {
        for x in 0..side {
            let (fx, fy) = (x as f32, y as f32);
            let g = eval_luma(fx, fy);
            let rc = eval_luma(cx + (fx - cx) / 1.003, cx + (fy - cx) / 1.003);
            let bc = eval_luma(cx + (fx - cx) / 0.997, cx + (fy - cx) / 0.997);
            gt.push([g, g, g, 1.0]);
            shifted.push([rc, g, bc, 1.0]);
        }
    }
    let ca_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "lateral_ca_defringe",
        input_id: "synth_ca_512",
        format_family: "raw",
        format_variant: "rgba_f32_ca_0.3pct",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: u64::from(side) * u64::from(side) * 16,
        input_sha256: None,
    };
    for (id, label, params) in [
        (
            "libimg-ca-off",
            "Uncorrected (ref)",
            DefringeParams::default(),
        ),
        (
            "libimg-ca-auto",
            "libimg Auto CA + Defringe",
            DefringeParams {
                strength: 0.5,
                auto_lateral_ca: true,
                ..DefringeParams::default()
            },
        ),
        (
            "libimg-ca-manual",
            "libimg Manual CA (±0.003)",
            DefringeParams {
                strength: 0.25,
                lateral_ca_red: 0.003,
                lateral_ca_blue: -0.003,
                ..DefringeParams::default()
            },
        ),
    ] {
        let (st, out) = time_op(w, r, 0, || {
            let mut buf = shifted.clone();
            defringe_rgba_f32(side, side, &mut buf, params, budget)?;
            Ok(buf)
        })?;
        let (mut sq, mut fc_sq, mut n) = (0.0f64, 0.0f64, 0u64);
        for y in 16..side - 16 {
            for x in 16..side - 16 {
                let i = (y * side + x) as usize;
                let (p, g) = (out[i], gt[i]);
                for c in 0..3 {
                    let d = f64::from(p[c] - g[c]);
                    sq += d * d;
                }
                let drg = f64::from(p[0] - p[1]);
                let dbg = f64::from(p[2] - p[1]);
                fc_sq += drg * drg + dbg * dbg;
                n += 1;
            }
        }
        let mse = sq / ((n * 3).max(1) as f64);
        let mut row = ctx.base_row(
            &ca_inp,
            &EngineMeta {
                id,
                label,
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st),
            if id == "libimg-ca-off" {
                SotaParityStatus::Reference
            } else {
                SotaParityStatus::Verified
            },
        );
        row.psnr_db = Some(psnr_from_mse(mse));
        row.fc_rms = Some((fc_sq / ((n * 2).max(1) as f64)).sqrt());
        row.rmse = Some(mse.sqrt());
        ctx.push_row(row)?;
    }

    let mut hdr = Vec::with_capacity((side * side) as usize);
    for y in 0..side {
        for x in 0..side {
            let u = (x as f32 / (side - 1) as f32) * 8.0;
            let v = 0.5 + 0.5 * (y as f32 / (side - 1) as f32);
            hdr.push([u * v, u, u * (1.5 - v), 1.0]);
        }
    }
    let sig_params = ToneMapRolloffParams {
        curve: ToneMapRolloffCurve::Sigmoid,
        ..ToneMapRolloffParams::default()
    };
    let (st_sig, out_sig) = time_op(w, r, 0, || {
        let mut buf = hdr.clone();
        libimg::ops::apply_tone_map_rolloff_rgba_f32(side, side, &mut buf, sig_params)?;
        Ok(buf)
    })?;
    let all_ok = out_sig
        .iter()
        .all(|p| p.iter().all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)));
    if !all_ok {
        bail!("Sigmoid tone-map produced non-finite or out-of-[0,1] sample");
    }
    let sig_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "tone_map_sigmoid",
        input_id: "synth_sigmoid_512",
        format_family: "raw",
        format_variant: "rgba_f32_hdr_0_8",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: u64::from(side) * u64::from(side) * 16,
        input_sha256: None,
    };
    let mut row_sig = ctx.base_row(
        &sig_inp,
        &EngineMeta {
            id: "libimg-sigmoid",
            label: "libimg Sigmoid",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_sig),
        SotaParityStatus::Verified,
    );
    row_sig.output_sha256 = Some(sha256_rgba_f32_le(&out_sig));
    row_sig.notes = Some("all samples finite in [0, 1]".to_string());
    ctx.push_row(row_sig)?;
    Ok(())
}

fn run_real_color_science(
    ctx: &mut SotaCtx,
    budget: &ResourceBudget,
    exec: &RayonExecutor,
    w: u32,
    r: u32,
    mt: u32,
) -> Result<()> {
    let Some((sig_entry, sig_bytes)) = ctx.try_load_asset("real_s1_sigma_fp_dng")? else {
        return Ok(());
    };
    let sig_dng = libimg::raw::decode_dng_with_simd(&sig_bytes, budget, cfg!(feature = "simd"))?;
    let sig_base = DevelopParams::from_dng_metadata(&sig_dng.metadata, None)?;
    let sig_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "real_develop_bayer",
        input_id: &sig_entry.asset_id,
        format_family: "dng",
        format_variant: &sig_entry.format_variant,
        vendor: Some("Sigma"),
        width: sig_dng.mosaic.width(),
        height: sig_dng.mosaic.height(),
        frames: 1,
        input_bytes: u64::try_from(sig_bytes.len()).unwrap_or(u64::MAX),
        input_sha256: Some(&sig_entry.sha256),
    };
    let simd_on = cfg!(feature = "simd");
    for (alg, id, label, full_w2) in [
        (
            DemosaicAlgorithm::Rcd,
            "libimg-rcd-simd",
            "libimg RCD (SIMD)",
            false,
        ),
        (
            DemosaicAlgorithm::Amaze,
            "libimg-amaze-simd",
            "libimg AMaZE (SIMD)",
            false,
        ),
        (
            DemosaicAlgorithm::DualRcdAmaze,
            "libimg-dual-simd",
            "libimg DualRcdAmaze (SIMD)",
            false,
        ),
        (
            DemosaicAlgorithm::Amaze,
            "libimg-amaze-sigmoid",
            "libimg AMaZE+Guided+Sigmoid",
            true,
        ),
    ] {
        let mut p = sig_base.clone();
        p.algorithm = alg;
        if full_w2 {
            p.smart_raw.highlight_recovery = HighlightRecoveryParams {
                mode: HighlightRecoveryMode::Guided,
                threshold: 0.99,
                strength: 1.0,
            };
            p.smart_raw.defringe = DefringeParams {
                strength: 0.4,
                ..DefringeParams::default()
            };
            p.smart_raw.tone_map = Some(RawToneMap::Rolloff(ToneMapRolloffParams {
                curve: ToneMapRolloffCurve::Sigmoid,
                ..ToneMapRolloffParams::default()
            }));
        }
        let (st, px) = time_op(w, r.clamp(1, 3), 0, || {
            Ok(develop_raw_pixels_with_simd(
                &sig_dng.mosaic,
                &p,
                budget,
                simd_on,
            )?)
        })?;
        let mut row = ctx.base_row(
            &sig_inp,
            &EngineMeta {
                id,
                label,
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: if simd_on {
                    UnsafeTier::IsolatedSimdAsm
                } else {
                    UnsafeTier::ForbidUnsafe
                },
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st),
            SotaParityStatus::Verified,
        );
        row.output_sha256 = Some(sha256_rgba_f32_le(&px));
        ctx.push_row(row)?;
    }

    let Some((xt_entry, xt_bytes)) = ctx.try_load_asset("real_s2_fuji_xt2_raf")? else {
        return Ok(());
    };
    let xt_raw = libimg::raw::decode_camera_raw_with_simd(&xt_bytes, budget, simd_on)?;
    let xt_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "real_demosaic_xtrans",
        input_id: &xt_entry.asset_id,
        format_family: "raf",
        format_variant: &xt_entry.format_variant,
        vendor: Some("Fujifilm"),
        width: xt_raw.mosaic.width(),
        height: xt_raw.mosaic.height(),
        frames: 1,
        input_bytes: u64::try_from(xt_bytes.len()).unwrap_or(u64::MAX),
        input_sha256: Some(&xt_entry.sha256),
    };
    let mut mk_sha = None;
    for (alg, id, label, thr) in [
        (
            DemosaicAlgorithm::XTransDirectional,
            "libimg-xtrans-dir",
            "libimg X-Trans Directional",
            1u32,
        ),
        (
            DemosaicAlgorithm::XTransMarkesteijn,
            "libimg-xtrans-mk",
            "libimg XTransMarkesteijn",
            1u32,
        ),
        (
            DemosaicAlgorithm::XTransMarkesteijn,
            "libimg-xtrans-mk",
            "libimg XTransMarkesteijn",
            mt,
        ),
    ] {
        if alg == DemosaicAlgorithm::XTransMarkesteijn && thr == 1 && mk_sha.is_some() {
            continue;
        }
        let (st, px) = time_op(w.min(1), r.clamp(1, 3), 0, || {
            if thr > 1 {
                let run = |bands: &mut [&mut [f32]], task: &libimg::raw::RawF32BandTask<'_>| {
                    exec.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
                };
                Ok(demosaic_xtrans_with_bands(
                    &xt_raw.mosaic,
                    alg,
                    budget,
                    false,
                    thr as usize,
                    Some(&run),
                )?)
            } else {
                Ok(demosaic_xtrans_with_bands(
                    &xt_raw.mosaic,
                    alg,
                    budget,
                    false,
                    1,
                    None,
                )?)
            }
        })?;
        let sha = sha256_rgba_f32_le(&px);
        let parity = if alg == DemosaicAlgorithm::XTransMarkesteijn && thr == 1 {
            mk_sha = Some(sha.clone());
            SotaParityStatus::Verified
        } else if alg == DemosaicAlgorithm::XTransMarkesteijn && thr > 1 {
            if mk_sha.as_deref() != Some(sha.as_str()) {
                bail!("fuji_xt2 XTransMarkesteijn {thr}T != 1T");
            }
            SotaParityStatus::BitExact
        } else {
            SotaParityStatus::Verified
        };
        let mut row = ctx.base_row(
            &xt_inp,
            &EngineMeta {
                id,
                label,
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: thr,
            },
            Some(st),
            parity,
        );
        row.output_sha256 = Some(sha);
        if parity == SotaParityStatus::BitExact {
            row.exact_mismatches = Some(0);
            row.notes = Some("bit-exact vs 1T".to_string());
        }
        ctx.push_row(row)?;
    }
    Ok(())
}

// ============================================================================
// 5. 2D-Tiled 50+ MP wgpu SmartRAW
// ============================================================================

#[cfg(feature = "wgpu")]
fn init_wgpu_backend(pref: SotaGpuBackend) -> Result<libimg::WgpuBackend> {
    let open = |backends, allow_fallback_adapter| {
        libimg::WgpuBackend::with_config(libimg::WgpuConfig {
            backends,
            allow_fallback_adapter,
            enable_timestamp_query: false,
            enable_mappable_primary_buffers: true,
        })
    };
    match pref {
        SotaGpuBackend::Auto => {
            #[cfg(target_os = "macos")]
            if let Ok(metal) = open(libimg::GpuBackendSelection::Metal, false) {
                return Ok(metal);
            }
            open(libimg::GpuBackendSelection::Primary, true)
                .context("initializing wgpu compute backend")
        }
        SotaGpuBackend::Primary => open(libimg::GpuBackendSelection::Primary, true)
            .context("initializing primary wgpu compute backend"),
        SotaGpuBackend::Metal => open(libimg::GpuBackendSelection::Metal, false)
            .context("initializing Apple Metal wgpu compute backend"),
        SotaGpuBackend::Vulkan => open(libimg::GpuBackendSelection::Vulkan, true)
            .context("initializing Vulkan wgpu compute backend"),
    }
}

#[cfg(feature = "wgpu")]
fn run_wgpu_tiled_synthetic(
    ctx: &mut SotaCtx,
    backend: &libimg::WgpuBackend,
    adapter_name: &str,
    budget: &ResourceBudget,
    w: u32,
    r: u32,
) -> Result<()> {
    let (sw, sh) = (252u32, 192u32);
    let xt = build_chart_mosaic(sw, sh, CfaPattern::XTrans6x6, |x, y| {
        synth_demosaic_chart(sw, sh, x, y)
    })?;
    let id3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let lut1 = HsvLut {
        hue_divs: 6,
        sat_divs: 2,
        val_divs: 1,
        encoding: HsvLutEncoding::Linear,
        data: vec![[3.0, 1.05, 1.0]; 12],
    };
    let lut2 = HsvLut {
        hue_divs: 6,
        sat_divs: 2,
        val_divs: 1,
        encoding: HsvLutEncoding::Srgb,
        data: vec![[-2.0, 1.08, 0.98]; 12],
    };
    let dcp = DngCameraProfile {
        name: Some("Synthetic Dual-Illuminant DCP".to_string()),
        calibration_illuminant1: 17,
        calibration_illuminant2: Some(21),
        color_matrix_1: XYZ_D65_TO_SRGB,
        color_matrix_2: Some(XYZ_D65_TO_SRGB),
        camera_calibration_1: Some(id3),
        camera_calibration_2: Some(id3),
        forward_matrix_1: Some(SRGB_TO_XYZ_D50),
        forward_matrix_2: Some(SRGB_TO_XYZ_D50),
        baseline_exposure: 0.25,
        hue_sat_map_1: Some(lut1.clone()),
        hue_sat_map_2: Some(lut1),
        look_table: Some(lut2),
        tone_curve: Some(ProfileToneCurve::new(vec![
            [0.0, 0.0],
            [0.25, 0.22],
            [0.75, 0.79],
            [1.0, 1.0],
        ])?),
        ..DngCameraProfile::default()
    };

    let cases = [
        (
            "synth_xtrans_directional",
            DemosaicAlgorithm::XTransDirectional,
            false,
        ),
        (
            "synth_xtrans_markesteijn",
            DemosaicAlgorithm::XTransMarkesteijn,
            false,
        ),
        (
            "synth_xtrans_markesteijn_dcp",
            DemosaicAlgorithm::XTransMarkesteijn,
            true,
        ),
    ];
    for (workload_id, algo, with_dcp) in cases {
        let mut p = DevelopParams::from_mosaic(&xt);
        p.algorithm = algo;
        if with_dcp {
            p.smart_raw.dcp_profile = Some(Box::new(dcp.clone()));
            p.smart_raw.apply_profile_tone_curve = true;
        }
        let untiled = libimg::develop_raw_wgpu_tiled(
            backend,
            &xt,
            &p,
            libimg::GpuTileConfig {
                max_tile_edge: Some(512),
                ..libimg::GpuTileConfig::default()
            },
            budget,
        )?;
        let (st_cpu, cpu_px) = time_op(w.min(1), r, 0, || {
            Ok(develop_raw_pixels_with_simd(
                &xt,
                &p,
                budget,
                cfg!(feature = "simd"),
            )?)
        })?;
        let (st_t, tiled) = time_op(w.min(1), r, 0, || {
            Ok(libimg::develop_raw_wgpu_tiled(
                backend,
                &xt,
                &p,
                libimg::GpuTileConfig {
                    max_tile_edge: Some(126),
                    ..libimg::GpuTileConfig::default()
                },
                budget,
            )?)
        })?;
        let (seam_max, _) = diff_rgba_f32(&tiled.pixels, &untiled.pixels);
        let (cpu_max, cpu_rmse) = diff_rgba_f32(&tiled.pixels, &cpu_px);
        let inp = InputMeta {
            category: SotaCategory::WgpuTiled,
            workload_id,
            input_id: "synth_xtrans_chart_252x192",
            format_family: "raw",
            format_variant: if with_dcp {
                "xtrans_14bit_dcp"
            } else {
                "xtrans_14bit"
            },
            vendor: None,
            width: sw,
            height: sh,
            frames: 1,
            input_bytes: u64::from(sw) * u64::from(sh) * 2,
            input_sha256: None,
        };
        ctx.push_row(ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-cpu-1t",
                label: "libimg CPU 1T (ref)",
                version: LIBIMG_VERSION,
                is_libimg: false,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_cpu),
            SotaParityStatus::Reference,
        ))?;
        let mut r_gpu = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-wgpu-tiled",
                label: "libimg wgpu 2D-Tiled",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::WgpuCompute,
                threads: 1,
            },
            Some(st_t),
            SotaParityStatus::WithinTol,
        );
        r_gpu.peak_vram_bytes = Some(tiled.telemetry.transfer.vram_peak_bytes);
        r_gpu.h2d_bytes = Some(tiled.telemetry.transfer.h2d_bytes);
        r_gpu.d2h_bytes = Some(tiled.telemetry.transfer.d2h_bytes);
        r_gpu.tile_count = u32::try_from(tiled.plan.tile_count).ok();
        r_gpu.tile_inner_px = Some(tiled.plan.inner_tile_w);
        r_gpu.tile_halo_px = Some(tiled.plan.halo);
        r_gpu.seam_max_err = Some(seam_max);
        r_gpu.max_abs_err = Some(cpu_max);
        r_gpu.rmse = Some(cpu_rmse);
        r_gpu.notes = Some(format!(
            "{adapter_name} ({}); unified_memory={}",
            backend.adapter_info().backend,
            backend.adapter_info().unified_memory
        ));
        ctx.push_row(r_gpu)?;
    }

    // M23 W2 GPU WGSL compute rows (cube_lut, icc_softproof, sharpen).
    // Keep `vram_cap_bytes: None` so the 51.1 MP capped-VRAM scoreboard fallback
    // (`wgHasCap` in `app.js`) remains intact when real RAWs are absent.
    let side = 512u32;
    let rgba_src = make_synth_p3_softproof_fixture(side);
    let rgba_bytes = u64::from(side) * u64::from(side) * 16;
    let cpu_eng = EngineMeta {
        id: "libimg-cpu-1t",
        label: "libimg CPU 1T (ref)",
        version: LIBIMG_VERSION,
        is_libimg: false,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let gpu_eng = EngineMeta {
        id: "libimg-wgpu-tiled",
        label: "libimg wgpu 2D-Tiled",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::WgpuCompute,
        threads: 1,
    };
    let untiled_cfg = libimg::GpuTileConfig {
        max_tile_edge: Some(side),
        ..libimg::GpuTileConfig::default()
    };
    let tiled_cfg = libimg::GpuTileConfig {
        max_tile_edge: Some(128),
        ..libimg::GpuTileConfig::default()
    };
    let adapter_tag = format!(
        "{adapter_name} ({}); unified_memory={}",
        backend.adapter_info().backend,
        backend.adapter_info().unified_memory
    );
    let push_wgpu_pair = |ctx: &mut SotaCtx,
                          inp: &InputMeta<'_>,
                          st_cpu: SampleStats,
                          st_gpu: SampleStats,
                          plan: &libimg::GpuTilePlan,
                          tel: &libimg::GpuStageTelemetry,
                          errs: (f64, f64, f64, String)|
     -> Result<()> {
        let parity = check_wgpu_parity_tol(inp.workload_id, inp.input_id, errs.0, errs.1, errs.2)?;
        ctx.push_row(ctx.base_row(inp, &cpu_eng, Some(st_cpu), SotaParityStatus::Reference))?;
        let mut r_gpu = ctx.base_row(inp, &gpu_eng, Some(st_gpu), parity);
        r_gpu.peak_vram_bytes = Some(tel.transfer.vram_peak_bytes);
        r_gpu.h2d_bytes = Some(tel.transfer.h2d_bytes);
        r_gpu.d2h_bytes = Some(tel.transfer.d2h_bytes);
        r_gpu.tile_count = u32::try_from(plan.tile_count).ok();
        r_gpu.tile_inner_px = Some(plan.inner_tile_w);
        r_gpu.tile_halo_px = Some(plan.halo);
        r_gpu.seam_max_err = Some(errs.0);
        r_gpu.max_abs_err = Some(errs.1);
        r_gpu.rmse = Some(errs.2);
        r_gpu.notes = Some(errs.3);
        ctx.push_row(r_gpu)
    };

    // (a) 17^3 3D .cube LUT (tetrahedral, sRGB, strength=0.85).
    let lut17 = make_synth_warm_cube_lut(17, budget)?;
    let lut_opts = libimg::LutApplyOptions {
        interpolation: libimg::ClutInterpolation::Tetrahedral,
        color_space: libimg::LutColorSpace::Srgb,
        strength: 0.85,
    };
    let mut lut_graph = libimg::wgpu::GpuGraph::new();
    lut_graph.cube_lut(libimg::GpuCubeLutParams::new(lut17.clone(), lut_opts));
    let lut_untiled = backend.run_graph_rgba_f32_tiled(
        (side, side),
        &rgba_src,
        &lut_graph,
        untiled_cfg,
        budget,
    )?;
    let (st_lut_cpu, lut_cpu) = time_op(w.min(1), r, 0, || {
        let mut buf = rgba_src.clone();
        lut17.apply_rgba_f32_with_options(&mut buf, lut_opts)?;
        Ok(buf)
    })?;
    let (st_lut_gpu, lut_tiled) = time_op(w.min(1), r, 0, || {
        Ok(backend.run_graph_rgba_f32_tiled(
            (side, side),
            &rgba_src,
            &lut_graph,
            tiled_cfg,
            budget,
        )?)
    })?;
    let (lut_seam, _) = diff_rgba_f32(&lut_tiled.pixels, &lut_untiled.pixels);
    let (lut_max, lut_rmse) = diff_rgba_f32(&lut_tiled.pixels, &lut_cpu);
    push_wgpu_pair(
        ctx,
        &InputMeta {
            category: SotaCategory::WgpuTiled,
            workload_id: "synth_cube_lut",
            input_id: "synth_rgba_f32_512x512",
            format_family: "rgba_f32",
            format_variant: "cube_3d_17_tetra_srgb",
            vendor: None,
            width: side,
            height: side,
            frames: 1,
            input_bytes: rgba_bytes,
            input_sha256: None,
        },
        st_lut_cpu,
        st_lut_gpu,
        &lut_tiled.plan,
        &lut_tiled.telemetry,
        (
            lut_seam,
            lut_max,
            lut_rmse,
            format!("{adapter_tag}; 17^3 tetrahedral sRGB strength=0.85 (hoisted upload)"),
        ),
    )?;

    // (b) Exact ICC v2/v4 soft-proof (Display P3 -> sRGB -> Display P3, BPC + OOG).
    let p3 = libimg::ops::ColorProfile::display_p3();
    let srgb = libimg::ops::ColorProfile::srgb();
    let sp_tf = libimg::SoftProofTransform::new(
        &p3,
        &srgb,
        &p3,
        libimg::SoftProofOptions::default(),
        budget,
    )?;
    let sp_params = libimg::GpuSoftProofParams::from_transform(&sp_tf, budget)?;
    let sp_untiled = backend.soft_proof_rgba_f32_tiled(
        (side, side),
        &rgba_src,
        &sp_params,
        untiled_cfg,
        budget,
    )?;
    let (st_sp_cpu, (sp_cpu, sp_rep)) = time_op(w.min(1), r, 0, || {
        let mut dst = vec![[0.0f32; 4]; rgba_src.len()];
        let rep = sp_tf.apply_rgba_f32(&rgba_src, &mut dst, false, budget)?;
        Ok((dst, rep))
    })?;
    let (st_sp_gpu, sp_tiled) = time_op(w.min(1), r, 0, || {
        Ok(backend.soft_proof_rgba_f32_tiled(
            (side, side),
            &rgba_src,
            &sp_params,
            tiled_cfg,
            budget,
        )?)
    })?;
    let (sp_seam, _) = diff_rgba_f32(&sp_tiled.pixels, &sp_untiled.pixels);
    let (sp_max, sp_rmse) = diff_rgba_f32(&sp_tiled.pixels, &sp_cpu);
    if sp_tiled.report.out_of_gamut_mask != sp_rep.out_of_gamut_mask {
        let mismatches = sp_tiled
            .report
            .out_of_gamut_mask
            .iter()
            .zip(&sp_rep.out_of_gamut_mask)
            .filter(|(a, b)| a != b)
            .count();
        bail!(
            "wgpu_tiled synth_icc_softproof out_of_gamut_mask mismatch: gpu_len={} cpu_len={} mismatches={mismatches}",
            sp_tiled.report.out_of_gamut_mask.len(),
            sp_rep.out_of_gamut_mask.len()
        );
    }
    push_wgpu_pair(
        ctx,
        &InputMeta {
            category: SotaCategory::WgpuTiled,
            workload_id: "synth_icc_softproof",
            input_id: "synth_p3_to_srgb_512x512",
            format_family: "rgba_f32",
            format_variant: "relcol_bpc_oog_mask",
            vendor: None,
            width: side,
            height: side,
            frames: 1,
            input_bytes: rgba_bytes,
            input_sha256: None,
        },
        st_sp_cpu,
        st_sp_gpu,
        &sp_tiled.plan,
        &sp_tiled.telemetry,
        (
            sp_seam,
            sp_max,
            sp_rmse,
            format!(
                "{adapter_tag}; oog={:.2}% max_dE76={:.2}",
                sp_rep.out_of_gamut_pct, sp_rep.max_gamut_delta_e
            ),
        ),
    )?;

    // (c) Shared-memory separable Gaussian output sharpen (Matte 300 PPI).
    let sh_opts = libimg::OutputSharpenOptions {
        media: libimg::PrintMedia::Matte,
        ..libimg::OutputSharpenOptions::default()
    };
    let sh_params = libimg::GpuSharpenParams::from_output_sharpen(&sh_opts)?;
    let sh_untiled =
        backend.sharpen_rgba_f32_tiled((side, side), &rgba_src, sh_params, untiled_cfg, budget)?;
    let (st_sh_cpu, sh_cpu) = time_op(w.min(1), r, 0, || {
        let mut buf = rgba_src.clone();
        libimg::sharpen_for_output_rgba_f32(side, side, &mut buf, &sh_opts, budget)?;
        Ok(buf)
    })?;
    let (st_sh_gpu, sh_tiled) =
        time_op(w.min(1), r, 0, || {
            Ok(backend.sharpen_rgba_f32_tiled(
                (side, side),
                &rgba_src,
                sh_params,
                tiled_cfg,
                budget,
            )?)
        })?;
    let (sh_seam, _) = diff_rgba_f32(&sh_tiled.pixels, &sh_untiled.pixels);
    let (sh_max, sh_rmse) = diff_rgba_f32(&sh_tiled.pixels, &sh_cpu);
    let (sig, gain) = sh_opts.resolved_kernel_params();
    push_wgpu_pair(
        ctx,
        &InputMeta {
            category: SotaCategory::WgpuTiled,
            workload_id: "synth_sharpen",
            input_id: "synth_matte_300ppi_512x512",
            format_family: "rgba_f32",
            format_variant: "output_luma_matte_300ppi",
            vendor: None,
            width: side,
            height: side,
            frames: 1,
            input_bytes: rgba_bytes,
            input_sha256: None,
        },
        st_sh_cpu,
        st_sh_gpu,
        &sh_tiled.plan,
        &sh_tiled.telemetry,
        (
            sh_seam,
            sh_max,
            sh_rmse,
            format!(
                "{adapter_tag}; sigma={sig:.2}px strength={gain:.2} halo={}",
                sh_params.halo_radius()
            ),
        ),
    )?;

    // (d)-(e) M24 W2 fused GPU RgbaF32 mega-pipeline rows (rgba_mega & sharpen_mega).
    // Uses dedicated `libimg-wgpu-mega-*` engine IDs so the historical `wgpu-vs-cpu`
    // (`libimg-wgpu-tiled` vs `libimg-cpu-1t`) scoreboard denominator stays unchanged.
    let mega_cpu_eng = EngineMeta {
        id: "libimg-wgpu-mega-cpu-ref",
        label: "libimg CPU 1T (mega ref)",
        version: LIBIMG_VERSION,
        is_libimg: false,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let mega_tiled_eng = EngineMeta {
        id: "libimg-wgpu-mega-tiled",
        label: "libimg wgpu Mega 2D-Tiled",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::WgpuCompute,
        threads: 1,
    };
    let mega_ws_eng = EngineMeta {
        id: "libimg-wgpu-mega-ws",
        label: "libimg wgpu Mega Workspace",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::WgpuCompute,
        threads: 1,
    };
    let pre_gain = [1.06f32, 1.01, 0.96, 1.0];
    let pre_bias = [0.01f32, 0.0, -0.005, 0.0];
    let post_gain = [0.99f32, 1.0, 1.01, 1.0];
    let post_bias = [0.0f32, 0.0, 0.0, 0.0];
    let op_pre = libimg::GpuOpChainParams {
        gain_bias: Some((pre_gain, pre_bias)),
        clamp: Some(([0.0; 4], [1.0; 4])),
        ..libimg::GpuOpChainParams::identity()
    };
    let op_post = libimg::GpuOpChainParams {
        gain_bias: Some((post_gain, post_bias)),
        clamp: Some(([0.0; 4], [1.0; 4])),
        ..libimg::GpuOpChainParams::identity()
    };
    let apply_gb_clamp = |buf: &mut [[f32; 4]], g: [f32; 4], b: [f32; 4]| {
        for px in buf.iter_mut() {
            for c in 0..4 {
                px[c] = (px[c] * g[c] + b[c]).clamp(0.0, 1.0);
            }
        }
    };
    let push_mega_rows = |ctx: &mut SotaCtx,
                          inp: &InputMeta<'_>,
                          graph: &libimg::wgpu::GpuGraph,
                          st_cpu: SampleStats,
                          cpu_px: &[[f32; 4]],
                          desc: &str|
     -> Result<()> {
        let untiled = backend.run_graph_rgba_f32_tiled(
            (side, side),
            &rgba_src,
            graph,
            untiled_cfg,
            budget,
        )?;
        let (st_tiled, tiled) = time_op(w.min(1), r, 0, || {
            Ok(backend.run_graph_rgba_f32_tiled(
                (side, side),
                &rgba_src,
                graph,
                tiled_cfg,
                budget,
            )?)
        })?;
        let (t_seam, _) = diff_rgba_f32(&tiled.pixels, &untiled.pixels);
        let (t_max, t_rmse) = diff_rgba_f32(&tiled.pixels, cpu_px);
        let t_parity = check_wgpu_parity_tol(inp.workload_id, inp.input_id, t_seam, t_max, t_rmse)?;

        let mut ws = backend.create_graph_workspace();
        let _ = backend.run_graph_rgba_f32_in_workspace(
            &mut ws,
            (side, side),
            &rgba_src,
            graph,
            budget,
        )?;
        let (st_ws, ws_out) = time_op(w.min(1), r, 0, || {
            Ok(backend.run_graph_rgba_f32_in_workspace(
                &mut ws,
                (side, side),
                &rgba_src,
                graph,
                budget,
            )?)
        })?;
        let (ws_seam, _) = diff_rgba_f32(&ws_out.pixels, &untiled.pixels);
        let (ws_max, ws_rmse) = diff_rgba_f32(&ws_out.pixels, cpu_px);
        let ws_parity =
            check_wgpu_parity_tol(inp.workload_id, inp.input_id, ws_seam, ws_max, ws_rmse)?;

        ctx.push_row(ctx.base_row(
            inp,
            &mega_cpu_eng,
            Some(st_cpu),
            SotaParityStatus::Reference,
        ))?;

        let mut r_t = ctx.base_row(inp, &mega_tiled_eng, Some(st_tiled), t_parity);
        r_t.peak_vram_bytes = Some(tiled.telemetry.transfer.vram_peak_bytes);
        r_t.h2d_bytes = Some(tiled.telemetry.transfer.h2d_bytes);
        r_t.d2h_bytes = Some(tiled.telemetry.transfer.d2h_bytes);
        r_t.tile_count = u32::try_from(tiled.plan.tile_count).ok();
        r_t.tile_inner_px = Some(tiled.plan.inner_tile_w);
        r_t.tile_halo_px = Some(tiled.plan.halo);
        r_t.seam_max_err = Some(t_seam);
        r_t.max_abs_err = Some(t_max);
        r_t.rmse = Some(t_rmse);
        r_t.notes = Some(format!(
            "{adapter_tag}; {desc}; dispatches={} readbacks={}",
            tiled.telemetry.transfer.compute_dispatches, tiled.telemetry.transfer.readback_count
        ));
        ctx.push_row(r_t)?;

        let mut r_ws = ctx.base_row(inp, &mega_ws_eng, Some(st_ws), ws_parity);
        r_ws.peak_vram_bytes = Some(ws_out.telemetry.transfer.vram_peak_bytes);
        r_ws.h2d_bytes = Some(ws_out.telemetry.transfer.h2d_bytes);
        r_ws.d2h_bytes = Some(ws_out.telemetry.transfer.d2h_bytes);
        r_ws.tile_count = Some(1);
        r_ws.tile_inner_px = Some(side);
        r_ws.tile_halo_px = Some(0);
        r_ws.seam_max_err = Some(ws_seam);
        r_ws.max_abs_err = Some(ws_max);
        r_ws.rmse = Some(ws_rmse);
        r_ws.notes = Some(format!(
            "{adapter_tag}; {desc}; warm workspace dispatches={} readbacks={} reserved={} B",
            ws_out.telemetry.transfer.compute_dispatches,
            ws_out.telemetry.transfer.readback_count,
            ws.reserved_bytes()
        ));
        ctx.push_row(r_ws)
    };

    let mut mega_pw = libimg::wgpu::GpuGraph::new();
    mega_pw
        .opchain(op_pre)
        .cube_lut(libimg::GpuCubeLutParams::new(lut17.clone(), lut_opts))
        .soft_proof(sp_params);
    let (st_mpw_cpu, mpw_cpu) = time_op(w.min(1), r, 0, || {
        let mut buf = rgba_src.clone();
        apply_gb_clamp(&mut buf, pre_gain, pre_bias);
        lut17.apply_rgba_f32_with_options(&mut buf, lut_opts)?;
        let mut dst = vec![[0.0f32; 4]; buf.len()];
        let _ = sp_tf.apply_rgba_f32(&buf, &mut dst, false, budget)?;
        Ok(dst)
    })?;
    push_mega_rows(
        ctx,
        &InputMeta {
            category: SotaCategory::WgpuTiled,
            workload_id: "synth_mega_pointwise",
            input_id: "synth_rgba_f32_512x512",
            format_family: "rgba_f32",
            format_variant: "opchain_lut17_softproof_fused",
            vendor: None,
            width: side,
            height: side,
            frames: 1,
            input_bytes: rgba_bytes,
            input_sha256: None,
        },
        &mega_pw,
        st_mpw_cpu,
        &mpw_cpu,
        "rgba_mega (OpChain+CubeLut17+SoftProof)",
    )?;

    let mut mega_sh = libimg::wgpu::GpuGraph::new();
    mega_sh
        .opchain(op_pre)
        .cube_lut(libimg::GpuCubeLutParams::new(lut17.clone(), lut_opts))
        .sharpen(sh_params)
        .opchain(op_post);
    let (st_msh_cpu, msh_cpu) = time_op(w.min(1), r, 0, || {
        let mut buf = rgba_src.clone();
        apply_gb_clamp(&mut buf, pre_gain, pre_bias);
        lut17.apply_rgba_f32_with_options(&mut buf, lut_opts)?;
        libimg::sharpen_for_output_rgba_f32(side, side, &mut buf, &sh_opts, budget)?;
        apply_gb_clamp(&mut buf, post_gain, post_bias);
        Ok(buf)
    })?;
    push_mega_rows(
        ctx,
        &InputMeta {
            category: SotaCategory::WgpuTiled,
            workload_id: "synth_mega_sharpen",
            input_id: "synth_rgba_f32_512x512",
            format_family: "rgba_f32",
            format_variant: "opchain_lut17_sharpen_opchain_fused",
            vendor: None,
            width: side,
            height: side,
            frames: 1,
            input_bytes: rgba_bytes,
            input_sha256: None,
        },
        &mega_sh,
        st_msh_cpu,
        &msh_cpu,
        "rgba_mega+sharpen_mega (OpChain+CubeLut17+Sharpen+OpChain)",
    )?;
    Ok(())
}

#[cfg(feature = "wgpu")]
fn crop_mosaic(
    src: &RawMosaicBuffer,
    x0: u32,
    y0: u32,
    cw: u32,
    ch: u32,
) -> Result<RawMosaicBuffer> {
    let sw = src.width() as usize;
    let mut out = Vec::with_capacity((cw as usize) * (ch as usize));
    for y in 0..ch as usize {
        let row = (y0 as usize + y) * sw + x0 as usize;
        out.extend_from_slice(&src.samples[row..row + cw as usize]);
    }
    let pat = src.pattern()?;
    let bd = BitDepth::new(14)?;
    if pat == CfaPattern::XTrans6x6 {
        Ok(RawMosaicBuffer::new_xtrans(
            cw,
            ch,
            src.xtrans_pattern().unwrap_or(XTransPattern::STANDARD),
            bd,
            out,
        )?)
    } else {
        Ok(RawMosaicBuffer::new(cw, ch, pat, bd, out)?)
    }
}

fn diff_rgba_f32(a: &[[f32; 4]], b: &[[f32; 4]]) -> (f64, f64) {
    if a.len() != b.len() {
        return (f64::NAN, f64::NAN);
    }
    let mut max_d = 0.0f64;
    let mut sq = 0.0f64;
    let mut n = 0u64;
    for (pa, pb) in a.iter().zip(b.iter()) {
        for c in 0..4 {
            let d = f64::from((pa[c] - pb[c]).abs());
            if d > max_d || d.is_nan() {
                max_d = d;
            }
            sq += d * d;
            n += 1;
        }
    }
    (max_d, (sq / (n.max(1) as f64)).sqrt())
}

#[cfg(any(feature = "wgpu", test))]
fn check_wgpu_parity_tol(
    workload_id: &str,
    input_id: &str,
    seam_max_err: f64,
    max_abs_err: f64,
    rmse: f64,
) -> Result<SotaParityStatus> {
    if (0.0..=1e-6).contains(&seam_max_err)
        && (0.0..=1e-4).contains(&max_abs_err)
        && rmse.is_finite()
        && rmse >= 0.0
    {
        Ok(SotaParityStatus::WithinTol)
    } else {
        bail!(
            "wgpu_tiled {workload_id} ({input_id}) exceeded parity tolerance: seam_max_err={seam_max_err:.3e} (<= 1e-6), max_abs_err={max_abs_err:.3e} (<= 1e-4), rmse={rmse:.3e}"
        );
    }
}

#[cfg(feature = "wgpu")]
fn run_wgpu_tiled(ctx: &mut SotaCtx) -> Result<()> {
    let backend = init_wgpu_backend(ctx.gpu_backend)?;
    let adapter_name = backend.adapter_info().adapter.clone();
    let budget = large_budget();
    let w = ctx.protocol.wgpu_warmup;
    let r = ctx.protocol.wgpu_runs;
    run_wgpu_tiled_synthetic(ctx, &backend, &adapter_name, &budget, w, r)?;
    run_m25_wgpu_style_geom(ctx, &backend, &adapter_name, &budget, w, r)?;
    run_m26_wgpu_ops(ctx, &backend, &adapter_name, &budget, w, r)?;
    if ctx.skip_real_assets {
        return Ok(());
    }
    let mib = 1024u64 * 1024;
    let sigmoid = Some(RawToneMap::Rolloff(ToneMapRolloffParams {
        curve: ToneMapRolloffCurve::Sigmoid,
        ..ToneMapRolloffParams::default()
    }));

    let Some((gfx_entry, gfx_bytes)) = ctx.try_load_asset("real_s3_fuji_gfx50s_raf")? else {
        return Ok(());
    };
    let gfx_raw =
        libimg::raw::decode_camera_raw_with_simd(&gfx_bytes, &budget, cfg!(feature = "simd"))?;
    let gfx_base = DevelopParams::from_camera_raw_metadata(&gfx_raw.metadata, None)?;
    let gfx_w = gfx_raw.mosaic.width();
    let gfx_h = gfx_raw.mosaic.height();

    let mut p_mhc = gfx_base.clone();
    p_mhc.algorithm = DemosaicAlgorithm::MalvarHeCutler;
    p_mhc.smart_raw.tone_map = sigmoid;

    let mut p_rcd = gfx_base.clone();
    p_rcd.algorithm = DemosaicAlgorithm::Rcd;
    p_rcd.smart_raw.hot_pixel = HotPixelParams {
        threshold: 0.15,
        strength: 1.0,
        suppress_dead: true,
    };
    p_rcd.smart_raw.defringe = DefringeParams {
        strength: 0.5,
        lateral_ca_red: 0.002,
        lateral_ca_blue: -0.002,
        ..DefringeParams::default()
    };
    p_rcd.smart_raw.tone_map = sigmoid;

    let mut p_dual = gfx_base.clone();
    p_dual.algorithm = DemosaicAlgorithm::DualRcdAmaze;
    p_dual.smart_raw.hot_pixel = HotPixelParams {
        threshold: 0.15,
        strength: 1.0,
        suppress_dead: true,
    };
    p_dual.smart_raw.highlight_recovery = HighlightRecoveryParams {
        mode: HighlightRecoveryMode::Guided,
        threshold: 0.99,
        strength: 1.0,
    };
    p_dual.smart_raw.defringe = DefringeParams {
        strength: 0.5,
        auto_lateral_ca: true,
        ..DefringeParams::default()
    };
    p_dual.smart_raw.tone_map = sigmoid;

    for (wl, params, vram_cap, run_cpu) in [
        ("mhc_sigmoid", &p_mhc, 128 * mib, true),
        ("hp_rcd_defringe_sigmoid", &p_rcd, 192 * mib, true),
        ("dual_full_w2", &p_dual, 128 * mib, false),
    ] {
        let inp = InputMeta {
            category: SotaCategory::WgpuTiled,
            workload_id: wl,
            input_id: &gfx_entry.asset_id,
            format_family: "raf",
            format_variant: &gfx_entry.format_variant,
            vendor: Some("Fujifilm"),
            width: gfx_w,
            height: gfx_h,
            frames: 1,
            input_bytes: u64::try_from(gfx_bytes.len()).unwrap_or(u64::MAX),
            input_sha256: Some(&gfx_entry.sha256),
        };
        let cpu_ref = if run_cpu {
            let (st_cpu, px) = time_op(0, 1, 0, || {
                Ok(develop_raw_pixels_with_simd(
                    &gfx_raw.mosaic,
                    params,
                    &budget,
                    false,
                )?)
            })?;
            let mut r_cpu = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-cpu-1t",
                    label: "libimg CPU 1T (ref)",
                    version: LIBIMG_VERSION,
                    is_libimg: false,
                    unsafe_tier: UnsafeTier::ForbidUnsafe,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_cpu),
                SotaParityStatus::Reference,
            );
            r_cpu.notes =
                Some("1T scalar CPU reference (vs multi-threaded wgpu adapter)".to_string());
            ctx.push_row(r_cpu)?;
            Some(px)
        } else {
            None
        };

        let tile_cfg = libimg::GpuTileConfig {
            max_tile_edge: Some(1024),
            max_padded_edge: None,
            max_tile_vram_bytes: Some(vram_cap),
        };
        // Warmup + parity/finiteness verification pass (kept outside the timed GPU loop).
        let mut max_d = 0.0f64;
        let mut sq = 0.0f64;
        let mut n = 0u64;
        let mut all_fin = true;
        let (plan, tel) = libimg::develop_raw_wgpu_tiled_stream(
            &backend,
            &gfx_raw.mosaic,
            params,
            tile_cfg,
            &budget,
            |rect, tile| {
                if let Some(ref cref) = cpu_ref {
                    let tw = rect.width as usize;
                    for ty in 0..rect.height as usize {
                        let base = (rect.y as usize + ty) * (gfx_w as usize) + rect.x as usize;
                        for tx in 0..tw {
                            let g = tile[ty * tw + tx];
                            let c = cref[base + tx];
                            for k in 0..4 {
                                let d = f64::from((g[k] - c[k]).abs());
                                if d > max_d {
                                    max_d = d;
                                }
                                sq += d * d;
                                n += 1;
                            }
                        }
                    }
                } else {
                    for g in tile {
                        for &v in g {
                            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                                all_fin = false;
                            }
                        }
                    }
                }
                Ok(())
            },
        )?;
        let rmse = if n > 0 { (sq / n as f64).sqrt() } else { 0.0 };
        let (st_gpu, ()) = time_op(w.saturating_sub(1), r, 0, || {
            let _ = libimg::develop_raw_wgpu_tiled_stream(
                &backend,
                &gfx_raw.mosaic,
                params,
                tile_cfg,
                &budget,
                |_rect, tile| {
                    black_box(tile);
                    Ok(())
                },
            )?;
            Ok(())
        })?;
        if !all_fin || tel.transfer.vram_peak_bytes > vram_cap || tel.transfer.vram_live_bytes != 0
        {
            bail!(
                "wgpu tiled check failed on {wl}: fin={all_fin} peak={} cap={vram_cap} live={}",
                tel.transfer.vram_peak_bytes,
                tel.transfer.vram_live_bytes
            );
        }
        let mut r_gpu = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-wgpu-tiled",
                label: "libimg wgpu 2D-Tiled",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::WgpuCompute,
                threads: 1,
            },
            Some(st_gpu),
            if cpu_ref.is_some() {
                SotaParityStatus::WithinTol
            } else {
                SotaParityStatus::Verified
            },
        );
        r_gpu.peak_vram_bytes = Some(tel.transfer.vram_peak_bytes);
        r_gpu.vram_cap_bytes = Some(vram_cap);
        r_gpu.h2d_bytes = Some(tel.transfer.h2d_bytes);
        r_gpu.d2h_bytes = Some(tel.transfer.d2h_bytes);
        r_gpu.tile_count = u32::try_from(plan.tile_count).ok();
        r_gpu.tile_inner_px = Some(plan.inner_tile_w);
        r_gpu.tile_halo_px = Some(plan.halo);
        if cpu_ref.is_some() {
            r_gpu.max_abs_err = Some(max_d);
            r_gpu.rmse = Some(rmse);
        }
        r_gpu.notes = Some(format!(
            "{adapter_name}; {}x{} tiles, est_vram={} B",
            plan.tiles_x, plan.tiles_y, plan.estimated_peak_vram_bytes
        ));
        ctx.push_row(r_gpu)?;
    }

    // 1024x768 zero-seam crops (GFX50S Bayer + X-T2 X-Trans)
    let gfx_crop = crop_mosaic(&gfx_raw.mosaic, 2048, 2048, 1024, 768)?;
    let mut p_am = gfx_base.clone();
    p_am.algorithm = DemosaicAlgorithm::Amaze;
    let mut p_rcd_only = gfx_base.clone();
    p_rcd_only.algorithm = DemosaicAlgorithm::Rcd;
    for (wl, params, edge) in [
        ("crop_rcd", &p_rcd_only, 251u32),
        ("crop_amaze", &p_am, 251u32),
        ("crop_dual_full_w2", &p_dual, 256u32),
    ] {
        let untiled = libimg::develop_raw_wgpu_tiled(
            &backend,
            &gfx_crop,
            params,
            libimg::GpuTileConfig {
                max_tile_edge: Some(2048),
                ..libimg::GpuTileConfig::default()
            },
            &budget,
        )?;
        let (st_cpu, cpu_px) = time_op(0, 1, 0, || {
            Ok(develop_raw_pixels_with_simd(
                &gfx_crop, params, &budget, false,
            )?)
        })?;
        let (st_t, tiled) = time_op(w.min(1), r, 0, || {
            Ok(libimg::develop_raw_wgpu_tiled(
                &backend,
                &gfx_crop,
                params,
                libimg::GpuTileConfig {
                    max_tile_edge: Some(edge),
                    ..libimg::GpuTileConfig::default()
                },
                &budget,
            )?)
        })?;
        let (seam_max, _) = diff_rgba_f32(&tiled.pixels, &untiled.pixels);
        let (cpu_max, cpu_rmse) = diff_rgba_f32(&tiled.pixels, &cpu_px);
        let inp = InputMeta {
            category: SotaCategory::WgpuTiled,
            workload_id: wl,
            input_id: "gfx50s_crop_1024x768",
            format_family: "raf",
            format_variant: "bayer_14bit_crop",
            vendor: Some("Fujifilm"),
            width: 1024,
            height: 768,
            frames: 1,
            input_bytes: 1024 * 768 * 2,
            input_sha256: None,
        };
        let r_cpu = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-cpu-1t",
                label: "libimg CPU 1T (ref)",
                version: LIBIMG_VERSION,
                is_libimg: false,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_cpu),
            SotaParityStatus::Reference,
        );
        ctx.push_row(r_cpu)?;
        let mut r_gpu = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-wgpu-tiled",
                label: "libimg wgpu 2D-Tiled",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::WgpuCompute,
                threads: 1,
            },
            Some(st_t),
            SotaParityStatus::WithinTol,
        );
        r_gpu.peak_vram_bytes = Some(tiled.telemetry.transfer.vram_peak_bytes);
        r_gpu.h2d_bytes = Some(tiled.telemetry.transfer.h2d_bytes);
        r_gpu.d2h_bytes = Some(tiled.telemetry.transfer.d2h_bytes);
        r_gpu.tile_count = u32::try_from(tiled.plan.tile_count).ok();
        r_gpu.tile_inner_px = Some(tiled.plan.inner_tile_w);
        r_gpu.tile_halo_px = Some(tiled.plan.halo);
        r_gpu.seam_max_err = Some(seam_max);
        r_gpu.max_abs_err = Some(cpu_max);
        r_gpu.rmse = Some(cpu_rmse);
        r_gpu.notes = Some(format!("{adapter_name}; seam vs untiled GPU"));
        ctx.push_row(r_gpu)?;
    }

    let Some((_xt_entry, xt_bytes)) = ctx.try_load_asset("real_s2_fuji_xt2_raf")? else {
        return Ok(());
    };
    let xt_raw =
        libimg::raw::decode_camera_raw_with_simd(&xt_bytes, &budget, cfg!(feature = "simd"))?;
    let xt_crop = crop_mosaic(&xt_raw.mosaic, 1800, 1200, 1024, 768)?;
    let mut p_xt = DevelopParams::from_camera_raw_metadata(&xt_raw.metadata, None)?;
    p_xt.algorithm = DemosaicAlgorithm::XTransBilinear;
    p_xt.smart_raw.hot_pixel = p_dual.smart_raw.hot_pixel;
    p_xt.smart_raw.highlight_recovery = p_dual.smart_raw.highlight_recovery;
    p_xt.smart_raw.defringe = p_dual.smart_raw.defringe;
    p_xt.smart_raw.tone_map = sigmoid;
    let untiled = libimg::develop_raw_wgpu_tiled(
        &backend,
        &xt_crop,
        &p_xt,
        libimg::GpuTileConfig {
            max_tile_edge: Some(2048),
            ..libimg::GpuTileConfig::default()
        },
        &budget,
    )?;
    let (st_cpu, cpu_px) = time_op(0, 1, 0, || {
        Ok(develop_raw_pixels_with_simd(
            &xt_crop, &p_xt, &budget, false,
        )?)
    })?;
    let (st_t, tiled) = time_op(w.min(1), r, 0, || {
        Ok(libimg::develop_raw_wgpu_tiled(
            &backend,
            &xt_crop,
            &p_xt,
            libimg::GpuTileConfig {
                max_tile_edge: Some(252),
                ..libimg::GpuTileConfig::default()
            },
            &budget,
        )?)
    })?;
    let (seam_max, _) = diff_rgba_f32(&tiled.pixels, &untiled.pixels);
    let (cpu_max, cpu_rmse) = diff_rgba_f32(&tiled.pixels, &cpu_px);
    let xt_inp = InputMeta {
        category: SotaCategory::WgpuTiled,
        workload_id: "crop_xtrans_full_w2",
        input_id: "fuji_xt2_crop_1024x768",
        format_family: "raf",
        format_variant: "xtrans_14bit_crop",
        vendor: Some("Fujifilm"),
        width: 1024,
        height: 768,
        frames: 1,
        input_bytes: 1024 * 768 * 2,
        input_sha256: None,
    };
    ctx.push_row(ctx.base_row(
        &xt_inp,
        &EngineMeta {
            id: "libimg-cpu-1t",
            label: "libimg CPU 1T (ref)",
            version: LIBIMG_VERSION,
            is_libimg: false,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_cpu),
        SotaParityStatus::Reference,
    ))?;
    let mut r_xt = ctx.base_row(
        &xt_inp,
        &EngineMeta {
            id: "libimg-wgpu-tiled",
            label: "libimg wgpu 2D-Tiled",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::WgpuCompute,
            threads: 1,
        },
        Some(st_t),
        SotaParityStatus::WithinTol,
    );
    r_xt.peak_vram_bytes = Some(tiled.telemetry.transfer.vram_peak_bytes);
    r_xt.h2d_bytes = Some(tiled.telemetry.transfer.h2d_bytes);
    r_xt.d2h_bytes = Some(tiled.telemetry.transfer.d2h_bytes);
    r_xt.tile_count = u32::try_from(tiled.plan.tile_count).ok();
    r_xt.tile_inner_px = Some(tiled.plan.inner_tile_w);
    r_xt.tile_halo_px = Some(tiled.plan.halo);
    r_xt.seam_max_err = Some(seam_max);
    r_xt.max_abs_err = Some(cpu_max);
    r_xt.rmse = Some(cpu_rmse);
    r_xt.notes = Some(format!("{adapter_name}; 6x6 X-Trans seam vs untiled GPU"));
    ctx.push_row(r_xt)?;
    Ok(())
}

#[cfg(not(feature = "wgpu"))]
fn run_wgpu_tiled(_ctx: &mut SotaCtx) -> Result<()> {
    bail!("wgpu_tiled category requires `libimg-bench` compiled with `--features wgpu`")
}

// ============================================================================
// 6. Pure-Image Burst HDR & Denoise RAW Merge
// ============================================================================

fn lcg_signed(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn burst_scene_rgb(x: u32, y: u32, w: u32, h: u32) -> ([f32; 3], bool) {
    let u = x as f32 / w.max(1) as f32;
    let v = y as f32 / h.max(1) as f32;
    let dx = u - 0.72;
    let dy = v - 0.28;
    if dx * dx + dy * dy < 0.025 {
        return ([4.2, 3.6, 2.4], true);
    }
    if u < 0.45 && v > 0.55 {
        return ([0.025, 0.035, 0.030], false);
    }
    let wave = 0.08 * (u * 29.0).sin() * (v * 23.0).cos();
    (
        [
            (0.18 + 0.35 * u + wave).clamp(0.02, 0.80),
            (0.22 + 0.30 * v - 0.5 * wave).clamp(0.02, 0.80),
            (0.15 + 0.25 * (1.0 - u) + 0.7 * wave).clamp(0.02, 0.80),
        ],
        false,
    )
}

struct BurstCase<'a> {
    input_id: &'a str,
    workload_id: &'a str,
    variant: &'a str,
    width: u32,
    height: u32,
    pattern: CfaPattern,
    evs: &'a [f32],
    align_shift: u32,
    with_ghost: bool,
}

fn run_burst_hdr(ctx: &mut SotaCtx) -> Result<()> {
    let budget = large_budget();
    let w = ctx.protocol.burst_warmup;
    let r = ctx.protocol.burst_runs;
    let black = [512.0f32; 4];
    let white = [16383.0f32; 4];
    let cases = [
        BurstCase {
            input_id: "synth_burst_bayer_1024x768",
            workload_id: "burst_1f_ref",
            variant: "rggb_14bit_1f",
            width: 1024,
            height: 768,
            pattern: CfaPattern::Rggb,
            evs: &[0.0],
            align_shift: 0,
            with_ghost: false,
        },
        BurstCase {
            input_id: "synth_burst_bayer_1024x768",
            workload_id: "burst_3f_hdr",
            variant: "rggb_14bit_3ev",
            width: 1024,
            height: 768,
            pattern: CfaPattern::Rggb,
            evs: &[0.0, -3.0, 2.0],
            align_shift: 0,
            with_ghost: false,
        },
        BurstCase {
            input_id: "synth_burst_bayer_1024x768",
            workload_id: "burst_5f_align_ghost",
            variant: "rggb_14bit_5ev_aligned",
            width: 1024,
            height: 768,
            pattern: CfaPattern::Rggb,
            evs: &[0.0, -3.0, -1.5, 1.0, 2.0],
            align_shift: 8,
            with_ghost: true,
        },
        BurstCase {
            input_id: "synth_burst_bayer_1024x768",
            workload_id: "burst_8f_denoise",
            variant: "rggb_14bit_8f_0ev",
            width: 1024,
            height: 768,
            pattern: CfaPattern::Rggb,
            evs: &[0.0; 8],
            align_shift: 0,
            with_ghost: false,
        },
        BurstCase {
            input_id: "synth_burst_xtrans_1020x768",
            workload_id: "burst_3f_hdr",
            variant: "xtrans_14bit_3ev",
            width: 1020,
            height: 768,
            pattern: CfaPattern::XTrans6x6,
            evs: &[0.0, -3.0, 2.0],
            align_shift: 0,
            with_ghost: false,
        },
        BurstCase {
            input_id: "synth_burst_bayer_2048x1536",
            workload_id: "burst_3f_hdr",
            variant: "rggb_14bit_3ev_3mp",
            width: 2048,
            height: 1536,
            pattern: CfaPattern::Rggb,
            evs: &[0.0, -3.0, 2.0],
            align_shift: 0,
            with_ghost: false,
        },
    ];

    for case in &cases {
        if ctx.skip_real_assets && case.width > 1024 {
            continue;
        }
        let mut mosaics = Vec::with_capacity(case.evs.len());
        let mut rng = 0x2026_1228_u64;
        let bd = BitDepth::new(14)?;
        for (fi, &ev) in case.evs.iter().enumerate() {
            let gain = ev.exp2();
            let shift = if case.align_shift > 0 && fi == 2 {
                4i32
            } else {
                0i32
            };
            let mut samples = Vec::with_capacity((case.width * case.height) as usize);
            for y in 0..case.height {
                let sy = (y as i32 - shift).clamp(0, case.height as i32 - 1) as u32;
                for x in 0..case.width {
                    let sx = (x as i32 - shift).clamp(0, case.width as i32 - 1) as u32;
                    let (mut rgb, _) = burst_scene_rgb(sx, sy, case.width, case.height);
                    if case.with_ghost
                        && fi == 3
                        && (200..280).contains(&x)
                        && (200..280).contains(&y)
                    {
                        rgb = [0.92, 0.12, 0.88];
                    }
                    let c = cfa_rgb_idx(case.pattern, x, y);
                    let noise = lcg_signed(&mut rng) * 0.012;
                    let lin = (rgb[c] * gain + noise).clamp(0.0, 1.0);
                    let dn = (black[0] + lin * (white[0] - black[0]))
                        .round()
                        .clamp(0.0, 16383.0) as u16;
                    samples.push(dn);
                }
            }
            let mos = if case.pattern == CfaPattern::XTrans6x6 {
                RawMosaicBuffer::new_xtrans(
                    case.width,
                    case.height,
                    XTransPattern::STANDARD,
                    bd,
                    samples,
                )?
            } else {
                RawMosaicBuffer::new(case.width, case.height, case.pattern, bd, samples)?
            };
            mosaics.push(mos);
        }

        let frames: Vec<BurstFrame<'_>> = mosaics
            .iter()
            .zip(case.evs.iter())
            .map(|(m, &ev)| BurstFrame {
                mosaic: m,
                exposure_ev: ev,
                black_level: black,
                white_level: white,
            })
            .collect();
        let opts = BurstMergeOptions {
            reference_index: 0,
            read_noise: 0.008,
            shot_noise: 0.0005,
            max_align_shift: case.align_shift,
            ..BurstMergeOptions::default()
        };
        let (st, merged) = time_op(w, r, 0, || Ok(merge_raw_burst(&frames, &opts, &budget)?))?;
        let (mut sdr_sq, mut sdr_n) = (0.0f64, 0u64);
        let (mut hl_sq, mut hl_n) = (0.0f64, 0u64);
        for y in 16..case.height - 16 {
            for x in 16..case.width - 16 {
                let (rgb, is_hl) = burst_scene_rgb(x, y, case.width, case.height);
                let c = cfa_rgb_idx(case.pattern, x, y);
                let d = f64::from(merged.samples[(y * case.width + x) as usize] - rgb[c]);
                if is_hl {
                    hl_sq += d * d;
                    hl_n += 1;
                } else {
                    sdr_sq += d * d;
                    sdr_n += 1;
                }
            }
        }
        let sdr_mse = sdr_sq / (sdr_n.max(1) as f64);
        let hl_rmse = (hl_sq / (hl_n.max(1) as f64)).sqrt();
        let n_frames = u32::try_from(case.evs.len()).unwrap_or(1);
        let inp = InputMeta {
            category: SotaCategory::BurstHdr,
            workload_id: case.workload_id,
            input_id: case.input_id,
            format_family: "raw",
            format_variant: case.variant,
            vendor: (case.pattern == CfaPattern::XTrans6x6).then_some("Fujifilm"),
            width: case.width,
            height: case.height,
            frames: n_frames,
            input_bytes: u64::from(case.width) * u64::from(case.height) * 2 * u64::from(n_frames),
            input_sha256: None,
        };
        let mut row = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-burst-safe",
                label: "libimg Burst HDR",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st),
            if n_frames == 1 {
                SotaParityStatus::Reference
            } else {
                SotaParityStatus::Verified
            },
        );
        row.output_sha256 = Some(sha256_f32_le(&merged.samples));
        row.psnr_db = Some(psnr_from_mse(sdr_mse));
        row.rmse = Some(sdr_mse.sqrt());
        row.hl_rmse = Some(hl_rmse);
        row.notes = Some(format!(
            "recovered_hl={}/{} ghost_rej={} max_scene={:.2}",
            merged.stats.recovered_highlight_pixels,
            merged.stats.clipped_ref_pixels,
            merged.stats.ghost_rejected_samples,
            merged.stats.max_scene_value
        ));
        ctx.push_row(row)?;
    }

    // Compact self-contained sub-pixel Burst HDR case (CPU + optional wgpu 2D-tiled).
    run_burst_hdr_subpixel(ctx, &budget, w.min(1), r)?;
    Ok(())
}

fn run_burst_hdr_subpixel(
    ctx: &mut SotaCtx,
    budget: &ResourceBudget,
    w: u32,
    r: u32,
) -> Result<()> {
    let (bw, bh) = (192u32, 128u32);
    let bd = BitDepth::new(14)?;
    let black = [512.0f32; 4];
    let white = [16383.0f32; 4];
    let shifts = [
        (0.0f32, 0.0f32, 0.0f32),
        (1.5, -0.75, -2.0),
        (-0.5, 1.25, 1.0),
    ];
    let scene = |fx: f32, fy: f32, c: usize| -> (f32, bool) {
        let base = 0.25
            + 0.18 * (fx * 0.11).sin() * (fy * 0.09).cos()
            + 0.08 * ((fx + fy) * 0.05).cos()
            + [0.05, 0.0, -0.03][c];
        let is_hl = (fx - 96.0).hypot(fy - 64.0) < 18.0;
        let hl = if is_hl { 1.6 } else { 0.0 };
        ((base + hl).max(0.0), is_hl)
    };
    let score_burst = |samples: &[f32]| -> (f64, f64, f64) {
        let (mut sdr_sq, mut sdr_n) = (0.0f64, 0u64);
        let (mut hl_sq, mut hl_n) = (0.0f64, 0u64);
        for y in 8..bh - 8 {
            for x in 8..bw - 8 {
                let c = cfa_rgb_idx(CfaPattern::Rggb, x, y);
                let (gt, is_hl) = scene(x as f32, y as f32, c);
                let d = f64::from(samples[(y * bw + x) as usize] - gt);
                if is_hl {
                    hl_sq += d * d;
                    hl_n += 1;
                } else {
                    sdr_sq += d * d;
                    sdr_n += 1;
                }
            }
        }
        let sdr_mse = sdr_sq / (sdr_n.max(1) as f64);
        (
            psnr_from_mse(sdr_mse),
            sdr_mse.sqrt(),
            (hl_sq / (hl_n.max(1) as f64)).sqrt(),
        )
    };
    let mut mosaics = Vec::with_capacity(shifts.len());
    for &(dx, dy, ev) in &shifts {
        let gain = ev.exp2();
        let mut samples = Vec::with_capacity((bw * bh) as usize);
        for y in 0..bh {
            let fy = y as f32 - dy;
            for x in 0..bw {
                let fx = x as f32 - dx;
                let c = cfa_rgb_idx(CfaPattern::Rggb, x, y);
                let (val, _) = scene(fx, fy, c);
                let v = (val * gain).clamp(0.0, 1.0);
                samples.push((512.0 + v * (16383.0 - 512.0)).round() as u16);
            }
        }
        mosaics.push(RawMosaicBuffer::new(bw, bh, CfaPattern::Rggb, bd, samples)?);
    }
    let frames: Vec<BurstFrame<'_>> = mosaics
        .iter()
        .zip(shifts.iter())
        .map(|(m, &(_, _, ev))| BurstFrame {
            mosaic: m,
            exposure_ev: ev,
            black_level: black,
            white_level: white,
        })
        .collect();
    let opts = BurstMergeOptions {
        max_align_shift: 4,
        subpixel_align: true,
        read_noise: 0.004,
        shot_noise: 0.0005,
        ..BurstMergeOptions::default()
    };
    let (st_cpu, cpu_out) = time_op(w, r, 0, || Ok(merge_raw_burst(&frames, &opts, budget)?))?;
    let inp = InputMeta {
        category: SotaCategory::BurstHdr,
        workload_id: "burst_3f_subpixel_hdr",
        input_id: "synth_burst_bayer_192x128",
        format_family: "raw",
        format_variant: "rggb_14bit_3ev_subpixel",
        vendor: None,
        width: bw,
        height: bh,
        frames: 3,
        input_bytes: u64::from(bw) * u64::from(bh) * 2 * 3,
        input_sha256: None,
    };
    let mut cpu_row = ctx.base_row(
        &inp,
        &EngineMeta {
            id: "libimg-burst-subpixel",
            label: "libimg Burst HDR Sub-Pixel (CPU)",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_cpu),
        SotaParityStatus::Verified,
    );
    let (cpu_psnr, cpu_rmse, cpu_hl_rmse) = score_burst(&cpu_out.samples);
    cpu_row.output_sha256 = Some(sha256_f32_le(&cpu_out.samples));
    cpu_row.psnr_db = Some(cpu_psnr);
    cpu_row.rmse = Some(cpu_rmse);
    cpu_row.hl_rmse = Some(cpu_hl_rmse);
    cpu_row.notes = Some(format!("shifts={:?}", cpu_out.stats.frame_shifts_f32));
    ctx.push_row(cpu_row)?;

    #[cfg(feature = "wgpu")]
    if let Ok(backend) = init_wgpu_backend(ctx.gpu_backend) {
        let (st_gpu, (gpu_out, tel, (tx, ty))) = time_op(w, r, 0, || {
            Ok(libimg::merge_raw_burst_wgpu_tiled(
                &backend,
                &frames,
                &opts,
                libimg::GpuTileConfig {
                    max_tile_edge: Some(96),
                    ..libimg::GpuTileConfig::default()
                },
                budget,
            )?)
        })?;
        let mut max_d = 0.0f64;
        let mut sq = 0.0f64;
        for (&a, &b) in gpu_out.samples.iter().zip(cpu_out.samples.iter()) {
            let d = f64::from(a - b).abs();
            max_d = max_d.max(d);
            sq += d * d;
        }
        let rmse = (sq / (cpu_out.samples.len().max(1) as f64)).sqrt();
        let mut gpu_row = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-burst-wgpu-subpixel",
                label: "libimg Burst HDR Sub-Pixel (wgpu)",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::WgpuCompute,
                threads: 1,
            },
            Some(st_gpu),
            SotaParityStatus::WithinTol,
        );
        gpu_row.peak_vram_bytes = Some(tel.transfer.vram_peak_bytes);
        gpu_row.h2d_bytes = Some(tel.transfer.h2d_bytes);
        gpu_row.d2h_bytes = Some(tel.transfer.d2h_bytes);
        gpu_row.tile_count = Some(tx * ty);
        let (gpu_psnr, gpu_rmse, gpu_hl_rmse) = score_burst(&gpu_out.samples);
        gpu_row.output_sha256 = Some(sha256_f32_le(&gpu_out.samples));
        gpu_row.psnr_db = Some(gpu_psnr);
        gpu_row.hl_rmse = Some(gpu_hl_rmse);
        gpu_row.max_abs_err = Some(max_d);
        gpu_row.rmse = Some(gpu_rmse);
        gpu_row.notes = Some(format!(
            "{} ({}); cpu_rmse={rmse:.3e}; shifts={:?}",
            backend.adapter_info().adapter,
            backend.adapter_info().backend,
            gpu_out.stats.frame_shifts_f32
        ));
        ctx.push_row(gpu_row)?;
    }
    Ok(())
}

// ============================================================================
// 7. M21 Wave 4 SOTA Workloads (EXR DWAA/DWAB, UltraHDR, JXL VarDCT, Mudroom)
// ============================================================================

fn srgb_oetf_byte(lin: f32) -> u8 {
    let x = lin.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn make_synth_sdr_hdr_pair(
    w: u32,
    h: u32,
    boost_max: f32,
    ch_weights: [f32; 3],
) -> Result<(DecodedImage, DecodedImage)> {
    let mut sdr_spec = libimg::ImageSpec::new(w, h, libimg::PixelFormat::RGB8)?;
    sdr_spec.color.primaries = libimg::Primaries::Srgb;
    sdr_spec.color.transfer = libimg::TransferFn::Srgb;
    let mut hdr_spec = libimg::ImageSpec::new(w, h, libimg::PixelFormat::RGBA_F32)?;
    hdr_spec.color.primaries = libimg::Primaries::Srgb;
    hdr_spec.color.transfer = libimg::TransferFn::Linear;

    let n = (w as usize) * (h as usize);
    let mut sdr_bytes = Vec::with_capacity(n * 3);
    let mut hdr_bytes = Vec::with_capacity(n * 16);
    for y in 0..h {
        let v = (y as f32) / ((h - 1).max(1) as f32);
        for x in 0..w {
            let u = (x as f32) / ((w - 1).max(1) as f32);
            let sr = 0.06 + 0.72 * u + 0.08 * (u * 8.0).sin().abs();
            let sg = 0.06 + 0.64 * v + 0.08 * ((u + v) * 6.0).cos().abs();
            let sb = 0.08 + 0.54 * (0.5 * (u + (1.0 - v)));
            let span = (boost_max - 1.0) * (u * v);
            let gr = 1.0 + span * ch_weights[0];
            let gg = 1.0 + span * ch_weights[1];
            let gb = 1.0 + span * ch_weights[2];
            sdr_bytes.extend_from_slice(&[
                srgb_oetf_byte(sr),
                srgb_oetf_byte(sg),
                srgb_oetf_byte(sb),
            ]);
            for c in [sr * gr, sg * gg, sb * gb, 1.0f32] {
                hdr_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    let caps = libimg::DecodeCapabilities::default();
    Ok((
        DecodedImage::new(sdr_spec, caps, sdr_bytes)?,
        DecodedImage::new(hdr_spec, caps, hdr_bytes)?,
    ))
}

fn rgba_f32_rgb_rmse_psnr(a: &[u8], b: &[u8], peak: f64) -> (f64, f64) {
    let mut sq = 0.0f64;
    let mut cnt = 0u64;
    for (pa, pb) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
        for c in 0..3 {
            let o = c * 4;
            let va = f32::from_le_bytes([pa[o], pa[o + 1], pa[o + 2], pa[o + 3]]);
            let vb = f32::from_le_bytes([pb[o], pb[o + 1], pb[o + 2], pb[o + 3]]);
            if va.is_finite() && vb.is_finite() {
                let d = f64::from(va - vb);
                sq += d * d;
                cnt += 1;
            }
        }
    }
    let rmse = (sq / (cnt.max(1) as f64)).sqrt();
    let psnr = if rmse <= 1e-12 {
        120.0
    } else {
        (20.0 * (peak.max(1e-6) / rmse).log10()).clamp(0.0, 120.0)
    };
    (rmse, psnr)
}

fn run_exr_dwa_and_ultrahdr(ctx: &mut SotaCtx) -> Result<()> {
    use libimg::codec::{
        AvifEncodeOptions, ExrCompression, JpegEncodeOptions, JpegSubsampling, decode_auto,
        decode_exr,
    };
    let budget = large_budget();
    let w = ctx.protocol.codec_warmup.min(1);
    let r = ctx.protocol.codec_runs.clamp(1, 7);

    // 7a. OpenEXR DWAA (32-scanline) & DWAB (256-scanline) encode + decode.
    let (exr_stem, exr_src, exr_peak) = if !ctx.skip_real_assets
        && let Some((_entry, bytes)) = ctx.try_load_asset("real_s1_goldengate_exr")?
    {
        let dec = decode_exr(&bytes, &budget)?;
        let mut peak = 1.0f32;
        for px in dec.data.as_chunks::<16>().0 {
            for c in 0..3 {
                let o = c * 4;
                let v = f32::from_le_bytes([px[o], px[o + 1], px[o + 2], px[o + 3]]);
                if v.is_finite() && v > peak {
                    peak = v;
                }
            }
        }
        ("real_s1_goldengate", dec, f64::from(peak.min(65_504.0)))
    } else {
        let (_, hdr) = make_synth_sdr_hdr_pair(512, 512, 4.0, [1.0, 1.0, 1.0])?;
        ("synth_hdr_512x512", hdr, 4.0)
    };
    let dwa_eng = EngineMeta {
        id: "libimg-dwa-safe",
        label: "libimg EXR DWA (safe)",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let dwa_opts = libimg::ExrDwaOptions::default();
    for (comp, tag, variant) in [
        (ExrCompression::Dwaa, "dwaa", "dwaa_32_huff_q45"),
        (ExrCompression::Dwab, "dwab", "dwab_256_huff_q45"),
    ] {
        let input_id = format!("{exr_stem}_{tag}");
        let (st_enc, encoded) = time_op(w, r, 0, || {
            Ok(libimg::encode_exr_dwa_with_budget(
                &exr_src.spec,
                &exr_src.data,
                comp,
                dwa_opts,
                &budget,
            )?)
        })?;
        let enc_sha = sha256_hex(&encoded);
        let (st_dec, decoded) = time_op(w, r, 0, || Ok(decode_exr(&encoded, &budget)?))?;
        let (rmse, psnr) = rgba_f32_rgb_rmse_psnr(&exr_src.data, &decoded.data, exr_peak);

        let enc_inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "exr_dwa_encode",
            input_id: &input_id,
            format_family: "exr",
            format_variant: variant,
            vendor: None,
            width: exr_src.spec.width,
            height: exr_src.spec.height,
            frames: 1,
            input_bytes: u64::try_from(exr_src.data.len()).unwrap_or(u64::MAX),
            input_sha256: None,
        };
        let mut r_enc = ctx.base_row(&enc_inp, &dwa_eng, Some(st_enc), SotaParityStatus::Verified);
        r_enc.output_sha256 = Some(enc_sha.clone());
        r_enc.rmse = Some(rmse);
        r_enc.psnr_db = Some(psnr);
        r_enc.notes = Some(format!(
            "encoded {} B (ratio {:.2}x vs raw RGBA_F32, level=45)",
            encoded.len(),
            (exr_src.data.len() as f64) / (encoded.len().max(1) as f64)
        ));
        ctx.push_row(r_enc)?;

        let dec_inp = InputMeta {
            workload_id: "exr_dwa_decode",
            input_bytes: u64::try_from(encoded.len()).unwrap_or(u64::MAX),
            input_sha256: Some(&enc_sha),
            ..enc_inp
        };
        let mut r_dec = ctx.base_row(&dec_inp, &dwa_eng, Some(st_dec), SotaParityStatus::Verified);
        r_dec.output_sha256 = Some(sha256_hex(&decoded.data));
        r_dec.rmse = Some(rmse);
        r_dec.psnr_db = Some(psnr);
        r_dec.notes = Some(format!(
            "lossy DCT + lossless RLE alpha (peak={exr_peak:.2})"
        ));
        ctx.push_row(r_dec)?;
    }

    // 7b. ISO/TS 21496-1 UltraHDR gain-map encode + decode/reconstruct (JPEG, AVIF, JXL).
    let uhdr_eng = EngineMeta {
        id: "libimg-ultrahdr-safe",
        label: "libimg UltraHDR (safe)",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let uhdr_mc_eng = EngineMeta {
        id: "libimg-ultrahdr-mc-safe",
        label: "libimg UltraHDR 3ch (safe)",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let gm_opts = libimg::GainMapComputeOptions::default();
    let gm_mc_opts = libimg::GainMapComputeOptions {
        multichannel: true,
        ..libimg::GainMapComputeOptions::default()
    };
    let (sdr_lg, hdr_lg) = make_synth_sdr_hdr_pair(1024, 768, 4.0, [1.0, 1.0, 1.0])?;
    let (sdr_sm, hdr_sm) = make_synth_sdr_hdr_pair(512, 384, 4.0, [1.0, 1.0, 1.0])?;
    let (sdr_mc_lg, hdr_mc_lg) = make_synth_sdr_hdr_pair(1024, 768, 4.0, [1.0, 0.45, 0.15])?;
    let (sdr_mc_sm, hdr_mc_sm) = make_synth_sdr_hdr_pair(512, 384, 4.0, [1.0, 0.45, 0.15])?;
    let jpg_opts = libimg::UltraHdrJpegOptions {
        base: JpegEncodeOptions {
            quality: 90,
            subsampling: JpegSubsampling::S420,
        },
        gain_map: JpegEncodeOptions {
            quality: 90,
            subsampling: JpegSubsampling::S420,
        },
        metadata: libimg::UltraHdrMetadataMode::Iso21496AndXmp,
    };
    let avif_opts = libimg::UltraHdrAvifOptions {
        base: AvifEncodeOptions {
            quality: 88.0,
            speed: 10,
            ..AvifEncodeOptions::default()
        },
        gain_map: AvifEncodeOptions {
            quality: 88.0,
            speed: 10,
            ..AvifEncodeOptions::default()
        },
        include_xmp: false,
    };

    let (st_je, jpg_bytes) = time_op(w, r, 0, || {
        let gm = libimg::compute_gain_map(&sdr_lg, &hdr_lg, &gm_opts, &budget)?;
        Ok(libimg::encode_ultrahdr_jpeg(
            &sdr_lg, &gm, jpg_opts, &budget,
        )?)
    })?;
    let (st_ae, avif_bytes) = time_op(w, r.min(5), 0, || {
        let gm = libimg::compute_gain_map(&sdr_sm, &hdr_sm, &gm_opts, &budget)?;
        Ok(libimg::encode_ultrahdr_avif(
            &sdr_sm, &gm, avif_opts, &budget,
        )?)
    })?;
    let (st_xe, jxl_bytes) = time_op(w, r.min(5), 0, || {
        let gm = libimg::compute_gain_map(&sdr_lg, &hdr_lg, &gm_opts, &budget)?;
        Ok(libimg::encode_ultrahdr_jxl(&sdr_lg, &gm, &budget)?)
    })?;

    let (st_mje, mc_jpg_bytes) = time_op(w, r, 0, || {
        let gm = libimg::compute_gain_map(&sdr_mc_lg, &hdr_mc_lg, &gm_mc_opts, &budget)?;
        Ok(libimg::encode_ultrahdr_jpeg(
            &sdr_mc_lg, &gm, jpg_opts, &budget,
        )?)
    })?;
    let (st_mae, mc_avif_bytes) = time_op(w, r.min(5), 0, || {
        let gm = libimg::compute_gain_map(&sdr_mc_sm, &hdr_mc_sm, &gm_mc_opts, &budget)?;
        Ok(libimg::encode_ultrahdr_avif(
            &sdr_mc_sm, &gm, avif_opts, &budget,
        )?)
    })?;
    let (st_mxe, mc_jxl_bytes) = time_op(w, r.min(5), 0, || {
        let gm = libimg::compute_gain_map(&sdr_mc_lg, &hdr_mc_lg, &gm_mc_opts, &budget)?;
        Ok(libimg::encode_ultrahdr_jxl(&sdr_mc_lg, &gm, &budget)?)
    })?;

    for (input_id, fam, variant, eng, ch_tag, hdr_ref, st_enc, wire) in [
        (
            "synth_ultrahdr_1024x768_jpeg",
            "jpeg",
            "iso21496_app2_mpf_xmp",
            &uhdr_eng,
            "1ch",
            &hdr_lg,
            st_je,
            jpg_bytes,
        ),
        (
            "synth_ultrahdr_512x384_avif",
            "avif",
            "iso21496_tmap_auxl_grpl_altr",
            &uhdr_eng,
            "1ch",
            &hdr_sm,
            st_ae,
            avif_bytes,
        ),
        (
            "synth_ultrahdr_1024x768_jxl",
            "jxl",
            "iso21496_jhgm_v0",
            &uhdr_eng,
            "1ch",
            &hdr_lg,
            st_xe,
            jxl_bytes,
        ),
        (
            "synth_ultrahdr_mc_1024x768_jpeg",
            "jpeg",
            "iso21496_app2_mpf_xmp_3ch",
            &uhdr_mc_eng,
            "3ch",
            &hdr_mc_lg,
            st_mje,
            mc_jpg_bytes,
        ),
        (
            "synth_ultrahdr_mc_512x384_avif",
            "avif",
            "iso21496_tmap_auxl_grpl_altr_3ch",
            &uhdr_mc_eng,
            "3ch",
            &hdr_mc_sm,
            st_mae,
            mc_avif_bytes,
        ),
        (
            "synth_ultrahdr_mc_1024x768_jxl",
            "jxl",
            "iso21496_jhgm_v0_3ch",
            &uhdr_mc_eng,
            "3ch",
            &hdr_mc_lg,
            st_mxe,
            mc_jxl_bytes,
        ),
    ] {
        let wire_sha = sha256_hex(&wire);
        let (st_rec, recon) = time_op(w, r, 0, || {
            let (_, dec) = decode_auto(&wire, &budget)?;
            Ok(libimg::reconstruct_hdr(&dec, 2.0, &budget)?)
        })?;
        let (rmse, psnr) = rgba_f32_rgb_rmse_psnr(&hdr_ref.data, &recon.data, 4.0);
        let enc_inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "ultrahdr_encode",
            input_id,
            format_family: fam,
            format_variant: variant,
            vendor: None,
            width: hdr_ref.spec.width,
            height: hdr_ref.spec.height,
            frames: 1,
            input_bytes: u64::try_from(hdr_ref.data.len()).unwrap_or(u64::MAX),
            input_sha256: None,
        };
        let mut r_e = ctx.base_row(&enc_inp, eng, Some(st_enc), SotaParityStatus::Verified);
        r_e.output_sha256 = Some(wire_sha.clone());
        r_e.rmse = Some(rmse);
        r_e.psnr_db = Some(psnr);
        r_e.notes = Some(format!(
            "compute_gain_map(2x, {ch_tag}) + encode -> {} B{}",
            wire.len(),
            if fam == "avif" {
                " (ftyp tmap + pixi + grpl/altr)"
            } else {
                ""
            }
        ));
        ctx.push_row(r_e)?;

        let rec_inp = InputMeta {
            workload_id: "ultrahdr_reconstruct",
            input_bytes: u64::try_from(wire.len()).unwrap_or(u64::MAX),
            input_sha256: Some(&wire_sha),
            ..enc_inp
        };
        let mut r_r = ctx.base_row(&rec_inp, eng, Some(st_rec), SotaParityStatus::Verified);
        r_r.output_sha256 = Some(sha256_hex(&recon.data));
        r_r.rmse = Some(rmse);
        r_r.psnr_db = Some(psnr);
        r_r.notes = Some(format!(
            "decode_auto + reconstruct_hdr(headroom=2.0 log2, {ch_tag})"
        ));
        ctx.push_row(r_r)?;
    }

    // 7c. M22 codec & agent primitives: JPEG DCT shrink-on-load, CMYK TIFF, probe --agent NDJSON.
    run_m22_codec_primitives(ctx, &sdr_lg, &budget, w, r)?;

    // 7d. M23 W1 SIMD encode rows (JPEG, lossy WebP VP8, PNG) with dedicated
    //     `libimg-*-enc-*` engine IDs so `codecs` decode matchup counts stay exact.
    run_m23_encode_simd(ctx, &sdr_lg, &budget, w, r)?;

    // 7e. M24 codec rows (progressive JPEG SOF2, fast PNG vs image-rs-png-fast-adapt,
    //     EXR DWAA/DWAB SIMD decode, AV1 10/12-bit SIMD decode) with dedicated
    //     workload & engine IDs preserving all historical scoreboard denominators.
    run_m24_codec_simd(ctx, &sdr_lg, (&exr_src, exr_stem, exr_peak), &budget, w, r)?;

    // 7f. M25 W1 codec rows (AVIF encode SIMD + 4x2 multi-tile vs optional
    //     ffmpeg libaom-av1/librav1e CLI, MT VP8 8-partition decode,
    //     animated WebP/GIF/AVIS 8-frame sequences) preserving all historical
    //     scoreboard denominators.
    run_m25_codec_simd(ctx, &sdr_lg, &budget, w, r, true)?;
    Ok(())
}

fn run_m22_codec_primitives(
    ctx: &mut SotaCtx,
    fallback_rgb: &DecodedImage,
    budget: &ResourceBudget,
    w: u32,
    r: u32,
) -> Result<()> {
    let runs = r.max(7);
    let (jpg_stem, jpg_src) = if !ctx.skip_real_assets
        && let Some((_entry, bytes)) = ctx.try_load_asset("real_s1_flower_q85_420_jpg")?
    {
        ("real_flower_q85_420", bytes)
    } else {
        let opts = libimg::JpegEncodeOptions {
            quality: 85,
            subsampling: libimg::JpegSubsampling::S420,
        };
        let bytes = libimg::encode_jpeg_with_budget(
            &fallback_rgb.spec,
            &fallback_rgb.data,
            opts,
            None,
            budget,
        )?;
        ("synth_1024x768_q85_420", bytes)
    };
    let jpg_sha = sha256_hex(&jpg_src);
    let scaled_eng = EngineMeta {
        id: "libimg-jpeg-scaled-safe",
        label: "libimg JPEG Scaled (safe)",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let mut full_dims = (0u32, 0u32);
    let mut full_ns = 0u64;
    for (scale, tag, variant) in [
        (libimg::JpegScale::Full, "1_1", "dct_scale_1_1"),
        (libimg::JpegScale::Half, "1_2", "dct_scale_1_2"),
        (libimg::JpegScale::Quarter, "1_4", "dct_scale_1_4"),
        (libimg::JpegScale::Eighth, "1_8", "dct_scale_1_8"),
    ] {
        let opts = libimg::JpegScaledDecodeOptions {
            scale,
            apply_orientation: true,
        };
        let (st, dec) = time_op(w, runs, 20, || {
            Ok(libimg::decode_jpeg_scaled(&jpg_src, opts, budget)?)
        })?;
        if matches!(scale, libimg::JpegScale::Full) {
            full_dims = (dec.spec.width, dec.spec.height);
            full_ns = st.median_ns;
        }
        let id = format!("{jpg_stem}_{tag}");
        let inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "jpeg_decode_scaled",
            input_id: &id,
            format_family: "jpeg",
            format_variant: variant,
            vendor: None,
            width: full_dims.0,
            height: full_dims.1,
            frames: 1,
            input_bytes: u64::try_from(jpg_src.len()).unwrap_or(u64::MAX),
            input_sha256: Some(&jpg_sha),
        };
        let mut row = ctx.base_row(&inp, &scaled_eng, Some(st), SotaParityStatus::Verified);
        row.output_sha256 = Some(sha256_hex(&dec.data));
        let ratio = if st.median_ns > 0 {
            (full_ns as f64) / (st.median_ns as f64)
        } else {
            1.0
        };
        row.notes = Some(format!(
            "out={}x{} ({} B); {ratio:.2}x vs 1/1{}",
            dec.spec.width,
            dec.spec.height,
            dec.data.len(),
            if matches!(scale, libimg::JpegScale::Full) {
                ""
            } else {
                "; no full-frame buffer"
            }
        ));
        ctx.push_row(row)?;
    }

    // 8-bit & 16-bit CMYK TIFF encode (Deflate, 300 PPI, InkSet=CMYK).
    let cmyk_side = 512u32;
    let cmyk_px = (cmyk_side as usize) * (cmyk_side as usize);
    let mut cmyk8 = Vec::with_capacity(cmyk_px * 4);
    let mut cmyk16 = Vec::with_capacity(cmyk_px * 8);
    for y in 0..cmyk_side {
        for x in 0..cmyk_side {
            let c = ((x * 255) / (cmyk_side - 1)) as u8;
            let m = ((y * 255) / (cmyk_side - 1)) as u8;
            let ye = (((x + y) * 127) / (cmyk_side - 1)) as u8;
            let k = ((x ^ y) & 0x3F) as u8;
            cmyk8.extend_from_slice(&[c, m, ye, k]);
            for ch in [c, m, ye, k] {
                let v16 = u16::from(ch) * 257;
                cmyk16.extend_from_slice(&v16.to_ne_bytes());
            }
        }
    }
    let cmyk_opts = libimg::TiffCmykOptions {
        compression: libimg::TiffCompression::Deflate,
        ink_set: Some(libimg::TiffInkSet::Cmyk),
        ppi: Some(300),
    };
    let cmyk_eng = EngineMeta {
        id: "libimg-tiff-cmyk-safe",
        label: "libimg CMYK TIFF (safe)",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    for (id, variant, fmt, raw) in [
        (
            "synth_cmyk8_512x512",
            "cmyk8_deflate_300ppi",
            libimg::PixelFormat::CMYK8,
            cmyk8.as_slice(),
        ),
        (
            "synth_cmyk16_512x512",
            "cmyk16_deflate_300ppi",
            libimg::PixelFormat::CMYK16,
            cmyk16.as_slice(),
        ),
    ] {
        let spec = libimg::ImageSpec::new(cmyk_side, cmyk_side, fmt)?;
        let (st, wire) = time_op(w, runs, 20, || {
            Ok(libimg::encode_tiff_cmyk_with_budget(
                &spec, raw, cmyk_opts, budget,
            )?)
        })?;
        let inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "tiff_cmyk_encode",
            input_id: id,
            format_family: "tiff",
            format_variant: variant,
            vendor: None,
            width: cmyk_side,
            height: cmyk_side,
            frames: 1,
            input_bytes: u64::try_from(raw.len()).unwrap_or(u64::MAX),
            input_sha256: None,
        };
        let mut row = ctx.base_row(&inp, &cmyk_eng, Some(st), SotaParityStatus::Verified);
        row.output_sha256 = Some(sha256_hex(&wire));
        row.notes = Some(format!(
            "Photometric=5 InkSet=CMYK 300ppi Deflate -> {} B",
            wire.len()
        ));
        ctx.push_row(row)?;
    }

    // Unified `probe --agent` NDJSON batch (50 x 256x256 JPEGs, cull + pHash/dHash + clustering).
    let p_side = 256u32;
    let p_spec = libimg::ImageSpec::new(p_side, p_side, libimg::PixelFormat::RGB8)?;
    let p_jopts = libimg::JpegEncodeOptions {
        quality: 82,
        subsampling: libimg::JpegSubsampling::S420,
    };
    let mut batch: Vec<(String, Vec<u8>)> = Vec::with_capacity(50);
    let mut rgb = vec![0u8; (p_side as usize) * (p_side as usize) * 3];
    let mut total_in = 0u64;
    for fi in 0u32..50 {
        let group = fi / 5;
        let jitter = (fi % 5) * 2;
        for y in 0..p_side {
            for x in 0..p_side {
                let o = ((y * p_side + x) as usize) * 3;
                let phase = (group * 37 + jitter) & 0xFF;
                let pat = if group % 2 == 0 {
                    x.wrapping_add(phase)
                } else {
                    y.wrapping_add(phase)
                };
                rgb[o] = (pat & 0xFF) as u8;
                rgb[o + 1] = ((x ^ y).wrapping_add(group * 19) & 0xFF) as u8;
                rgb[o + 2] = ((y.wrapping_mul(group + 1)) & 0xFF) as u8;
            }
        }
        let enc = libimg::encode_jpeg_with_budget(&p_spec, &rgb, p_jopts, None, budget)?;
        total_in = total_in.saturating_add(u64::try_from(enc.len()).unwrap_or(u64::MAX));
        batch.push((format!("frame_{fi:03}.jpg"), enc));
    }
    let agent_ctx = libimg_agent::AgentContext::new(budget.clone())?;
    let probe_opts = libimg_agent::AgentProbeOptions::default();
    let (st_p, (ndjson, ok_cnt, burst_cnt)) = time_op(w, runs, 0, || {
        let mut recs = Vec::with_capacity(batch.len());
        for (idx, (label, bytes)) in batch.iter().enumerate() {
            let src = SliceSource::new(bytes);
            recs.push(libimg_agent::probe_agent_source(
                idx,
                label,
                &src,
                &probe_opts,
                &agent_ctx,
            ));
        }
        libimg_agent::cluster_agent_records(&mut recs, &probe_opts)?;
        let ok = recs.iter().filter(|rec| rec.ok).count();
        let bursts: std::collections::BTreeSet<&str> = recs
            .iter()
            .filter_map(|rec| rec.burst_id.as_deref())
            .collect();
        let n_bursts = bursts.len();
        let mut out = Vec::with_capacity(batch.len() * 512);
        libimg_agent::write_agent_probe_ndjson(&recs, &mut out)?;
        Ok((out, ok, n_bursts))
    })?;
    if ok_cnt != batch.len() {
        bail!(
            "probe_agent_ndjson expected {} ok records, got {ok_cnt}",
            batch.len()
        );
    }
    let p_inp = InputMeta {
        category: SotaCategory::Codecs,
        workload_id: "probe_agent_ndjson",
        input_id: "synth_batch_50x256_jpeg",
        format_family: "jpeg",
        format_variant: "libimg_probe_v1_cull_cluster",
        vendor: None,
        width: p_side,
        height: p_side,
        frames: 50,
        input_bytes: total_in,
        input_sha256: None,
    };
    let mut r_p = ctx.base_row(
        &p_inp,
        &EngineMeta {
            id: "libimg-probe-agent-safe",
            label: "libimg probe --agent (safe)",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_p),
        SotaParityStatus::Verified,
    );
    r_p.cases_passed = Some(u32::try_from(ok_cnt).unwrap_or(u32::MAX));
    r_p.output_sha256 = Some(sha256_hex(&ndjson));
    r_p.notes = Some(format!(
        "50 frames ok={ok_cnt} bursts={burst_cnt} ndjson={} B (cull+pHash+dHash+cluster)",
        ndjson.len()
    ));
    ctx.push_row(r_p)?;
    Ok(())
}

fn u8_rmse_psnr(a: &[u8], b: &[u8]) -> (f64, f64) {
    if a.is_empty() || a.len() != b.len() {
        return (0.0, 0.0);
    }
    let mut sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = f64::from(x.abs_diff(y)) / 255.0;
        sq += d * d;
    }
    let mse = sq / (a.len() as f64);
    (mse.sqrt(), psnr_from_mse(mse))
}

fn run_m23_encode_simd(
    ctx: &mut SotaCtx,
    fallback_rgb: &DecodedImage,
    budget: &ResourceBudget,
    w: u32,
    r: u32,
) -> Result<()> {
    let runs = r.max(3);
    let mt = ctx.protocol.mt_threads.max(1);
    let ctx_safe = ImgContext::new(budget.clone())?.with_simd_enabled(false);
    let ctx_simd = ImgContext::new(budget.clone())?.with_simd_enabled(cfg!(feature = "simd"));
    let mt_exec = if mt > 1 {
        Some(RayonExecutor::new(mt as usize)?)
    } else {
        None
    };
    let fallback_stem = format!(
        "synth_{}x{}",
        fallback_rgb.spec.width, fallback_rgb.spec.height
    );
    let owned_real;
    let (stem, src_img) = if !ctx.skip_real_assets
        && let Some((_entry, bytes)) = ctx.try_load_asset("real_s1_flower_png")?
    {
        let dec = ctx_safe.decode_bytes(&bytes)?;
        if dec.spec.format == libimg::PixelFormat::RGB8 {
            owned_real = dec;
            ("real_flower_2268x1512", &owned_real)
        } else {
            (fallback_stem.as_str(), fallback_rgb)
        }
    } else {
        (fallback_stem.as_str(), fallback_rgb)
    };
    let src_sha = sha256_hex(&src_img.data);
    let src_bytes = u64::try_from(src_img.data.len()).unwrap_or(u64::MAX);
    let (sw, sh) = (src_img.spec.width, src_img.spec.height);

    // (a) JPEG baseline encode (4:2:0 & 4:4:4, q85): safe 1T, SIMD 1T, parallel MT.
    for (tag, variant, subsampling) in [
        ("q85_420", "baseline_q85_420", libimg::JpegSubsampling::S420),
        ("q85_444", "baseline_q85_444", libimg::JpegSubsampling::S444),
    ] {
        let opts = libimg::JpegEncodeOptions {
            quality: 85,
            subsampling,
        };
        let input_id = format!("{stem}_{tag}");
        let inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "jpeg_encode",
            input_id: &input_id,
            format_family: "jpeg",
            format_variant: variant,
            vendor: None,
            width: sw,
            height: sh,
            frames: 1,
            input_bytes: src_bytes,
            input_sha256: Some(&src_sha),
        };
        let (st_safe, wire_safe) = time_op(w, runs, 20, || {
            Ok(libimg::encode_jpeg_with_simd(
                &src_img.spec,
                &src_img.data,
                opts,
                None,
                budget,
                false,
            )?)
        })?;
        let safe_sha = sha256_hex(&wire_safe);
        let dec_safe = ctx_safe.decode_bytes(&wire_safe)?;
        let (rmse, psnr) = u8_rmse_psnr(&src_img.data, &dec_safe.data);
        let mut r_safe = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-jpeg-enc-safe",
                label: "libimg JPEG Encode (safe)",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_safe),
            SotaParityStatus::Verified,
        );
        r_safe.output_sha256 = Some(safe_sha.clone());
        r_safe.rmse = Some(rmse);
        r_safe.psnr_db = Some(psnr);
        r_safe.notes = Some(format!("out={} B", wire_safe.len()));
        ctx.push_row(r_safe)?;

        if cfg!(feature = "simd") {
            let (st_s, wire_s) = time_op(w, runs, 20, || {
                Ok(libimg::encode_jpeg_with_simd(
                    &src_img.spec,
                    &src_img.data,
                    opts,
                    None,
                    budget,
                    true,
                )?)
            })?;
            let s_sha = sha256_hex(&wire_s);
            let exact = s_sha == safe_sha;
            let mut r_s = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-jpeg-enc-simd",
                    label: "libimg JPEG Encode (SIMD)",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::IsolatedSimdAsm,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_s),
                if exact {
                    SotaParityStatus::BitExact
                } else {
                    SotaParityStatus::Verified
                },
            );
            let (s_rmse, s_psnr) = if exact {
                (rmse, psnr)
            } else {
                let dec_s = ctx_safe.decode_bytes(&wire_s)?;
                u8_rmse_psnr(&src_img.data, &dec_s.data)
            };
            r_s.output_sha256 = Some(s_sha);
            r_s.rmse = Some(s_rmse);
            r_s.psnr_db = Some(s_psnr);
            if exact {
                r_s.exact_mismatches = Some(0);
            }
            let ratio = if st_s.median_ns > 0 {
                (st_safe.median_ns as f64) / (st_s.median_ns as f64)
            } else {
                1.0
            };
            r_s.notes = Some(format!(
                "out={} B; {ratio:.2}x vs safe; wire_exact={exact}",
                wire_s.len()
            ));
            ctx.push_row(r_s)?;
        }

        if let Some(ref exec) = mt_exec {
            let (st_m, wire_m) = time_op(w, runs, 20, || {
                Ok(ctx_simd.encode_jpeg_with(src_img, opts, exec)?)
            })?;
            let dec_m = ctx_safe.decode_bytes(&wire_m)?;
            if dec_m.data != dec_safe.data {
                bail!("jpeg_encode {mt}T decoded pixels diverged from 1T on {input_id}");
            }
            let (eng_id, eng_lbl, tier) = if cfg!(feature = "simd") {
                (
                    "libimg-jpeg-enc-simd",
                    "libimg JPEG Encode (SIMD)",
                    UnsafeTier::IsolatedSimdAsm,
                )
            } else {
                (
                    "libimg-jpeg-enc-safe",
                    "libimg JPEG Encode (safe)",
                    UnsafeTier::ForbidUnsafe,
                )
            };
            let mut r_m = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: eng_id,
                    label: eng_lbl,
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: tier,
                    methodology: SotaMethodology::InProcess,
                    threads: mt,
                },
                Some(st_m),
                SotaParityStatus::BitExact,
            );
            r_m.output_sha256 = Some(sha256_hex(&wire_m));
            r_m.exact_mismatches = Some(0);
            r_m.rmse = Some(rmse);
            r_m.psnr_db = Some(psnr);
            r_m.notes = Some(format!(
                "out={} B; decoded pixels bit-exact vs 1T ({mt}T)",
                wire_m.len()
            ));
            ctx.push_row(r_m)?;
        }
    }

    // (b) Lossy WebP VP8 encode (q75, q85): safe 1T, SIMD 1T.
    for quality in [75u8, 85u8] {
        let opts = libimg::WebpLossyOptions { quality };
        let input_id = format!("{stem}_q{quality}");
        let variant = format!("vp8_lossy_q{quality}");
        let inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "webp_lossy_encode",
            input_id: &input_id,
            format_family: "webp",
            format_variant: &variant,
            vendor: None,
            width: sw,
            height: sh,
            frames: 1,
            input_bytes: src_bytes,
            input_sha256: Some(&src_sha),
        };
        let (st_safe, wire_safe) = time_op(w, runs, 20, || {
            Ok(libimg::encode_webp_lossy_with_simd(
                &src_img.spec,
                &src_img.data,
                opts,
                budget,
                false,
            )?)
        })?;
        let safe_sha = sha256_hex(&wire_safe);
        let webp_rmse_psnr = |wire: &[u8]| -> Result<(f64, f64)> {
            let dec = ctx_safe.decode_bytes(wire)?;
            if dec.data.len() == src_img.data.len() {
                Ok(u8_rmse_psnr(&src_img.data, &dec.data))
            } else {
                let mut rgb = Vec::with_capacity(src_img.data.len());
                for px in dec.data.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&px[..3]);
                }
                Ok(u8_rmse_psnr(&src_img.data, &rgb))
            }
        };
        let (rmse, psnr) = webp_rmse_psnr(&wire_safe)?;
        let mut r_safe = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-webp-enc-safe",
                label: "libimg WebP VP8 Encode (safe)",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_safe),
            SotaParityStatus::Verified,
        );
        r_safe.output_sha256 = Some(safe_sha.clone());
        r_safe.rmse = Some(rmse);
        r_safe.psnr_db = Some(psnr);
        r_safe.notes = Some(format!("out={} B", wire_safe.len()));
        ctx.push_row(r_safe)?;

        if cfg!(feature = "simd") {
            let (st_s, wire_s) = time_op(w, runs, 20, || {
                Ok(libimg::encode_webp_lossy_with_simd(
                    &src_img.spec,
                    &src_img.data,
                    opts,
                    budget,
                    true,
                )?)
            })?;
            let s_sha = sha256_hex(&wire_s);
            let exact = s_sha == safe_sha;
            let mut r_s = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-webp-enc-simd",
                    label: "libimg WebP VP8 Encode (SIMD)",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::IsolatedSimdAsm,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_s),
                if exact {
                    SotaParityStatus::BitExact
                } else {
                    SotaParityStatus::Verified
                },
            );
            let (s_rmse, s_psnr) = if exact {
                (rmse, psnr)
            } else {
                webp_rmse_psnr(&wire_s)?
            };
            r_s.output_sha256 = Some(s_sha);
            r_s.rmse = Some(s_rmse);
            r_s.psnr_db = Some(s_psnr);
            if exact {
                r_s.exact_mismatches = Some(0);
            }
            let ratio = if st_s.median_ns > 0 {
                (st_safe.median_ns as f64) / (st_s.median_ns as f64)
            } else {
                1.0
            };
            r_s.notes = Some(format!(
                "out={} B; {ratio:.2}x vs safe; wire_exact={exact}",
                wire_s.len()
            ));
            ctx.push_row(r_s)?;
        }
    }

    // (c) PNG lossless encode (SIMD row filter + fast DEFLATE): safe 1T, SIMD 1T.
    {
        let input_id = format!("{stem}_rgb8");
        let inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "png_encode",
            input_id: &input_id,
            format_family: "png",
            format_variant: "rgb8_adaptive_deflate",
            vendor: None,
            width: sw,
            height: sh,
            frames: 1,
            input_bytes: src_bytes,
            input_sha256: Some(&src_sha),
        };
        let (st_safe, wire_safe) = time_op(w, runs, 20, || {
            Ok(libimg::encode_png_with_simd(
                &src_img.spec,
                &src_img.data,
                false,
            )?)
        })?;
        let dec_safe = ctx_safe.decode_bytes(&wire_safe)?;
        if dec_safe.data != src_img.data {
            bail!("png_encode safe round-trip mismatch on {input_id}");
        }
        let safe_sha = sha256_hex(&wire_safe);
        let mut r_safe = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-png-enc-safe",
                label: "libimg PNG Encode (safe)",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_safe),
            SotaParityStatus::BitExact,
        );
        r_safe.output_sha256 = Some(safe_sha.clone());
        r_safe.exact_mismatches = Some(0);
        r_safe.notes = Some(format!("out={} B; lossless round-trip", wire_safe.len()));
        ctx.push_row(r_safe)?;

        if cfg!(feature = "simd") {
            let (st_s, wire_s) = time_op(w, runs, 20, || {
                Ok(libimg::encode_png_with_simd(
                    &src_img.spec,
                    &src_img.data,
                    true,
                )?)
            })?;
            let s_sha = sha256_hex(&wire_s);
            let exact = s_sha == safe_sha;
            if !exact {
                let dec_s = ctx_safe.decode_bytes(&wire_s)?;
                if dec_s.data != src_img.data {
                    bail!("png_encode SIMD round-trip mismatch on {input_id}");
                }
            }
            let mut r_s = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-png-enc-simd",
                    label: "libimg PNG Encode (SIMD)",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::IsolatedSimdAsm,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_s),
                SotaParityStatus::BitExact,
            );
            r_s.output_sha256 = Some(s_sha);
            r_s.exact_mismatches = Some(0);
            let ratio = if st_s.median_ns > 0 {
                (st_safe.median_ns as f64) / (st_s.median_ns as f64)
            } else {
                1.0
            };
            r_s.notes = Some(format!(
                "out={} B; {ratio:.2}x vs safe; wire_exact={exact}",
                wire_s.len()
            ));
            ctx.push_row(r_s)?;
        }
    }
    Ok(())
}

fn rgba_f32_max_abs_diff(a: &[u8], b: &[u8]) -> (u64, f64) {
    let mut mismatches = 0u64;
    let mut max_err = 0.0f64;
    for (ca, cb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        if ca != cb {
            mismatches += 1;
            let fa = f32::from_ne_bytes(*ca);
            let fb = f32::from_ne_bytes(*cb);
            let d = if fa.is_nan() && fb.is_nan() {
                0.0
            } else if fa.is_finite() && fb.is_finite() {
                (f64::from(fa) - f64::from(fb)).abs()
            } else {
                f64::INFINITY
            };
            if d > max_err {
                max_err = d;
            }
        }
    }
    (mismatches, max_err)
}

fn try_encode_avif_ffmpeg(
    ffmpeg: &Path,
    png_path: &Path,
    out_path: &Path,
    pix_fmt: &str,
) -> Option<Vec<u8>> {
    let status = std::process::Command::new(ffmpeg)
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(png_path)
        .args([
            "-c:v",
            "libaom-av1",
            "-still-picture",
            "1",
            "-cpu-used",
            "8",
            "-crf",
            "30",
            "-pix_fmt",
            pix_fmt,
        ])
        .arg(out_path)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }
    fs::read(out_path).ok().filter(|b| !b.is_empty())
}

/// M24 codec benchmark rows:
/// - `jpeg_progressive_encode` (`libimg-jpeg-prog-{safe,simd}`, SOF2 4:2:0 & 4:4:4)
/// - `png_encode_fast` (`libimg-png-fast-{safe,simd}` vs `image-rs-png-fast-adapt`)
/// - `exr_dwa_decode_simd` (`libimg-dwa-{safe,simd}`, DWAA/DWAB RGBA + optional real RGB F16)
/// - `avif_hbd_decode` (`libimg-av1-hbd-{safe,simd}`, native 10-bit + optional `ffmpeg` 10/12-bit)
///
/// Engine IDs intentionally avoid `libimg-{safe,simd}`, `*-enc-{safe,simd}`, and
/// `isHostCEngine` prefixes, and `image-rs-png-fast-adapt` lives strictly on
/// `png_encode_fast` (emitted after classic `decode` rows), so every historical
/// `app.js` scoreboard denominator remains unchanged.
fn run_m24_codec_simd(
    ctx: &mut SotaCtx,
    fallback_rgb: &DecodedImage,
    exr_ref: (&DecodedImage, &str, f64),
    budget: &ResourceBudget,
    w: u32,
    r: u32,
) -> Result<()> {
    use image::ImageEncoder as _;
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use libimg::codec::{AvifBitDepth, AvifEncodeOptions, ExrCompression};

    let runs = r.max(3);
    let ctx_safe = ImgContext::new(budget.clone())?.with_simd_enabled(false);
    let ctx_simd = ImgContext::new(budget.clone())?.with_simd_enabled(cfg!(feature = "simd"));
    let fallback_stem = format!(
        "synth_{}x{}",
        fallback_rgb.spec.width, fallback_rgb.spec.height
    );
    let owned_real;
    let (stem, src_img) = if !ctx.skip_real_assets
        && let Some((_entry, bytes)) = ctx.try_load_asset("real_s1_flower_png")?
    {
        let dec = ctx_safe.decode_bytes(&bytes)?;
        if dec.spec.format == libimg::PixelFormat::RGB8 {
            owned_real = dec;
            ("real_flower_2268x1512", &owned_real)
        } else {
            (fallback_stem.as_str(), fallback_rgb)
        }
    } else {
        (fallback_stem.as_str(), fallback_rgb)
    };
    let src_sha = sha256_hex(&src_img.data);
    let src_bytes = u64::try_from(src_img.data.len()).unwrap_or(u64::MAX);
    let (sw, sh) = (src_img.spec.width, src_img.spec.height);

    // (a) W1 Progressive JPEG SOF2 encode (4:2:0 & 4:4:4, q85): safe 1T & SIMD 1T.
    for (tag, variant, subsampling) in [
        (
            "q85_420",
            "progressive_sof2_q85_420",
            libimg::JpegSubsampling::S420,
        ),
        (
            "q85_444",
            "progressive_sof2_q85_444",
            libimg::JpegSubsampling::S444,
        ),
    ] {
        let base_opts = libimg::JpegEncodeOptions {
            quality: 85,
            subsampling,
        };
        let popts = base_opts.progressive();
        let sof0 = libimg::encode_jpeg_with_simd(
            &src_img.spec,
            &src_img.data,
            base_opts,
            None,
            budget,
            false,
        )?;
        let dec_sof0 = ctx_safe.decode_bytes(&sof0)?;
        let input_id = format!("{stem}_{tag}");
        let inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "jpeg_progressive_encode",
            input_id: &input_id,
            format_family: "jpeg",
            format_variant: variant,
            vendor: None,
            width: sw,
            height: sh,
            frames: 1,
            input_bytes: src_bytes,
            input_sha256: Some(&src_sha),
        };
        let (st_safe, wire_safe) = time_op(w, runs, 20, || {
            Ok(libimg::encode_jpeg_progressive_with_simd(
                &src_img.spec,
                &src_img.data,
                popts,
                None,
                budget,
                false,
            )?)
        })?;
        let dec_safe = ctx_safe.decode_bytes(&wire_safe)?;
        if dec_safe.data != dec_sof0.data {
            bail!("jpeg_progressive_encode SOF2 decoded pixels diverged from SOF0 on {input_id}");
        }
        let safe_sha = sha256_hex(&wire_safe);
        let (rmse, psnr) = u8_rmse_psnr(&src_img.data, &dec_safe.data);
        let vs_sof0_pct =
            ((wire_safe.len() as f64) - (sof0.len() as f64)) * 100.0 / (sof0.len().max(1) as f64);
        let mut r_safe = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-jpeg-prog-safe",
                label: "libimg JPEG SOF2 Encode (safe)",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_safe),
            SotaParityStatus::Verified,
        );
        r_safe.output_sha256 = Some(safe_sha.clone());
        r_safe.rmse = Some(rmse);
        r_safe.psnr_db = Some(psnr);
        r_safe.notes = Some(format!(
            "out={} B (sof0={} B, {vs_sof0_pct:+.2}%); pixels==SOF0",
            wire_safe.len(),
            sof0.len()
        ));
        ctx.push_row(r_safe)?;

        if cfg!(feature = "simd") {
            let (st_s, wire_s) = time_op(w, runs, 20, || {
                Ok(libimg::encode_jpeg_progressive_with_simd(
                    &src_img.spec,
                    &src_img.data,
                    popts,
                    None,
                    budget,
                    true,
                )?)
            })?;
            let s_sha = sha256_hex(&wire_s);
            let exact = s_sha == safe_sha;
            if !exact {
                let dec_s = ctx_safe.decode_bytes(&wire_s)?;
                if dec_s.data != dec_sof0.data {
                    bail!(
                        "jpeg_progressive_encode SIMD decoded pixels diverged from SOF0 on {input_id}"
                    );
                }
            }
            let mut r_s = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-jpeg-prog-simd",
                    label: "libimg JPEG SOF2 Encode (SIMD)",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::IsolatedSimdAsm,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_s),
                if exact {
                    SotaParityStatus::BitExact
                } else {
                    SotaParityStatus::Verified
                },
            );
            r_s.output_sha256 = Some(s_sha);
            r_s.rmse = Some(rmse);
            r_s.psnr_db = Some(psnr);
            if exact {
                r_s.exact_mismatches = Some(0);
            }
            let ratio = if st_s.median_ns > 0 {
                (st_safe.median_ns as f64) / (st_s.median_ns as f64)
            } else {
                1.0
            };
            let s_vs_sof0_pct = if exact {
                vs_sof0_pct
            } else {
                ((wire_s.len() as f64) - (sof0.len() as f64)) * 100.0 / (sof0.len().max(1) as f64)
            };
            r_s.notes = Some(format!(
                "out={} B ({s_vs_sof0_pct:+.2}% vs SOF0); {ratio:.2}x vs safe; wire_exact={exact}",
                wire_s.len()
            ));
            ctx.push_row(r_s)?;
        }
    }

    // (b) W1 Fast PNG encode vs in-process `image-rs-png-fast-adapt` (Fast + Adaptive).
    {
        let input_id = format!("{stem}_rgb8_fast");
        let inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "png_encode_fast",
            input_id: &input_id,
            format_family: "png",
            format_variant: "fast_adaptive_rgb8",
            vendor: None,
            width: sw,
            height: sh,
            frames: 1,
            input_bytes: src_bytes,
            input_sha256: Some(&src_sha),
        };
        let (st_img, wire_img) = time_op(w, runs, 20, || {
            let mut buf = Vec::with_capacity(src_img.data.len() / 2);
            PngEncoder::new_with_quality(&mut buf, CompressionType::Fast, FilterType::Adaptive)
                .write_image(&src_img.data, sw, sh, image::ExtendedColorType::Rgb8)
                .context("image-rs PngEncoder Fast+Adaptive")?;
            Ok(buf)
        })?;
        let dec_img = ctx_safe.decode_bytes(&wire_img)?;
        if dec_img.data != src_img.data {
            bail!("png_encode_fast image-rs-png-fast-adapt round-trip mismatch on {input_id}");
        }
        let (st_safe, wire_safe) = time_op(w, runs, 20, || {
            Ok(libimg::encode_png_with_simd(
                &src_img.spec,
                &src_img.data,
                false,
            )?)
        })?;
        let dec_safe = ctx_safe.decode_bytes(&wire_safe)?;
        if dec_safe.data != src_img.data {
            bail!("png_encode_fast safe round-trip mismatch on {input_id}");
        }
        let safe_sha = sha256_hex(&wire_safe);
        let safe_vs_img = if st_safe.median_ns > 0 {
            (st_img.median_ns as f64) / (st_safe.median_ns as f64)
        } else {
            1.0
        };
        let mut r_safe = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-png-fast-safe",
                label: "libimg Fast PNG Encode (safe)",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_safe),
            SotaParityStatus::BitExact,
        );
        r_safe.output_sha256 = Some(safe_sha.clone());
        r_safe.exact_mismatches = Some(0);
        r_safe.notes = Some(format!(
            "out={} B; {safe_vs_img:.2}x vs image-rs-png-fast-adapt; lossless",
            wire_safe.len()
        ));
        ctx.push_row(r_safe)?;

        if cfg!(feature = "simd") {
            let (st_s, wire_s) = time_op(w, runs, 20, || {
                Ok(libimg::encode_png_with_simd(
                    &src_img.spec,
                    &src_img.data,
                    true,
                )?)
            })?;
            let s_sha = sha256_hex(&wire_s);
            let exact = s_sha == safe_sha;
            if !exact {
                let dec_s = ctx_safe.decode_bytes(&wire_s)?;
                if dec_s.data != src_img.data {
                    bail!("png_encode_fast SIMD round-trip mismatch on {input_id}");
                }
            }
            let ratio = if st_s.median_ns > 0 {
                (st_safe.median_ns as f64) / (st_s.median_ns as f64)
            } else {
                1.0
            };
            let vs_img = if st_s.median_ns > 0 {
                (st_img.median_ns as f64) / (st_s.median_ns as f64)
            } else {
                1.0
            };
            let mut r_s = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-png-fast-simd",
                    label: "libimg Fast PNG Encode (SIMD)",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::IsolatedSimdAsm,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_s),
                SotaParityStatus::BitExact,
            );
            r_s.output_sha256 = Some(s_sha);
            r_s.exact_mismatches = Some(0);
            r_s.notes = Some(format!(
                "out={} B; {ratio:.2}x vs safe; {vs_img:.2}x vs image-rs-png-fast-adapt; wire_exact={exact}",
                wire_s.len()
            ));
            ctx.push_row(r_s)?;
        }

        let mut r_img = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "image-rs-png-fast-adapt",
                label: "image-rs 0.25.10 PNG (Fast+Adaptive)",
                version: IMAGE_RS_VERSION,
                is_libimg: false,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_img),
            SotaParityStatus::BitExact,
        );
        r_img.output_sha256 = Some(sha256_hex(&wire_img));
        r_img.exact_mismatches = Some(0);
        r_img.notes = Some(format!(
            "out={} B; CompressionType::Fast + FilterType::Adaptive; lossless",
            wire_img.len()
        ));
        ctx.push_row(r_img)?;
    }

    // (c) W3 OpenEXR DWAA/DWAB SIMD decode (safe 1T vs SIMD 1T).
    {
        let (exr_src, exr_stem, exr_peak) = exr_ref;
        let dwa_opts = libimg::ExrDwaOptions::default();
        let mut cases: Vec<(String, &'static str, Vec<u8>, bool)> = Vec::new();
        for (comp, tag, variant) in [
            (ExrCompression::Dwaa, "dwaa", "dwaa_32_rgba_q45"),
            (ExrCompression::Dwab, "dwab", "dwab_256_rgba_q45"),
        ] {
            let encoded = libimg::encode_exr_dwa_with_budget(
                &exr_src.spec,
                &exr_src.data,
                comp,
                dwa_opts,
                budget,
            )?;
            cases.push((format!("{exr_stem}_{tag}"), variant, encoded, true));
        }
        if !ctx.skip_real_assets
            && let Some((_entry, bytes)) = ctx.try_load_asset("real_s1_red_brick_exr")?
        {
            cases.push((
                "real_s1_red_brick_dwaa".to_owned(),
                "scanline_dwaa_rgb_f16",
                bytes,
                false,
            ));
        }
        for (input_id, variant, encoded, has_ref) in cases {
            let enc_sha = sha256_hex(&encoded);
            let (st_safe, dec_safe) =
                time_op(w, runs, 20, || Ok(ctx_safe.decode_bytes(&encoded)?))?;
            let safe_sha = sha256_hex(&dec_safe.data);
            let inp = InputMeta {
                category: SotaCategory::Codecs,
                workload_id: "exr_dwa_decode_simd",
                input_id: &input_id,
                format_family: "exr",
                format_variant: variant,
                vendor: None,
                width: dec_safe.spec.width,
                height: dec_safe.spec.height,
                frames: 1,
                input_bytes: u64::try_from(encoded.len()).unwrap_or(u64::MAX),
                input_sha256: Some(&enc_sha),
            };
            let ref_metrics = if has_ref {
                Some(rgba_f32_rgb_rmse_psnr(
                    &exr_src.data,
                    &dec_safe.data,
                    exr_peak,
                ))
            } else {
                None
            };
            let mut r_safe = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-dwa-safe",
                    label: "libimg EXR DWA (safe)",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::ForbidUnsafe,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_safe),
                SotaParityStatus::Verified,
            );
            r_safe.output_sha256 = Some(safe_sha.clone());
            if let Some((rmse, psnr)) = ref_metrics {
                r_safe.rmse = Some(rmse);
                r_safe.psnr_db = Some(psnr);
            }
            r_safe.notes = Some(format!("in={} B; safe 1T reference", encoded.len()));
            ctx.push_row(r_safe)?;

            if cfg!(feature = "simd") {
                let (st_s, dec_s) = time_op(w, runs, 20, || Ok(ctx_simd.decode_bytes(&encoded)?))?;
                if dec_s.data.len() != dec_safe.data.len() {
                    bail!("exr_dwa_decode_simd output length mismatch on {input_id}");
                }
                let s_sha = sha256_hex(&dec_s.data);
                let (mismatches, max_err) = rgba_f32_max_abs_diff(&dec_safe.data, &dec_s.data);
                if !max_err.is_finite() || max_err > 1e-3 {
                    bail!(
                        "exr_dwa_decode_simd parity mismatch on {input_id}: mismatches={mismatches} max_abs_err={max_err}"
                    );
                }
                let exact = s_sha == safe_sha;
                let ratio = if st_s.median_ns > 0 {
                    (st_safe.median_ns as f64) / (st_s.median_ns as f64)
                } else {
                    1.0
                };
                let mut r_s = ctx.base_row(
                    &inp,
                    &EngineMeta {
                        id: "libimg-dwa-simd",
                        label: "libimg EXR DWA (SIMD)",
                        version: LIBIMG_VERSION,
                        is_libimg: true,
                        unsafe_tier: UnsafeTier::IsolatedSimdAsm,
                        methodology: SotaMethodology::InProcess,
                        threads: 1,
                    },
                    Some(st_s),
                    if exact {
                        SotaParityStatus::BitExact
                    } else {
                        SotaParityStatus::WithinTol
                    },
                );
                r_s.output_sha256 = Some(s_sha);
                r_s.exact_mismatches = Some(mismatches);
                r_s.max_abs_err = Some(max_err);
                let s_ref_metrics = if exact {
                    ref_metrics
                } else if has_ref {
                    Some(rgba_f32_rgb_rmse_psnr(&exr_src.data, &dec_s.data, exr_peak))
                } else {
                    None
                };
                if let Some((rmse, psnr)) = s_ref_metrics {
                    r_s.rmse = Some(rmse);
                    r_s.psnr_db = Some(psnr);
                }
                r_s.notes = Some(format!(
                    "in={} B; {ratio:.2}x vs safe; bit_exact={exact} max_abs_err={max_err:.3e}",
                    encoded.len()
                ));
                ctx.push_row(r_s)?;
            }
        }
    }

    // (d) W3 AVIF/AV1 10-bit & 12-bit SIMD decode (safe 1T vs SIMD 1T).
    {
        // High-efficiency 10/12-bit AV1 on smooth synthetic inputs can compress
        // past the default 256:1 ratio against 16-bit RGBA output.
        let hbd_budget = ResourceBudget {
            max_decompressed_ratio: budget.max_decompressed_ratio.max(16_384),
            ..budget.clone()
        };
        let hbd_safe = ImgContext::new(hbd_budget.clone())?.with_simd_enabled(false);
        let hbd_simd = ImgContext::new(hbd_budget)?.with_simd_enabled(cfg!(feature = "simd"));
        let owned_avif_real;
        let (avif_stem, avif_src) = if !ctx.skip_real_assets
            && let Some((_entry, bytes)) = ctx.try_load_asset("real_s0_wesaturate_photo_png")?
        {
            let dec = ctx_safe.decode_bytes(&bytes)?;
            if dec.spec.format == libimg::PixelFormat::RGB8 {
                owned_avif_real = dec;
                ("real_keong_500", &owned_avif_real)
            } else {
                (fallback_stem.as_str(), fallback_rgb)
            }
        } else {
            (fallback_stem.as_str(), fallback_rgb)
        };
        let mut cases: Vec<(String, &'static str, Vec<u8>)> = Vec::new();
        let native_10b = libimg::encode_avif_with_options(
            &avif_src.spec,
            &avif_src.data,
            AvifEncodeOptions {
                quality: 75.0,
                alpha_quality: 90.0,
                speed: 8,
                bit_depth: AvifBitDepth::Ten,
            },
        )?;
        cases.push((
            format!("{avif_stem}_10b_native"),
            "av1_10b_native_q75",
            native_10b,
        ));
        if !ctx.skip_real_assets
            && let Some(ffmpeg) = find_in_path("ffmpeg")
            && let Ok(tmp) = tempfile::tempdir()
        {
            let png_path = tmp.path().join("src.png");
            let png_bytes = libimg::encode_png_with_simd(&avif_src.spec, &avif_src.data, false)?;
            if fs::write(&png_path, &png_bytes).is_ok() {
                for (tag, variant, pix_fmt) in [
                    ("10b_420_aom", "av1_10b_420_aom_crf30", "yuv420p10le"),
                    ("12b_420_aom", "av1_12b_420_aom_crf30", "yuv420p12le"),
                ] {
                    let out_path = tmp.path().join(format!("{tag}.avif"));
                    if let Some(bytes) =
                        try_encode_avif_ffmpeg(&ffmpeg, &png_path, &out_path, pix_fmt)
                    {
                        cases.push((format!("{avif_stem}_{tag}"), variant, bytes));
                    }
                }
            }
        }
        for (input_id, variant, encoded) in cases {
            let enc_sha = sha256_hex(&encoded);
            let (st_safe, dec_safe) =
                time_op(w, runs, 20, || Ok(hbd_safe.decode_bytes(&encoded)?))?;
            let safe_sha = sha256_hex(&dec_safe.data);
            let inp = InputMeta {
                category: SotaCategory::Codecs,
                workload_id: "avif_hbd_decode",
                input_id: &input_id,
                format_family: "avif",
                format_variant: variant,
                vendor: None,
                width: dec_safe.spec.width,
                height: dec_safe.spec.height,
                frames: 1,
                input_bytes: u64::try_from(encoded.len()).unwrap_or(u64::MAX),
                input_sha256: Some(&enc_sha),
            };
            let mut r_safe = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-av1-hbd-safe",
                    label: "libimg AV1 10/12b (safe)",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::ForbidUnsafe,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_safe),
                SotaParityStatus::Verified,
            );
            r_safe.output_sha256 = Some(safe_sha.clone());
            r_safe.notes = Some(format!("in={} B; safe 1T reference", encoded.len()));
            ctx.push_row(r_safe)?;

            if cfg!(feature = "simd") {
                let (st_s, dec_s) = time_op(w, runs, 20, || Ok(hbd_simd.decode_bytes(&encoded)?))?;
                if dec_s.data != dec_safe.data {
                    bail!("avif_hbd_decode SIMD diverged from safe on {input_id}");
                }
                let ratio = if st_s.median_ns > 0 {
                    (st_safe.median_ns as f64) / (st_s.median_ns as f64)
                } else {
                    1.0
                };
                let mut r_s = ctx.base_row(
                    &inp,
                    &EngineMeta {
                        id: "libimg-av1-hbd-simd",
                        label: "libimg AV1 10/12b (SIMD)",
                        version: LIBIMG_VERSION,
                        is_libimg: true,
                        unsafe_tier: UnsafeTier::IsolatedSimdAsm,
                        methodology: SotaMethodology::InProcess,
                        threads: 1,
                    },
                    Some(st_s),
                    SotaParityStatus::BitExact,
                );
                r_s.output_sha256 = Some(safe_sha);
                r_s.exact_mismatches = Some(0);
                r_s.notes = Some(format!(
                    "in={} B; {ratio:.2}x vs safe; bit_exact=true",
                    encoded.len()
                ));
                ctx.push_row(r_s)?;
            }
        }
    }
    Ok(())
}

fn run_jxl_vardct(
    ctx: &mut SotaCtx,
    ctx_safe: &ImgContext,
    tmp_dir: &Path,
    cjxl: &Path,
    djxl: Option<&Path>,
    cjxl_ver: &str,
    djxl_ver: &str,
) -> Result<()> {
    let w = ctx.protocol.jxl_warmup;
    let r = ctx.protocol.jxl_runs;
    let mt = ctx.protocol.mt_threads.max(1);
    let ctx_simd = ImgContext::new(large_budget())?.with_simd_enabled(cfg!(feature = "simd"));
    let mt_exec = if mt > 1 {
        Some(RayonExecutor::new(mt as usize)?)
    } else {
        None
    };
    let mut cases: Vec<(&str, &str, &str, DecodedImage)> = vec![(
        "jxl_decode_vardct",
        "synth_rgb8_600x300_vardct_d1",
        "3",
        make_synth_rgb8_image(600, 300)?,
    )];
    if !ctx.skip_real_assets
        && let Some((_entry, bytes)) = ctx.try_load_asset("real_s0_wesaturate_photo_png")?
    {
        cases.push((
            "jxl_decode_vardct",
            "real_keong_500_vardct_d1",
            "3",
            ctx_safe.decode_bytes(&bytes)?,
        ));
    }
    // M23 W2 multi-MP JXL VarDCT rows (2268x1512 = 3.43 MP, 2 LFGroups).
    // Uses `jxl_decode_vardct_multimp` so the baseline `jxl-vs-djxl` (8) and
    // `jxl-vardct-vs-djxl` (2) matchup denominators in `app.js` stay unchanged.
    cases.push((
        "jxl_decode_vardct_multimp",
        "synth_rgb8_2268x1512_vardct_d1_e3",
        "3",
        make_synth_rgb8_image(2268, 1512)?,
    ));
    if !ctx.skip_real_assets
        && let Some((_entry, bytes)) = ctx.try_load_asset("real_s1_flower_png")?
    {
        let flower = ctx_safe.decode_bytes(&bytes)?;
        cases.push((
            "jxl_decode_vardct_multimp",
            "real_flower_2268x1512_vardct_d1_e3",
            "3",
            flower.clone(),
        ));
        cases.push((
            "jxl_decode_vardct_multimp",
            "real_flower_2268x1512_vardct_d1_e7",
            "7",
            flower,
        ));
    }
    for (workload_id, case_id, effort, src_img) in cases {
        let pam_in = tmp_dir.join(format!("{case_id}_in.pam"));
        let jxl_path = tmp_dir.join(format!("{case_id}.jxl"));
        write_pam_for_jxl(&pam_in, &src_img)?;
        let enc = Command::new(cjxl)
            .args(["-d", "1.0", "-e", effort, "--num_threads=1"])
            .arg(&pam_in)
            .arg(&jxl_path)
            .output()
            .context("running cjxl VarDCT")?;
        if !enc.status.success() {
            bail!("cjxl VarDCT failed on {case_id}");
        }
        let jxl_bytes = fs::read(&jxl_path)?;
        let jxl_sha = sha256_hex(&jxl_bytes);
        let variant = format!("vardct_xyb_d1_e{effort}");
        let (st_dec, dec) = time_op(w, r, 0, || Ok(ctx_safe.decode_bytes(&jxl_bytes)?))?;
        let inp = InputMeta {
            category: SotaCategory::Jxl,
            workload_id,
            input_id: case_id,
            format_family: "jxl",
            format_variant: &variant,
            vendor: None,
            width: dec.spec.width,
            height: dec.spec.height,
            frames: 1,
            input_bytes: u64::try_from(jxl_bytes.len()).unwrap_or(u64::MAX),
            input_sha256: Some(&jxl_sha),
        };
        let mut row_l = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-jxl-safe",
                label: "libimg JXL (native)",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st_dec),
            SotaParityStatus::Verified,
        );
        let safe_sha = sha256_hex(&dec.data);
        row_l.output_sha256 = Some(safe_sha.clone());
        let mut extra_rows: Vec<(SotaResultSpec, DecodedImage, String)> = Vec::new();
        if cfg!(feature = "simd") {
            let (st_s, dec_s) = time_op(w, r, 0, || Ok(ctx_simd.decode_bytes(&jxl_bytes)?))?;
            let s_sha = sha256_hex(&dec_s.data);
            let exact_vs_safe = s_sha == safe_sha;
            let mut row_s = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: "libimg-jxl-simd",
                    label: "libimg JXL (SIMD)",
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: UnsafeTier::IsolatedSimdAsm,
                    methodology: SotaMethodology::InProcess,
                    threads: 1,
                },
                Some(st_s),
                SotaParityStatus::Verified,
            );
            row_s.output_sha256 = Some(s_sha);
            if exact_vs_safe {
                row_s.exact_mismatches = Some(0);
            }
            let tag = if exact_vs_safe {
                "bit-exact vs safe".to_string()
            } else {
                let md_s = dec_s
                    .data
                    .iter()
                    .zip(&dec.data)
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                format!("max_diff={md_s} LSB vs safe")
            };
            extra_rows.push((row_s, dec_s, tag));
        }
        if let Some(ref exec) = mt_exec {
            let (st_m, dec_m) =
                time_op(w, r, 0, || Ok(ctx_simd.decode_jxl_with(&jxl_bytes, exec)?))?;
            let m_sha = sha256_hex(&dec_m.data);
            let ref_1t_sha = extra_rows
                .first()
                .and_then(|(r0, _, _)| r0.output_sha256.as_deref())
                .unwrap_or(&safe_sha);
            if m_sha != ref_1t_sha {
                bail!("JXL VarDCT {mt}T != 1T sha256 on {case_id}");
            }
            let (eng_id, eng_lbl, tier) = if cfg!(feature = "simd") {
                (
                    "libimg-jxl-simd",
                    "libimg JXL (SIMD)",
                    UnsafeTier::IsolatedSimdAsm,
                )
            } else {
                (
                    "libimg-jxl-safe",
                    "libimg JXL (native)",
                    UnsafeTier::ForbidUnsafe,
                )
            };
            let mut row_m = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: eng_id,
                    label: eng_lbl,
                    version: LIBIMG_VERSION,
                    is_libimg: true,
                    unsafe_tier: tier,
                    methodology: SotaMethodology::InProcess,
                    threads: mt,
                },
                Some(st_m),
                SotaParityStatus::Verified,
            );
            row_m.output_sha256 = Some(m_sha);
            row_m.exact_mismatches = Some(0);
            extra_rows.push((row_m, dec_m, format!("bit-exact vs 1T ({mt}T)")));
        }
        let mut dj_row_opt = None;
        if let Some(dj) = djxl {
            let pam_out = tmp_dir.join(format!("{case_id}_djxl.pam"));
            let (st_dj, ()) = time_op(w, r, 0, || {
                let out = Command::new(dj)
                    .args(["--num_threads=1"])
                    .arg(&jxl_path)
                    .arg(&pam_out)
                    .output()
                    .context("running djxl VarDCT")?;
                if !out.status.success() {
                    bail!("djxl VarDCT failed on {case_id}");
                }
                Ok(())
            })?;
            let dj_px = read_pam_pixels_ne(&pam_out)?;
            let score_vs_djxl = |row: &mut SotaResultSpec,
                                 img: &DecodedImage,
                                 extra: Option<&str>| {
                if dj_px.len() == img.data.len()
                    && img.spec.format.sample_type == libimg::SampleType::U8
                {
                    let mut md = 0u8;
                    let mut sq = 0.0f64;
                    for (&a, &b) in img.data.iter().zip(&dj_px) {
                        let d = a.abs_diff(b);
                        md = md.max(d);
                        let dn = f64::from(d) / 255.0;
                        sq += dn * dn;
                    }
                    let mse = sq / (img.data.len().max(1) as f64);
                    row.parity_status = SotaParityStatus::WithinTol;
                    if md > 0 {
                        row.exact_mismatches = None;
                    }
                    row.max_abs_err = Some(f64::from(md));
                    row.rmse = Some(mse.sqrt());
                    row.psnr_db = Some(psnr_from_mse(mse));
                    row.notes = Some(match extra {
                        Some(ex) => format!(
                            "cjxl {cjxl_ver} -d 1.0 -e {effort}; max_abs_err={md} LSB vs djxl {djxl_ver}; {ex}"
                        ),
                        None => format!(
                            "cjxl {cjxl_ver} -d 1.0 -e {effort}; max_abs_err={md} LSB vs djxl {djxl_ver}"
                        ),
                    });
                }
            };
            score_vs_djxl(&mut row_l, &dec, None);
            for (er, eimg, etag) in &mut extra_rows {
                score_vs_djxl(er, eimg, Some(etag.as_str()));
            }
            let dj_id = format!("djxl-{djxl_ver}");
            let dj_lbl = format!("djxl {djxl_ver} (CLI)");
            let dj_sha = sha256_hex(&dj_px);
            let mut r_dj = ctx.base_row(
                &inp,
                &EngineMeta {
                    id: &dj_id,
                    label: &dj_lbl,
                    version: djxl_ver,
                    is_libimg: false,
                    unsafe_tier: UnsafeTier::NativeCCpp,
                    methodology: SotaMethodology::CliSubprocess,
                    threads: 1,
                },
                Some(st_dj),
                SotaParityStatus::Reference,
            );
            r_dj.output_sha256 = Some(dj_sha);
            r_dj.notes = Some("CLI incl. spawn+PAM write".to_string());
            let mut dj_rows = vec![r_dj];
            if workload_id == "jxl_decode_vardct_multimp" && mt > 1 {
                let thr_arg = format!("--num_threads={mt}");
                let (st_dj_mt, ()) = time_op(w, r, 0, || {
                    let out = Command::new(dj)
                        .arg(&thr_arg)
                        .arg(&jxl_path)
                        .arg(&pam_out)
                        .output()
                        .context("running djxl VarDCT MT")?;
                    if !out.status.success() {
                        bail!("djxl VarDCT {mt}T failed on {case_id}");
                    }
                    Ok(())
                })?;
                let mut r_dj_mt = ctx.base_row(
                    &inp,
                    &EngineMeta {
                        id: &dj_id,
                        label: &dj_lbl,
                        version: djxl_ver,
                        is_libimg: false,
                        unsafe_tier: UnsafeTier::NativeCCpp,
                        methodology: SotaMethodology::CliSubprocess,
                        threads: mt,
                    },
                    Some(st_dj_mt),
                    SotaParityStatus::Reference,
                );
                let dj_mt_px = read_pam_pixels_ne(&pam_out)?;
                r_dj_mt.output_sha256 = Some(sha256_hex(&dj_mt_px));
                r_dj_mt.notes = Some(format!("CLI {mt}T incl. spawn+PAM write"));
                dj_rows.push(r_dj_mt);
            }
            dj_row_opt = Some(dj_rows);
        } else {
            row_l.notes = Some(format!("cjxl {cjxl_ver} -d 1.0 -e {effort}"));
            for (er, _, etag) in &mut extra_rows {
                er.notes = Some(format!("cjxl {cjxl_ver} -d 1.0 -e {effort}; {etag}"));
            }
        }
        ctx.push_row(row_l)?;
        for (er, _, _) in extra_rows {
            ctx.push_row(er)?;
        }
        if let Some(dj_rows) = dj_row_opt {
            for r_dj in dj_rows {
                ctx.push_row(r_dj)?;
            }
        }
    }
    Ok(())
}

/// Build the `icc_softproof` Display P3 fixture: 75% moderate-chroma proxy plus
/// a 25% bottom-right quadrant of saturated Display P3 primaries/secondaries
/// outside sRGB so the benchmark exercises the `delta_e_76_xyz_d50` round-trip leg.
fn make_synth_p3_softproof_fixture(side: u32) -> Vec<[f32; 4]> {
    let mut buf = make_synth_mudroom_proxy(side, 0.0, 0.1, 4.0);
    let half = side / 2;
    let span = (side - half).max(1) as f32;
    let w = side as usize;
    for y in half..side {
        let v = ((y - half) as f32) / span;
        for x in half..side {
            let u = ((x - half) as f32) / span;
            let rgb = if u < 0.5 && v < 0.5 {
                // Saturated Display P3 red -> orange-red (outside sRGB).
                [0.85 + 0.3 * u, 0.3 * v, 0.0]
            } else if u >= 0.5 && v < 0.5 {
                // Saturated Display P3 green -> yellow-green (outside sRGB).
                [0.3 * (u - 0.5), 0.85 + 0.3 * v, 0.0]
            } else if u < 0.5 {
                // Saturated Display P3 cyan-green (outside sRGB).
                [0.0, 0.85 + 0.3 * u, 0.5 + 0.8 * (v - 0.5)]
            } else {
                // Saturated Display P3 magenta-red (outside sRGB).
                [0.85 + 0.3 * (u - 0.5), 0.0, 0.4 + 0.8 * (v - 0.5)]
            };
            buf[(y as usize) * w + (x as usize)] = [rgb[0], rgb[1], rgb[2], 1.0];
        }
    }
    buf
}

fn make_synth_mudroom_proxy(side: u32, ev: f32, warm: f32, chroma: f32) -> Vec<[f32; 4]> {
    let gain = ev.exp2();
    let mut out = Vec::with_capacity((side as usize) * (side as usize));
    for y in 0..side {
        let v = (y as f32) / ((side - 1).max(1) as f32);
        for x in 0..side {
            let u = (x as f32) / ((side - 1).max(1) as f32);
            let lum = 0.02 + 0.55 * (0.65 * v + 0.35 * u).powf(1.4);
            let (dr, dg, db) = if u < 0.35 {
                (0.0, 0.0, 0.0)
            } else if u < 0.7 {
                (0.14 * lum, 0.02 * lum, -0.10 * lum)
            } else {
                (-0.08 * lum, 0.08 * lum, -0.02 * lum)
            };
            out.push([
                ((lum + dr * chroma) * gain * (1.0 + warm)).max(0.0),
                ((lum + dg * chroma) * gain).max(0.0),
                ((lum + db * chroma) * gain * (1.0 - warm)).max(0.0),
                1.0,
            ]);
        }
    }
    out
}

fn run_mudroom_primitives(
    ctx: &mut SotaCtx,
    budget: &ResourceBudget,
    w: u32,
    r: u32,
) -> Result<()> {
    let runs = r.max(7);
    // Cull telemetry (512x512 & 1024x1024, with and without flat-patch MAD noise).
    for (side, noise) in [(512u32, false), (512, true), (1024, true)] {
        let buf = make_synth_mudroom_proxy(side, 0.0, 0.0, 1.0);
        let opts = libimg::CullOptions {
            compute_noise: noise,
            ..libimg::CullOptions::default()
        };
        let (st, tel) = time_op(w, runs, 20, || {
            Ok(libimg::compute_cull_telemetry(
                side, side, &buf, &opts, budget,
            )?)
        })?;
        let id = if noise {
            format!("synth_proxy_{side}x{side}_noise")
        } else {
            format!("synth_proxy_{side}x{side}")
        };
        let inp = InputMeta {
            category: SotaCategory::ColorScience,
            workload_id: "cull_telemetry",
            input_id: &id,
            format_family: "rgba_f32",
            format_variant: if noise {
                "linear_with_mad"
            } else {
                "linear_fast"
            },
            vendor: None,
            width: side,
            height: side,
            frames: 1,
            input_bytes: u64::try_from(buf.len() * 16).unwrap_or(u64::MAX),
            input_sha256: None,
        };
        let mut row = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-cull-safe",
                label: "libimg Cull Telemetry",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st),
            SotaParityStatus::Verified,
        );
        row.notes = Some(format!(
            "8x8 sharpness+blur+clip+pHash({:#018x})+dHash{}",
            tel.phash,
            if noise { "+MAD" } else { "" }
        ));
        ctx.push_row(row)?;
    }

    // LookProfile deterministic OKLab solver (256x256 & 512x512, < 3 ms target).
    let hero = make_synth_mudroom_proxy(256, 0.0, 0.0, 1.0);
    let profile = libimg::extract_look_profile(256, 256, &hero, budget)?;
    for side in [256u32, 512u32] {
        let proxy = make_synth_mudroom_proxy(side, -0.7, 0.05, 0.9);
        let (st, res) = time_op(w, runs, 20, || {
            Ok(libimg::solve_look_profile(
                side, side, &proxy, &profile, budget,
            )?)
        })?;
        let id = format!("synth_proxy_{side}x{side}");
        let inp = InputMeta {
            category: SotaCategory::ColorScience,
            workload_id: "look_profile_solve",
            input_id: &id,
            format_family: "rgba_f32",
            format_variant: "oklab_gauss_newton",
            vendor: None,
            width: side,
            height: side,
            frames: 1,
            input_bytes: u64::try_from(proxy.len() * 16).unwrap_or(u64::MAX),
            input_sha256: None,
        };
        let mut row = ctx.base_row(
            &inp,
            &EngineMeta {
                id: "libimg-look-safe",
                label: "libimg LookProfile Solver",
                version: LIBIMG_VERSION,
                is_libimg: true,
                unsafe_tier: UnsafeTier::ForbidUnsafe,
                methodology: SotaMethodology::InProcess,
                threads: 1,
            },
            Some(st),
            SotaParityStatus::Verified,
        );
        row.rmse = Some(f64::from(res.residual_l));
        row.max_abs_err = Some(f64::from(res.residual_c));
        row.notes = Some(format!(
            "status={:?} ev={:+.3} res_l={:.4} res_c={:.4}",
            res.status, res.delta.ev_delta, res.residual_l, res.residual_c
        ));
        ctx.push_row(row)?;
    }

    // ICC soft-proofing (512x512 Display P3 -> sRGB -> Display P3, BPC + OOG mask).
    let side = 512u32;
    let p3_buf = make_synth_p3_softproof_fixture(side);
    let mut dst_buf = vec![[0.0f32; 4]; p3_buf.len()];
    let p3 = libimg::ops::ColorProfile::display_p3();
    let srgb = libimg::ops::ColorProfile::srgb();
    let sp_tf = libimg::SoftProofTransform::new(
        &p3,
        &srgb,
        &p3,
        libimg::SoftProofOptions::default(),
        budget,
    )?;
    let (st_sp, rep) = time_op(w, runs, 20, || {
        Ok(sp_tf.apply_rgba_f32(&p3_buf, &mut dst_buf, false, budget)?)
    })?;
    let sp_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "icc_softproof",
        input_id: "synth_p3_to_srgb_512x512",
        format_family: "rgba_f32",
        format_variant: "relcol_bpc_oog_mask",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: u64::try_from(p3_buf.len() * 16).unwrap_or(u64::MAX),
        input_sha256: None,
    };
    let mut r_sp = ctx.base_row(
        &sp_inp,
        &EngineMeta {
            id: "libimg-softproof-safe",
            label: "libimg ICC Soft-Proof",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_sp),
        SotaParityStatus::Verified,
    );
    r_sp.notes = Some(format!(
        "oog={:.2}% max_dE76={:.2}",
        rep.out_of_gamut_pct, rep.max_gamut_delta_e
    ));
    ctx.push_row(r_sp)?;

    // Output-PPI / media sharpening (512x512 Matte 300 PPI).
    let sh_opts = libimg::OutputSharpenOptions {
        media: libimg::PrintMedia::Matte,
        ..libimg::OutputSharpenOptions::default()
    };
    let (st_sh, ()) = time_op(w, runs, 20, || {
        dst_buf.copy_from_slice(&p3_buf);
        Ok(libimg::sharpen_for_output_rgba_f32(
            side,
            side,
            &mut dst_buf,
            &sh_opts,
            budget,
        )?)
    })?;
    let sh_inp = InputMeta {
        workload_id: "output_sharpen",
        input_id: "synth_matte_300ppi_512x512",
        format_variant: "matte_300ppi_14in",
        ..sp_inp
    };
    let mut r_sh = ctx.base_row(
        &sh_inp,
        &EngineMeta {
            id: "libimg-sharpen-safe",
            label: "libimg Output Sharpen",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_sh),
        SotaParityStatus::Verified,
    );
    let (sig, gain) = sh_opts.resolved_kernel_params();
    r_sh.notes = Some(format!(
        "sigma={sig:.2}px strength={gain:.2} (incl. buf copy)"
    ));
    ctx.push_row(r_sh)?;

    // 1D/3D `.cube` LUT parse & apply (33^3 tetrahedral/trilinear + 1024-entry 1D).
    let mut cube3d_txt = String::with_capacity(33 * 33 * 33 * 28 + 64);
    cube3d_txt.push_str("TITLE \"synth_warm_33\"\nLUT_3D_SIZE 33\n");
    for bi in 0..33u32 {
        let bf = (bi as f32) / 32.0;
        for gi in 0..33u32 {
            let gf = (gi as f32) / 32.0;
            for ri in 0..33u32 {
                let rf = (ri as f32) / 32.0;
                let ro = (rf * 1.04 + 0.01 * gf).clamp(0.0, 1.0);
                let go = (gf * 1.00 + 0.005 * rf).clamp(0.0, 1.0);
                let bo = (bf * 0.95).clamp(0.0, 1.0);
                std::fmt::Write::write_fmt(
                    &mut cube3d_txt,
                    format_args!("{ro:.6} {go:.6} {bo:.6}\n"),
                )?;
            }
        }
    }
    let mut cube1d_txt = String::with_capacity(1024 * 28 + 64);
    cube1d_txt.push_str("TITLE \"synth_curve_1024\"\nLUT_1D_SIZE 1024\n");
    for i in 0..1024u32 {
        let t = (i as f32) / 1023.0;
        let s = t * t * (3.0 - 2.0 * t);
        std::fmt::Write::write_fmt(&mut cube1d_txt, format_args!("{s:.6} {s:.6} {s:.6}\n"))?;
    }
    let lut_eng = EngineMeta {
        id: "libimg-lut-safe",
        label: "libimg .cube LUT",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let (st_lp, lut3d) = time_op(w, runs, 20, || {
        Ok(libimg::parse_cube_lut(cube3d_txt.as_bytes(), budget)?)
    })?;
    let lp_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "cube_lut_parse",
        input_id: "synth_cube_3d_33",
        format_family: "cube",
        format_variant: "lut_3d_33",
        vendor: None,
        width: 0,
        height: 0,
        frames: 1,
        input_bytes: u64::try_from(cube3d_txt.len()).unwrap_or(u64::MAX),
        input_sha256: None,
    };
    let mut r_lp = ctx.base_row(&lp_inp, &lut_eng, Some(st_lp), SotaParityStatus::Verified);
    r_lp.notes = Some(format!("35937 RGB triplets ({} B)", cube3d_txt.len()));
    ctx.push_row(r_lp)?;

    let lut1d = libimg::parse_cube_lut(cube1d_txt.as_bytes(), budget)?;
    for (id, variant, lut, interp) in [
        (
            "synth_512x512_cube3d_33_tetra",
            "lut_3d_33_tetrahedral",
            &lut3d,
            libimg::ClutInterpolation::Tetrahedral,
        ),
        (
            "synth_512x512_cube3d_33_trilin",
            "lut_3d_33_trilinear",
            &lut3d,
            libimg::ClutInterpolation::Trilinear,
        ),
        (
            "synth_512x512_cube1d_1024",
            "lut_1d_1024_linear",
            &lut1d,
            libimg::ClutInterpolation::Tetrahedral,
        ),
    ] {
        let lopts = libimg::LutApplyOptions {
            interpolation: interp,
            color_space: libimg::LutColorSpace::LinearSrgb,
            strength: 1.0,
        };
        let (st_la, ()) = time_op(w, runs, 20, || {
            dst_buf.copy_from_slice(&p3_buf);
            Ok(libimg::apply_cube_lut_rgba_f32(&mut dst_buf, lut, lopts)?)
        })?;
        let la_inp = InputMeta {
            workload_id: "cube_lut_apply",
            input_id: id,
            format_variant: variant,
            ..sp_inp
        };
        let mut r_la = ctx.base_row(&la_inp, &lut_eng, Some(st_la), SotaParityStatus::Verified);
        r_la.notes = Some("linear_srgb strength=1.0 (incl. buf copy)".to_string());
        ctx.push_row(r_la)?;
    }

    // Deterministic ContactSheet composition (16 x 256x256 RGB8 -> 4x4 192x192 cells).
    let th_side = 256u32;
    let th_spec = libimg::ImageSpec::new(th_side, th_side, libimg::PixelFormat::RGB8)?;
    let mut th_bufs: Vec<Vec<u8>> = Vec::with_capacity(16);
    for fi in 0u32..16 {
        let mut buf = vec![0u8; (th_side as usize) * (th_side as usize) * 3];
        for y in 0..th_side {
            for x in 0..th_side {
                let o = ((y * th_side + x) as usize) * 3;
                buf[o] = (x.wrapping_add(fi * 13) & 0xFF) as u8;
                buf[o + 1] = (y.wrapping_add(fi * 7) & 0xFF) as u8;
                buf[o + 2] = ((x ^ y) & 0xFF) as u8;
            }
        }
        th_bufs.push(buf);
    }
    let sheet_spec = libimg::ContactSheetSpec {
        columns: 4,
        cell_width: 192,
        cell_height: 192,
        padding: 2,
        border_px: 1,
        draw_frame_indices: true,
        ..libimg::ContactSheetSpec::default()
    };
    let sheet_eng = EngineMeta {
        id: "libimg-sheet-safe",
        label: "libimg ContactSheet",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    for (id, variant, mode) in [
        (
            "synth_16x256_4x4_fit",
            "grid_4x4_fit_badges",
            libimg::ContactSheetCellMode::Fit,
        ),
        (
            "synth_16x256_4x4_focus_crop",
            "grid_4x4_focus_crop_badges",
            libimg::ContactSheetCellMode::FocusCrop {
                center_x: 128,
                center_y: 128,
            },
        ),
    ] {
        let items: Vec<libimg::ContactSheetItem<'_>> = th_bufs
            .iter()
            .enumerate()
            .map(|(idx, data)| libimg::ContactSheetItem {
                frame_index: u32::try_from(idx).unwrap_or(u32::MAX),
                spec: &th_spec,
                data,
                mode,
            })
            .collect();
        let (st_cs, sheet) = time_op(w, runs, 20, || {
            Ok(libimg::compose_contact_sheet(&items, &sheet_spec, budget)?)
        })?;
        let cs_inp = InputMeta {
            category: SotaCategory::ColorScience,
            workload_id: "contact_sheet_compose",
            input_id: id,
            format_family: "rgb8",
            format_variant: variant,
            vendor: None,
            width: th_side,
            height: th_side,
            frames: 16,
            input_bytes: u64::from(th_side) * u64::from(th_side) * 3 * 16,
            input_sha256: None,
        };
        let mut r_cs = ctx.base_row(&cs_inp, &sheet_eng, Some(st_cs), SotaParityStatus::Verified);
        r_cs.output_sha256 = Some(sha256_hex(&sheet.data));
        r_cs.notes = Some(format!(
            "16 cells -> {}x{} RGBA8 ({} B, border+badges)",
            sheet.spec.width,
            sheet.spec.height,
            sheet.data.len()
        ));
        ctx.push_row(r_cs)?;
    }
    Ok(())
}

fn make_synth_warm_cube_lut(size: u32, budget: &ResourceBudget) -> Result<libimg::CubeLut> {
    let n = size.max(2);
    let denom = (n - 1) as f32;
    let mut txt = String::with_capacity((n as usize).pow(3) * 28 + 64);
    std::fmt::Write::write_fmt(
        &mut txt,
        format_args!("TITLE \"synth_warm_{n}\"\nLUT_3D_SIZE {n}\n"),
    )?;
    for bi in 0..n {
        let bf = (bi as f32) / denom;
        for gi in 0..n {
            let gf = (gi as f32) / denom;
            for ri in 0..n {
                let rf = (ri as f32) / denom;
                let ro = (rf * 1.04 + 0.01 * gf).clamp(0.0, 1.0);
                let go = (gf * 1.00 + 0.005 * rf).clamp(0.0, 1.0);
                let bo = (bf * 0.95).clamp(0.0, 1.0);
                std::fmt::Write::write_fmt(&mut txt, format_args!("{ro:.6} {go:.6} {bo:.6}\n"))?;
            }
        }
    }
    Ok(libimg::parse_cube_lut(txt.as_bytes(), budget)?)
}

fn run_m23_raw_ingest_and_pipeline(
    ctx: &mut SotaCtx,
    budget: &ResourceBudget,
    w: u32,
    r: u32,
) -> Result<()> {
    let runs = r.max(3);
    let (cw, ch) = (252u32, 192u32);
    let bodies: [(&str, &str, CfaPattern, [f32; 3], f32); 4] = [
        (
            "cam_a_rggb.dng",
            "SynthBody-A",
            CfaPattern::Rggb,
            [0.52, 1.0, 0.68],
            1.0,
        ),
        (
            "cam_b_bggr.dng",
            "SynthBody-B",
            CfaPattern::Bggr,
            [0.58, 1.0, 0.62],
            0.92,
        ),
        (
            "cam_c_grbg.dng",
            "SynthBody-C",
            CfaPattern::Grbg,
            [0.49, 1.0, 0.74],
            1.08,
        ),
        (
            "cam_d_xtrans.dng",
            "SynthBody-X",
            CfaPattern::XTrans6x6,
            [0.55, 1.0, 0.66],
            0.96,
        ),
    ];
    let mut dng_batch: Vec<(&str, Vec<u8>)> = Vec::with_capacity(bodies.len());
    let mut total_in = 0u64;
    for (name, model, pattern, neutral, gain) in bodies {
        let mosaic = build_chart_mosaic(cw, ch, pattern, |x, y| {
            let [rr, gg, bb] = synth_demosaic_chart(cw, ch, x, y);
            [
                (rr * gain).clamp(0.0, 1.0),
                (gg * gain).clamp(0.0, 1.0),
                (bb * gain).clamp(0.0, 1.0),
            ]
        })?;
        let mut meta = DngMetadata::from_mosaic(&mosaic)?;
        meta.make = Some("libimg".to_string());
        meta.model = Some(model.to_string());
        meta.unique_camera_model = Some(format!("libimg {model}"));
        meta.black_level = Some([512.0; 4]);
        meta.white_level = Some([16383.0; 4]);
        meta.as_shot_neutral = Some(neutral);
        meta.calibration_illuminant1 = Some(21);
        meta.color_matrix_1 = Some(XYZ_D65_TO_SRGB);
        let bytes = encode_dng(&mosaic, &meta, &DngWriteOptions::default())?;
        total_in = total_in.saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
        dng_batch.push((name, bytes));
    }

    let agent_ctx = libimg_agent::AgentContext::new(budget.clone())?;
    let probe_opts = libimg_agent::AgentProbeOptions::default();
    let simd = cfg!(feature = "simd");
    let tier = if simd {
        UnsafeTier::IsolatedSimdAsm
    } else {
        UnsafeTier::ForbidUnsafe
    };

    // (a) Synthetic 4-camera DNG ingest: probe --agent + cluster + decode + SmartRAW Neutral.
    let (st_ing, (ok_cnt, ing_digest)) = time_op(w.min(1), runs, 0, || {
        let mut recs = Vec::with_capacity(dng_batch.len());
        let mut hasher = Sha256::new();
        for (idx, (name, bytes)) in dng_batch.iter().enumerate() {
            let src = SliceSource::new(bytes);
            recs.push(libimg_agent::probe_agent_source(
                idx,
                name,
                &src,
                &probe_opts,
                &agent_ctx,
            ));
            let dng = libimg::raw::decode_dng_with_simd(bytes, budget, simd)?;
            let params = DevelopParams::from_dng_metadata(&dng.metadata, None)?
                .with_smart_raw_preset(libimg::raw::SmartRawPreset::Neutral);
            let px = develop_raw_pixels_with_simd(&dng.mosaic, &params, budget, simd)?;
            hasher.update(sha256_rgba_f32_le(&px).as_bytes());
        }
        libimg_agent::cluster_agent_records(&mut recs, &probe_opts)?;
        let ok = recs.iter().filter(|rec| rec.ok).count();
        Ok((ok, hex::encode(hasher.finalize())))
    })?;
    if ok_cnt != dng_batch.len() {
        bail!(
            "raw_multicam_ingest expected {} ok records, got {ok_cnt}",
            dng_batch.len()
        );
    }
    let ing_eng = EngineMeta {
        id: if simd {
            "libimg-ingest-simd"
        } else {
            "libimg-ingest-safe"
        },
        label: "libimg Multi-Cam Ingest",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: tier,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let mut r_ing = ctx.base_row(
        &InputMeta {
            category: SotaCategory::ColorScience,
            workload_id: "raw_multicam_ingest",
            input_id: "synth_multicam_4x252x192_dng",
            format_family: "dng",
            format_variant: "rggb_bggr_grbg_xtrans_smartraw",
            vendor: None,
            width: cw,
            height: ch,
            frames: 4,
            input_bytes: total_in,
            input_sha256: None,
        },
        &ing_eng,
        Some(st_ing),
        SotaParityStatus::Verified,
    );
    r_ing.cases_passed = Some(u32::try_from(ok_cnt).unwrap_or(u32::MAX));
    r_ing.output_sha256 = Some(ing_digest);
    r_ing.notes = Some(
        "4 DNG bodies (RGGB/BGGR/GRBG/X-Trans): probe+cluster+decode+SmartRAW Neutral".to_string(),
    );
    ctx.push_row(r_ing)?;

    // (b) Optional local pinned CC0 multi-camera RAW ingest (zero network; does not
    //     increment `skipped_missing_assets` when cached RAWs are absent).
    if !ctx.skip_real_assets {
        let mut search_dirs = vec![ctx.cache_dir.clone()];
        search_dirs.extend(crate::procure::persistent_corpus_dirs());
        let mut local_raws: Vec<(CorpusAssetEntry, Vec<u8>)> = Vec::new();
        let mut local_bytes = 0u64;
        for aid in [
            "real_s1_sigma_fp_dng",
            "real_s1_canon_5d3_dng",
            "real_s2_sony_a7s_arw",
            "real_s2_fuji_xt2_raf",
            "real_s2_nikon_d3_nef",
            "real_s2_canon_r6_cr3",
        ] {
            if let Some(entry) = ctx.assets.get(aid)
                && let Some(path) = crate::procure::find_verified_corpus_asset(entry, &search_dirs)
            {
                let bytes = fs::read(&path)?;
                local_bytes =
                    local_bytes.saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
                local_raws.push((entry.clone(), bytes));
            }
        }
        if local_raws.len() >= 2 {
            let (st_loc, (loc_ok, loc_sha)) = time_op(w.min(1), r.max(1), 0, || {
                let mut recs = Vec::with_capacity(local_raws.len());
                for (idx, (entry, bytes)) in local_raws.iter().enumerate() {
                    let src = SliceSource::new(bytes);
                    recs.push(libimg_agent::probe_agent_source(
                        idx,
                        &entry.asset_id,
                        &src,
                        &probe_opts,
                        &agent_ctx,
                    ));
                }
                libimg_agent::cluster_agent_records(&mut recs, &probe_opts)?;
                let ok = recs.iter().filter(|rec| rec.ok).count();
                let mut out = Vec::with_capacity(local_raws.len() * 512);
                libimg_agent::write_agent_probe_ndjson(&recs, &mut out)?;
                Ok((ok, sha256_hex(&out)))
            })?;
            if loc_ok != local_raws.len() {
                bail!(
                    "raw_multicam_ingest (local_cc0_multicam_raw) expected {} ok records, got {loc_ok}",
                    local_raws.len()
                );
            }
            let max_w = local_raws.iter().map(|(e, _)| e.width).max().unwrap_or(1);
            let max_h = local_raws.iter().map(|(e, _)| e.height).max().unwrap_or(1);
            let mut r_loc = ctx.base_row(
                &InputMeta {
                    category: SotaCategory::ColorScience,
                    workload_id: "raw_multicam_ingest",
                    input_id: "local_cc0_multicam_raw",
                    format_family: "raw",
                    format_variant: "probe_agent_ndjson_cached",
                    vendor: None,
                    width: max_w,
                    height: max_h,
                    frames: u32::try_from(local_raws.len()).unwrap_or(u32::MAX),
                    input_bytes: local_bytes,
                    input_sha256: None,
                },
                &ing_eng,
                Some(st_loc),
                SotaParityStatus::Verified,
            );
            r_loc.cases_passed = Some(u32::try_from(loc_ok).unwrap_or(u32::MAX));
            r_loc.output_sha256 = Some(loc_sha);
            r_loc.notes = Some(format!(
                "{}/{} cached CC0 RAWs probed+clustered (NDJSON)",
                loc_ok,
                local_raws.len()
            ));
            ctx.push_row(r_loc)?;
        }
    }

    // (c) End-to-end stateless pure-image Mudroom batch workflow:
    //     probe --agent -> SmartRAW -> .cube LUT -> ICC soft-proof ->
    //     in-memory srcset export -> 2x2 contact sheet -> 3-way XMP sidecar merge.
    let lut9 = make_synth_warm_cube_lut(9, budget)?;
    let lut_opts = libimg::LutApplyOptions {
        interpolation: libimg::ClutInterpolation::Tetrahedral,
        color_space: libimg::LutColorSpace::LinearSrgb,
        strength: 0.75,
    };
    let p3 = libimg::ops::ColorProfile::display_p3();
    let srgb = libimg::ops::ColorProfile::srgb();
    let sp_tf = libimg::SoftProofTransform::new(
        &p3,
        &srgb,
        &srgb,
        libimg::SoftProofOptions::default(),
        budget,
    )?;
    let rgb_spec = libimg::ImageSpec::new(cw, ch, libimg::PixelFormat::RGB8)?;
    let sheet_spec = libimg::ContactSheetSpec {
        columns: 2,
        cell_width: 128,
        cell_height: 96,
        padding: 2,
        border_px: 1,
        draw_frame_indices: true,
        ..libimg::ContactSheetSpec::default()
    };
    let srcset_dag = libimg_agent::DagDocument {
        version: libimg_agent::DAG_SCHEMA_VERSION.to_owned(),
        name: None,
        source: None,
        mask: None,
        sink: None,
        sinks: Vec::new(),
        srcset: Some(libimg_agent::DagSrcsetSpec {
            from: None,
            out_dir: None,
            stem: Some("frame".to_owned()),
            widths: vec![128, 252],
            formats: vec!["jpeg".to_owned(), "webp".to_owned()],
            color_spaces: vec![libimg_agent::ExportColorSpace::Srgb],
            metadata_policy: libimg_agent::DagMetadataPolicy::WebSafe,
            embed_icc: None,
            allow_upscale: false,
            multichannel_gain_map: false,
        }),
        nodes: Vec::new(),
    };
    let xmp_base = libimg::XmpDocument::new();
    let mut xmp_ours = libimg::XmpDocument::new();
    xmp_ours.metadata.rating = Some(4);
    let mut xmp_theirs = libimg::XmpDocument::new();
    xmp_theirs.metadata.label = Some("Green".to_owned());

    let (st_pipe, (exported_cnt, exported_bytes, pipe_sha)) = time_op(w.min(1), runs, 0, || {
        let mut recs = Vec::with_capacity(dng_batch.len());
        for (idx, (name, bytes)) in dng_batch.iter().enumerate() {
            let src = SliceSource::new(bytes);
            recs.push(libimg_agent::probe_agent_source(
                idx,
                name,
                &src,
                &probe_opts,
                &agent_ctx,
            ));
        }
        libimg_agent::cluster_agent_records(&mut recs, &probe_opts)?;
        let mut ndjson = Vec::with_capacity(2048);
        libimg_agent::write_agent_probe_ndjson(&recs, &mut ndjson)?;

        let mut hasher = Sha256::new();
        hasher.update(&ndjson);
        let mut thumbs: Vec<Vec<u8>> = Vec::with_capacity(dng_batch.len());
        let mut proofed = vec![[0.0f32; 4]; (cw as usize) * (ch as usize)];
        let mut n_out = 0usize;
        let mut b_out = 0u64;
        for (_name, bytes) in &dng_batch {
            let dng = libimg::raw::decode_dng_with_simd(bytes, budget, simd)?;
            let params = DevelopParams::from_dng_metadata(&dng.metadata, None)?
                .with_smart_raw_preset(libimg::raw::SmartRawPreset::Neutral);
            let mut px = develop_raw_pixels_with_simd(&dng.mosaic, &params, budget, simd)?;
            lut9.apply_rgba_f32_with_options(&mut px, lut_opts)?;
            // Intentionally interpret sRGB-encoded develop_raw_pixels output as Display P3
            // to exercise the P3->sRGB soft-proof and out-of-gamut path.
            for p in &mut px {
                *p = libimg::ops::color::eval_linear_to_srgb(*p);
            }
            let _rep = sp_tf.apply_rgba_f32(&px, &mut proofed, false, budget)?;
            let mut rgb8 = Vec::with_capacity(proofed.len() * 3);
            for p in &proofed {
                rgb8.push((p[0].clamp(0.0, 1.0) * 255.0).round() as u8);
                rgb8.push((p[1].clamp(0.0, 1.0) * 255.0).round() as u8);
                rgb8.push((p[2].clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            let master_png = libimg::encode_png_with_simd(&rgb_spec, &rgb8, simd)?;
            let msrc = SliceSource::new(&master_png);
            let rep =
                libimg_agent::run_dag_source(&srcset_dag, &msrc, None, None, None, &agent_ctx)?;
            let manifest = rep
                .manifest
                .context("mudroom_pipeline_batch srcset missing manifest")?;
            n_out += manifest.outputs.len();
            b_out = b_out.saturating_add(manifest.total_bytes);
            hasher.update(manifest.content_hash.as_bytes());
            let merged = libimg::merge_xmp_disjoint(&xmp_base, &xmp_ours, &xmp_theirs, budget)?;
            if !merged.is_clean() {
                bail!("unexpected XMP conflict in mudroom_pipeline_batch");
            }
            let xml = merged.document.to_xml_with_budget(budget)?;
            hasher.update(xml.as_bytes());
            thumbs.push(rgb8);
        }
        let items: Vec<libimg::ContactSheetItem<'_>> = thumbs
            .iter()
            .enumerate()
            .map(|(idx, data)| libimg::ContactSheetItem {
                frame_index: u32::try_from(idx).unwrap_or(u32::MAX),
                spec: &rgb_spec,
                data,
                mode: libimg::ContactSheetCellMode::Fit,
            })
            .collect();
        let sheet = libimg::compose_contact_sheet(&items, &sheet_spec, budget)?;
        hasher.update(&sheet.data);
        Ok((n_out, b_out, hex::encode(hasher.finalize())))
    })?;
    let mut r_pipe = ctx.base_row(
        &InputMeta {
            category: SotaCategory::ColorScience,
            workload_id: "mudroom_pipeline_batch",
            input_id: "synth_mudroom_4x252x192_dng",
            format_family: "dng",
            format_variant: "probe_smartraw_lut_proof_srcset_sheet_xmp",
            vendor: None,
            width: cw,
            height: ch,
            frames: 4,
            input_bytes: total_in,
            input_sha256: None,
        },
        &EngineMeta {
            id: if simd {
                "libimg-pipeline-simd"
            } else {
                "libimg-pipeline-safe"
            },
            label: "libimg Mudroom Pipeline",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: tier,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_pipe),
        SotaParityStatus::Verified,
    );
    r_pipe.cases_passed = Some(u32::try_from(exported_cnt).unwrap_or(u32::MAX));
    r_pipe.output_sha256 = Some(pipe_sha);
    r_pipe.notes = Some(format!(
        "4 DNGs -> {exported_cnt} srcset outputs ({exported_bytes} B) + 2x2 sheet + 4 clean XMP merges"
    ));
    ctx.push_row(r_pipe)?;
    Ok(())
}

// ============================================================================
// 8. M25 W1/W2 & style-match/geometry SOTA rows (denominator-preserving)
// ============================================================================

fn make_m25_synth_bayer_mosaic(side: u32) -> Result<RawMosaicBuffer> {
    let s = side.max(16) & !1;
    let mut samples = Vec::with_capacity((s as usize) * (s as usize));
    let denom = (s - 1).max(1) as f64;
    for y in 0..s {
        let fy = f64::from(y) / denom;
        let py = ((y / 8) % 6) as f64 / 5.0;
        for x in 0..s {
            let fx = f64::from(x) / denom;
            let px = ((x / 8) % 6) as f64 / 5.0;
            let r = (0.04 + 0.55 * fx + 0.30 * px + 0.08 * (fy * std::f64::consts::TAU).sin())
                .clamp(0.0, 1.0);
            let g = (0.04 + 0.55 * fy + 0.30 * py + 0.08 * (fx * std::f64::consts::TAU).cos())
                .clamp(0.0, 1.0);
            let b = (0.06
                + 0.45 * (1.0 - 0.5 * (fx + fy))
                + 0.35 * (((x / 8 + y / 8) % 5) as f64 / 4.0))
                .clamp(0.0, 1.0);
            let v = match (y & 1, x & 1) {
                (0, 0) => r,
                (1, 1) => b,
                _ => g,
            };
            samples.push((v * 16_383.0).round() as u16);
        }
    }
    Ok(RawMosaicBuffer::new(
        s,
        s,
        CfaPattern::Rggb,
        BitDepth::new(14)?,
        samples,
    )?)
}

fn make_m25_synth_rgba(side: u32) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity((side as usize) * (side as usize));
    let denom = (side - 1).max(1) as f32;
    for y in 0..side {
        let fy = (y as f32) / denom;
        for x in 0..side {
            let fx = (x as f32) / denom;
            let r = 0.05 + 0.70 * fx + 0.18 * (fy * 12.566_37).sin().abs();
            let g = 0.06 + 0.65 * fy + 0.20 * ((fx + fy) * 9.424_77).cos().abs();
            let b = 0.08 + 0.55 * (1.0 - fx * 0.6) + 0.15 * (fx * 18.849_55).sin().abs();
            out.push([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0]);
        }
    }
    out
}

fn make_m25_synth_style_profile(
    with_spatial: bool,
    budget: &ResourceBudget,
) -> Result<(libimg::StyleProfile, libimg::CubeLut)> {
    let lut = make_synth_warm_cube_lut(17, budget)?;
    let ref_src = make_m25_synth_rgba(16);
    let ref_tgt: Vec<[f32; 4]> = ref_src
        .iter()
        .map(|p| {
            [
                (p[0] * 1.06 + 0.01).clamp(0.0, 0.96),
                (p[1] * 0.99 + 0.01).clamp(0.0, 0.96),
                (p[2] * 0.92 + 0.02).clamp(0.0, 0.96),
                1.0,
            ]
        })
        .collect();
    let target_look = libimg::ops::extract_look_profile(16, 16, &ref_tgt, budget)?;
    let reference_source_headroom =
        libimg::ops::measure_headroom_rgba_f32(16, 16, &ref_src, 0.995, budget)?;
    let target_headroom = libimg::ops::measure_headroom_rgba_f32(16, 16, &ref_tgt, 0.995, budget)?;
    let spatial = if with_spatial {
        libimg::SpatialStages {
            vignette: Some(libimg::VignetteStage {
                k2: -0.22,
                k4: 0.04,
                center: [0.5, 0.5],
            }),
            halation: Some(libimg::HalationStage {
                threshold: 0.58,
                bloom_strength: 0.14,
                bloom_radius: 2.0,
                halation_strength: 0.16,
                halation_radius: 2.5,
                tint: [1.0, 0.25, 0.05],
            }),
            clarity: Some(libimg::ClarityStage {
                amount: 0.22,
                radius: 2.0,
                edge_eps: 0.015,
            }),
            sharpen: Some(libimg::SharpenStage {
                amount: 0.35,
                radius: 1.0,
                threshold: 0.005,
            }),
            grain: Some(libimg::GrainStage {
                strength: 0.012,
                size: 1.5,
                shadow_weight: 1.0,
                midtone_weight: 1.0,
                highlight_weight: 0.4,
                chroma_ratio: 0.25,
                seed: 2025,
            }),
        }
    } else {
        libimg::SpatialStages::default()
    };
    let profile = libimg::StyleProfile {
        version: libimg::STYLE_PROFILE_VERSION,
        name: Some("m25-sota-style".to_string()),
        sensor_dcp_path: None,
        residual_lut_path: None,
        default_apply_mode: libimg::AdaptiveApplyMode::Static,
        highlight_recovery: libimg::raw::HighlightRecoveryParams::default(),
        sensor_dcp: None,
        raw_edit: libimg::RawEditStage {
            target_highlight_ceiling: 0.96,
            edit_delta: libimg::ops::EditDelta {
                ev_delta: 0.20,
                wb_temp_delta: 280.0,
                wb_tint_delta: -4.0,
                black_lift: 0.015,
                shadow_lift: 0.04,
                highlight_protect: 0.08,
                contrast_delta: 0.12,
                chroma_scale: 1.08,
            },
            highlight_compression: libimg::HighlightCompression {
                knee: 0.65,
                ceiling: 0.96,
                rolloff: 1.6,
                chroma_preserve: 0.5,
            },
            target_look,
            reference_source_headroom,
            target_headroom,
        },
        vignette: spatial.vignette,
        halation: spatial.halation,
        color_grade: libimg::ColorGradeStage {
            lut_size: 17,
            lut_color_space: libimg::LutColorSpace::Srgb,
            covered_cell_fraction: 0.5,
            sample_count: 256,
            tone_curve: libimg::ToneCurve1D {
                color_space: libimg::LutColorSpace::Srgb,
                points: vec![
                    [0.0, 0.01],
                    [0.15, 0.12],
                    [0.40, 0.39],
                    [0.65, 0.69],
                    [0.85, 0.89],
                    [1.0, 0.98],
                ],
            },
            residual_lut: Some(libimg::ops::CreativeLutRef {
                digest: None,
                color_space: libimg::LutColorSpace::Srgb,
                interpolation: libimg::ClutInterpolation::Tetrahedral,
                strength: 0.65,
            }),
        },
        clarity: spatial.clarity,
        sharpen: spatial.sharpen,
        grain: spatial.grain,
    };
    Ok((profile, lut))
}

fn make_m25_synth_geom(filter: libimg::ops::ResampleFilter) -> libimg::GeometryTransform {
    libimg::GeometryTransform {
        distortion: libimg::RadialDistortion {
            k1: -0.06,
            k2: 0.01,
            center: [0.5, 0.5],
        },
        keystone: libimg::Keystone {
            vertical_deg: 4.0,
            horizontal_deg: -2.0,
            focal: 1.2,
        },
        rotate_deg: 3.5,
        scale: 1.08,
        auto_crop: true,
        filter,
        border: libimg::ops::BorderMode::Clamp,
        ..libimg::GeometryTransform::default()
    }
}

fn crop_rgb8_center(src: &DecodedImage, max_w: u32, max_h: u32) -> Result<DecodedImage> {
    let cw = (src.spec.width.min(max_w) & !1).max(2);
    let ch = (src.spec.height.min(max_h) & !1).max(2);
    if cw == src.spec.width && ch == src.spec.height {
        return Ok(src.clone());
    }
    let x0 = ((src.spec.width - cw) / 2) as usize;
    let y0 = ((src.spec.height - ch) / 2) as usize;
    let sw = src.spec.width as usize;
    let mut data = Vec::with_capacity((cw as usize) * (ch as usize) * 3);
    for y in 0..ch as usize {
        let off = ((y0 + y) * sw + x0) * 3;
        data.extend_from_slice(&src.data[off..off + (cw as usize) * 3]);
    }
    let spec = libimg::ImageSpec::new(cw, ch, libimg::PixelFormat::RGB8)?;
    Ok(DecodedImage::new(
        spec,
        libimg::DecodeCapabilities::default(),
        data,
    )?)
}

fn make_m25_anim_seq(side: u32, frames: usize) -> Result<libimg::ImageSequence> {
    let s = (side.max(16) & !1) as usize;
    let box_sz = (s / 5).max(4) & !1;
    let mut base = vec![0u8; s * s * 4];
    for y in 0..s {
        for x in 0..s {
            let i = (y * s + x) * 4;
            base[i] = ((x * 255) / s.max(1)) as u8;
            base[i + 1] = ((y * 255) / s.max(1)) as u8;
            base[i + 2] = (((x ^ y) * 3) & 0xFF) as u8;
            base[i + 3] = 255;
        }
    }
    let mut list = Vec::with_capacity(frames);
    for fi in 0..frames {
        let mut data = base.clone();
        // Keep frame 4 identical to frame 3 to exercise duplicate-frame dedup.
        let step = if fi == 4 { 3 } else { fi };
        let span = s.saturating_sub(box_sz).max(1);
        let ox = ((step * 17) % span) & !1;
        let oy = ((step * 11) % span) & !1;
        for dy in 0..box_sz {
            for dx in 0..box_sz {
                let i = ((oy + dy) * s + (ox + dx)) * 4;
                data[i] = 240u8.wrapping_sub((step * 23) as u8);
                data[i + 1] = 40u8.wrapping_add((dx * 5) as u8);
                data[i + 2] = 180u8.wrapping_add((dy * 7) as u8);
                data[i + 3] = 255;
            }
        }
        let spec = libimg::ImageSpec::new(s as u32, s as u32, libimg::PixelFormat::RGBA8)?;
        list.push(libimg::ImageFrame {
            image: DecodedImage::new(spec, libimg::DecodeCapabilities::default(), data)?,
            delay_ms: 40,
            disposal: libimg::FrameDisposal::None,
            blend: libimg::FrameBlend::Source,
            x_offset: 0,
            y_offset: 0,
        });
    }
    Ok(libimg::ImageSequence::new(s as u32, s as u32, list)?)
}

fn sha256_sequence(seq: &libimg::ImageSequence) -> String {
    let mut h = Sha256::new();
    h.update((seq.frames.len() as u64).to_le_bytes());
    for f in &seq.frames {
        h.update(f.image.spec.width.to_le_bytes());
        h.update(f.image.spec.height.to_le_bytes());
        h.update(f.x_offset.to_le_bytes());
        h.update(f.y_offset.to_le_bytes());
        h.update(&f.image.data);
    }
    hex::encode(h.finalize())
}

fn rgb8_psnr(a: &[u8], b: &[u8]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (f64::from(x) - f64::from(y)) / 255.0;
        sq += d * d;
    }
    let v = psnr_from_mse(sq / (a.len() as f64));
    v.is_finite().then_some(v)
}

fn decode_rgb8_psnr(ctx: &ImgContext, expected: &DecodedImage, wire: &[u8]) -> Result<f64> {
    if expected.spec.format != libimg::PixelFormat::RGB8 {
        bail!(
            "expected reference PixelFormat::RGB8, got {:?}",
            expected.spec.format
        );
    }
    let decoded = ctx
        .decode_bytes(wire)
        .context("decoding encoded image for RGB8 parity")?;
    if decoded.spec.format != libimg::PixelFormat::RGB8 {
        bail!(
            "expected decoded PixelFormat::RGB8, got {:?}",
            decoded.spec.format
        );
    }
    if decoded.spec.width != expected.spec.width || decoded.spec.height != expected.spec.height {
        bail!(
            "expected decoded dimensions {}x{}, got {}x{}",
            expected.spec.width,
            expected.spec.height,
            decoded.spec.width,
            decoded.spec.height
        );
    }
    rgb8_psnr(&expected.data, &decoded.data)
        .context("computing finite RGB8 PSNR (empty or byte-length mismatch)")
}

fn ffmpeg_has_encoder(enc_list: &str, codec_tok: &str) -> bool {
    enc_list
        .lines()
        .any(|line| line.split_whitespace().nth(1) == Some(codec_tok))
}

fn push_m25_exact_pair_row(
    ctx: &mut SotaCtx,
    inp: &InputMeta<'_>,
    eng: &EngineMeta<'_>,
    stats: SampleStats,
    sha: &str,
    ref_sha: Option<&str>,
    notes: String,
) -> Result<()> {
    let parity = match ref_sha {
        None => SotaParityStatus::Reference,
        Some(exp) if exp == sha => SotaParityStatus::BitExact,
        Some(exp) => bail!(
            "M25 {}/{} ({}) SHA-256 mismatch: got {sha}, expected {exp}",
            inp.workload_id,
            inp.input_id,
            eng.id
        ),
    };
    let mut row = ctx.base_row(inp, eng, Some(stats), parity);
    row.output_sha256 = Some(sha.to_string());
    if ref_sha.is_some() {
        row.exact_mismatches = Some(0);
        row.max_abs_err = Some(0.0);
    }
    row.notes = Some(notes);
    ctx.push_row(row)
}

/// M25 W1 codec rows (`avif_encode_simd`, `webp_vp8_mt`, `seq_anim_simd`).
///
/// Uses dedicated `workload_id`s and `engine_id`s (never `libimg-safe`,
/// `libimg-simd`, `*-enc-safe`, `*-enc-simd`, `image-rs*`, or `isHostCEngine`
/// prefixes) so every historical `app.js` scoreboard denominator is unchanged.
fn run_m25_codec_simd(
    ctx: &mut SotaCtx,
    fallback_rgb: &DecodedImage,
    budget: &ResourceBudget,
    w: u32,
    r: u32,
    probe_external: bool,
) -> Result<()> {
    use libimg::codec::{
        AvifBitDepth, AvifEncodeOptions, AvifTileGrid, WebpLossyOptions, WebpTokenPartitions,
        encode_webp_frames_delta,
    };

    let runs = r.max(3);
    let mt = ctx.protocol.mt_threads.max(1);
    let seq_exec = libimg::SequentialExecutor;
    let mt_exec = RayonExecutor::new(mt as usize)?;
    let ctx_safe = ImgContext::new(budget.clone())?.with_simd_enabled(false);
    let ctx_simd = ImgContext::new(budget.clone())?.with_simd_enabled(cfg!(feature = "simd"));
    let simd_tier = if cfg!(feature = "simd") {
        UnsafeTier::IsolatedSimdAsm
    } else {
        UnsafeTier::ForbidUnsafe
    };

    let owned_real;
    let (stem, src_img) = if !ctx.skip_real_assets
        && let Some((_entry, bytes)) = ctx.try_load_asset("real_s1_flower_png")?
    {
        let dec = ctx_safe.decode_bytes(&bytes)?;
        if dec.spec.format == libimg::PixelFormat::RGB8 {
            owned_real = dec;
            ("real_flower", &owned_real)
        } else {
            ("synth", fallback_rgb)
        }
    } else {
        ("synth", fallback_rgb)
    };

    // (a) AVIF encode SIMD + 4x2 multi-tile (plus optional external CLI encoders).
    let avif_src = crop_rgb8_center(src_img, 512, 512)?;
    let (aw, ah) = (avif_src.spec.width, avif_src.spec.height);
    let avif_sha = sha256_hex(&avif_src.data);
    let avif_bytes = u64::try_from(avif_src.data.len()).unwrap_or(u64::MAX);
    let avif_opts = AvifEncodeOptions {
        quality: 85.0,
        alpha_quality: 90.0,
        speed: 8,
        bit_depth: AvifBitDepth::Eight,
    };
    let avif_id = format!("{stem}_{aw}x{ah}_q85_s8");
    let avif_inp = InputMeta {
        category: SotaCategory::Codecs,
        workload_id: "avif_encode_simd",
        input_id: &avif_id,
        format_family: "avif",
        format_variant: "av1_8b_q85_s8",
        vendor: None,
        width: aw,
        height: ah,
        frames: 1,
        input_bytes: avif_bytes,
        input_sha256: Some(&avif_sha),
    };
    let (st_a_safe, a_safe) = time_op(w.min(1), runs, 0, || {
        Ok(ctx_safe.encode_avif_with(&avif_src, avif_opts, AvifTileGrid::SINGLE, &seq_exec)?)
    })?;
    let a_safe_sha = sha256_hex(&a_safe);
    let a_safe_psnr_val = decode_rgb8_psnr(&ctx_safe, &avif_src, &a_safe)
        .context("libimg AVIF 1x1 safe RGB8 decode parity")?;
    let a_safe_psnr = Some(a_safe_psnr_val);
    push_m25_exact_pair_row(
        ctx,
        &avif_inp,
        &EngineMeta {
            id: "libimg-avif-safe-1t",
            label: "libimg AVIF Safe 1T (1x1)",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        st_a_safe,
        &a_safe_sha,
        None,
        format!(
            "tiles=1x1; out_bytes={}; psnr_db={a_safe_psnr_val:.2}",
            a_safe.len(),
        ),
    )?;
    if let Some(last) = ctx.rows.last_mut() {
        last.psnr_db = a_safe_psnr;
    }

    let (st_a_simd, a_simd) = time_op(w.min(1), runs, 0, || {
        Ok(ctx_simd.encode_avif_with(&avif_src, avif_opts, AvifTileGrid::SINGLE, &seq_exec)?)
    })?;
    let a_simd_sha = sha256_hex(&a_simd);
    push_m25_exact_pair_row(
        ctx,
        &avif_inp,
        &EngineMeta {
            id: "libimg-avif-simd-1t",
            label: "libimg AVIF SIMD 1T (1x1)",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: simd_tier,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        st_a_simd,
        &a_simd_sha,
        Some(&a_safe_sha),
        format!("tiles=1x1; out_bytes={}; wire-exact vs safe", a_simd.len()),
    )?;
    if let Some(last) = ctx.rows.last_mut() {
        last.psnr_db = a_safe_psnr;
    }

    let grid_4x2 = AvifTileGrid::new(2, 1);
    let (st_t_safe, t_safe) = time_op(w.min(1), runs, 0, || {
        Ok(ctx_safe.encode_avif_with(&avif_src, avif_opts, grid_4x2, &seq_exec)?)
    })?;
    let t_safe_sha = sha256_hex(&t_safe);
    let t_psnr = Some(
        decode_rgb8_psnr(&ctx_safe, &avif_src, &t_safe)
            .context("libimg AVIF 4x2 safe RGB8 decode parity")?,
    );
    push_m25_exact_pair_row(
        ctx,
        &avif_inp,
        &EngineMeta {
            id: "libimg-avif-tile-safe-1t",
            label: "libimg AVIF Safe 1T (4x2)",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        st_t_safe,
        &t_safe_sha,
        None,
        format!("tiles=4x2 (log2 2,1); out_bytes={}", t_safe.len()),
    )?;
    if let Some(last) = ctx.rows.last_mut() {
        last.psnr_db = t_psnr;
    }

    let (st_t_simd, t_simd) = time_op(w.min(1), runs, 0, || {
        Ok(ctx_simd.encode_avif_with(&avif_src, avif_opts, grid_4x2, &seq_exec)?)
    })?;
    let t_simd_sha = sha256_hex(&t_simd);
    push_m25_exact_pair_row(
        ctx,
        &avif_inp,
        &EngineMeta {
            id: "libimg-avif-tile-simd-1t",
            label: "libimg AVIF SIMD 1T (4x2)",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: simd_tier,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        st_t_simd,
        &t_simd_sha,
        Some(&t_safe_sha),
        format!(
            "tiles=4x2 (log2 2,1); out_bytes={}; wire-exact vs tile-safe",
            t_simd.len()
        ),
    )?;
    if let Some(last) = ctx.rows.last_mut() {
        last.psnr_db = t_psnr;
    }

    let (st_t_mt, t_mt) = time_op(w.min(1), runs, 0, || {
        Ok(ctx_simd.encode_avif_with(&avif_src, avif_opts, grid_4x2, &mt_exec)?)
    })?;
    let t_mt_sha = sha256_hex(&t_mt);
    let mt_lbl = format!("libimg AVIF SIMD {mt}T (4x2)");
    push_m25_exact_pair_row(
        ctx,
        &avif_inp,
        &EngineMeta {
            id: "libimg-avif-tile-simd-mt",
            label: &mt_lbl,
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: simd_tier,
            methodology: SotaMethodology::InProcess,
            threads: mt,
        },
        st_t_mt,
        &t_mt_sha,
        Some(&t_safe_sha),
        format!(
            "tiles=4x2 (log2 2,1); out_bytes={}; wire-exact vs tile-safe",
            t_mt.len()
        ),
    )?;
    if let Some(last) = ctx.rows.last_mut() {
        last.psnr_db = t_psnr;
    }

    if probe_external && let Some(ffmpeg) = crate::doctor::find_in_path("ffmpeg") {
        let ff_ver = Command::new(&ffmpeg)
            .arg("-version")
            .output()
            .ok()
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .next()?
                    .split_whitespace()
                    .nth(2)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "unknown".to_string());
        let enc_list = Command::new(&ffmpeg)
            .args(["-hide_banner", "-encoders"])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_else(|_| String::new());
        let tmp = tempfile::TempDir::new().context("creating ffmpeg AVIF scratch dir")?;
        let raw_in = tmp.path().join("in.rgb");
        fs::write(&raw_in, &avif_src.data)?;
        let size_arg = format!("{aw}x{ah}");
        let specs: [(&str, &str, &str, &[&str]); 2] = [
            (
                "libaom-av1",
                "ffmpeg-libaom-av1",
                "ffmpeg libaom-av1 CLI (1T)",
                &[
                    "-c:v",
                    "libaom-av1",
                    "-still-picture",
                    "1",
                    "-cpu-used",
                    "8",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "1",
                ],
            ),
            (
                "librav1e",
                "ffmpeg-librav1e",
                "ffmpeg librav1e CLI (1T)",
                &[
                    "-c:v",
                    "librav1e",
                    "-speed",
                    "8",
                    "-qp",
                    "92",
                    "-pix_fmt",
                    "yuv420p",
                    "-rav1e-params",
                    "threads=1",
                ],
            ),
        ];
        for (codec_tok, eid, elbl, extra) in specs {
            if !ffmpeg_has_encoder(&enc_list, codec_tok) {
                continue;
            }
            let out_path = tmp.path().join(format!("{codec_tok}.avif"));
            let (st_ext, wire) = time_op(w.min(1), runs.min(5), 0, || {
                let out = Command::new(&ffmpeg)
                    .args([
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        &size_arg,
                        "-i",
                    ])
                    .arg(&raw_in)
                    .args(["-frames:v", "1"])
                    .args(extra)
                    .arg(&out_path)
                    .output()
                    .with_context(|| format!("running ffmpeg {codec_tok}"))?;
                if !out.status.success() {
                    bail!(
                        "ffmpeg {codec_tok} failed: {}",
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
                Ok(fs::read(&out_path)?)
            })?;
            let ext_psnr = decode_rgb8_psnr(&ctx_safe, &avif_src, &wire)
                .with_context(|| format!("ffmpeg {codec_tok} AVIF RGB8 decode parity"))?;
            let mut row = ctx.base_row(
                &avif_inp,
                &EngineMeta {
                    id: eid,
                    label: elbl,
                    version: &ff_ver,
                    is_libimg: false,
                    unsafe_tier: UnsafeTier::NativeCCpp,
                    methodology: SotaMethodology::CliSubprocess,
                    threads: 1,
                },
                Some(st_ext),
                SotaParityStatus::Verified,
            );
            row.output_sha256 = Some(sha256_hex(&wire));
            row.psnr_db = Some(ext_psnr);
            row.notes = Some(format!(
                "black-box CLI; out_bytes={}; psnr_db={ext_psnr:.2}; args={}",
                wire.len(),
                extra.join(" ")
            ));
            ctx.push_row(row)?;
        }
    }

    // (b) MT VP8 8-token-partition wavefront decode (RFC 6386 §9.5).
    let vp8_wire = ctx_simd.encode_webp_lossy_with_partitions(
        src_img,
        WebpLossyOptions { quality: 80 },
        WebpTokenPartitions::Eight,
    )?;
    let vp8_sha = sha256_hex(&vp8_wire);
    let vp8_id = format!(
        "{stem}_{}x{}_q80_p8",
        src_img.spec.width, src_img.spec.height
    );
    let vp8_inp = InputMeta {
        category: SotaCategory::Codecs,
        workload_id: "webp_vp8_mt",
        input_id: &vp8_id,
        format_family: "webp",
        format_variant: "vp8_lossy_q80_8part",
        vendor: None,
        width: src_img.spec.width,
        height: src_img.spec.height,
        frames: 1,
        input_bytes: u64::try_from(vp8_wire.len()).unwrap_or(u64::MAX),
        input_sha256: Some(&vp8_sha),
    };
    let (st_v_safe, v_safe) = time_op(w.min(1), runs, 0, || {
        Ok(ctx_safe.decode_webp_with(&vp8_wire, &seq_exec)?)
    })?;
    let v_ref_sha = sha256_hex(&v_safe.data);
    push_m25_exact_pair_row(
        ctx,
        &vp8_inp,
        &EngineMeta {
            id: "libimg-vp8-dec-safe",
            label: "libimg VP8 Safe 1T",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        st_v_safe,
        &v_ref_sha,
        None,
        "token_partitions=8".to_string(),
    )?;
    let (st_v_simd, v_simd) = time_op(w.min(1), runs, 0, || {
        Ok(ctx_simd.decode_webp_with(&vp8_wire, &seq_exec)?)
    })?;
    push_m25_exact_pair_row(
        ctx,
        &vp8_inp,
        &EngineMeta {
            id: "libimg-vp8-dec-simd",
            label: "libimg VP8 SIMD 1T",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: simd_tier,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        st_v_simd,
        &sha256_hex(&v_simd.data),
        Some(&v_ref_sha),
        "token_partitions=8; bit-exact vs safe".to_string(),
    )?;
    let (st_v_mt, v_mt) = time_op(w.min(1), runs, 0, || {
        Ok(ctx_simd.decode_webp_with(&vp8_wire, &mt_exec)?)
    })?;
    let vp8_mt_lbl = format!("libimg VP8 SIMD {mt}T");
    push_m25_exact_pair_row(
        ctx,
        &vp8_inp,
        &EngineMeta {
            id: "libimg-vp8-dec-simd-mt",
            label: &vp8_mt_lbl,
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: simd_tier,
            methodology: SotaMethodology::InProcess,
            threads: mt,
        },
        st_v_mt,
        &sha256_hex(&v_mt.data),
        Some(&v_ref_sha),
        "token_partitions=8; wavefront bit-exact vs safe".to_string(),
    )?;

    // (c) Animated 8-frame sequences: WebP ANIM/ANMF delta, GIF, AVIS.
    let anim_side = fallback_rgb.spec.width.clamp(32, 256) & !1;
    let seq8 = make_m25_anim_seq(anim_side, 8)?;
    let seq8_bytes = u64::from(anim_side) * u64::from(anim_side) * 4 * 8;
    let seq_safe_eng = EngineMeta {
        id: "libimg-seq-safe",
        label: "libimg Seq Safe 1T",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let seq_simd_eng = EngineMeta {
        id: "libimg-seq-simd",
        label: "libimg Seq SIMD 1T",
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: simd_tier,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let seq_mt_lbl = format!("libimg Seq SIMD {mt}T");
    let seq_mt_eng = EngineMeta {
        id: "libimg-seq-simd-mt",
        label: &seq_mt_lbl,
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: simd_tier,
        methodology: SotaMethodology::InProcess,
        threads: mt,
    };

    let webp_full = ctx_safe.encode_frames_with(&seq8, CodecFormat::Webp, &seq_exec)?;
    let (st_wd_safe, wd_safe) = time_op(w.min(1), runs, 0, || {
        Ok(encode_webp_frames_delta(&seq8, budget, false)?)
    })?;
    let (st_wd_simd, wd_simd) = time_op(w.min(1), runs, 0, || {
        Ok(encode_webp_frames_delta(
            &seq8,
            budget,
            cfg!(feature = "simd"),
        )?)
    })?;
    let full_dec_sha = sha256_sequence(&ctx_safe.decode_frames_with(&webp_full, &seq_exec)?);
    let delta_dec_sha = sha256_sequence(&ctx_safe.decode_frames_with(&wd_safe, &seq_exec)?);
    if full_dec_sha != delta_dec_sha {
        bail!("webp delta composited sequence diverged from full encode");
    }
    let wd_sha = sha256_hex(&wd_safe);
    let wd_id = format!("webp_anim_8f_delta_enc_{anim_side}x{anim_side}");
    let wd_inp = InputMeta {
        category: SotaCategory::Codecs,
        workload_id: "seq_anim_simd",
        input_id: &wd_id,
        format_family: "webp",
        format_variant: "anim_anmf_delta_enc_8f",
        vendor: None,
        width: anim_side,
        height: anim_side,
        frames: 8,
        input_bytes: seq8_bytes,
        input_sha256: None,
    };
    push_m25_exact_pair_row(
        ctx,
        &wd_inp,
        &seq_safe_eng,
        st_wd_safe,
        &wd_sha,
        None,
        format!(
            "delta_bytes={}; full_bytes={}; composited-exact",
            wd_safe.len(),
            webp_full.len()
        ),
    )?;
    push_m25_exact_pair_row(
        ctx,
        &wd_inp,
        &seq_simd_eng,
        st_wd_simd,
        &sha256_hex(&wd_simd),
        Some(&wd_sha),
        format!(
            "delta_bytes={}; full_bytes={}; wire-exact vs safe",
            wd_simd.len(),
            webp_full.len()
        ),
    )?;

    let avis_side = anim_side.min(128);
    let avis_seq = if avis_side == anim_side {
        seq8.clone()
    } else {
        make_m25_anim_seq(avis_side, 8)?
    };
    for (fam, fmt, side, seq, dec_wire_override) in [
        ("webp", CodecFormat::Webp, anim_side, &seq8, Some(&wd_safe)),
        ("gif", CodecFormat::Gif, anim_side, &seq8, None),
        ("avif", CodecFormat::Avif, avis_side, &avis_seq, None),
    ] {
        let tag = if fam == "avif" { "avis" } else { fam };
        let in_b = u64::from(side) * u64::from(side) * 4 * 8;
        let enc_id = format!("{tag}_anim_8f_enc_{side}x{side}");
        let enc_var = format!("{tag}_anim_enc_8f");
        let enc_inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "seq_anim_simd",
            input_id: &enc_id,
            format_family: fam,
            format_variant: &enc_var,
            vendor: None,
            width: side,
            height: side,
            frames: 8,
            input_bytes: in_b,
            input_sha256: None,
        };
        let (st_es, es) = time_op(w.min(1), runs, 0, || {
            Ok(ctx_safe.encode_frames_with(seq, fmt, &seq_exec)?)
        })?;
        let es_sha = sha256_hex(&es);
        push_m25_exact_pair_row(
            ctx,
            &enc_inp,
            &seq_safe_eng,
            st_es,
            &es_sha,
            None,
            format!("out_bytes={}", es.len()),
        )?;
        let (st_ev, ev) = time_op(w.min(1), runs, 0, || {
            Ok(ctx_simd.encode_frames_with(seq, fmt, &seq_exec)?)
        })?;
        push_m25_exact_pair_row(
            ctx,
            &enc_inp,
            &seq_simd_eng,
            st_ev,
            &sha256_hex(&ev),
            Some(&es_sha),
            format!("out_bytes={}; wire-exact vs safe", ev.len()),
        )?;
        let (st_em, em) = time_op(w.min(1), runs, 0, || {
            Ok(ctx_simd.encode_frames_with(seq, fmt, &mt_exec)?)
        })?;
        push_m25_exact_pair_row(
            ctx,
            &enc_inp,
            &seq_mt_eng,
            st_em,
            &sha256_hex(&em),
            Some(&es_sha),
            format!("out_bytes={}; wire-exact vs safe", em.len()),
        )?;

        let wire = dec_wire_override.unwrap_or(&es);
        let dec_id = format!("{tag}_anim_8f_dec_{side}x{side}");
        let dec_var = format!("{tag}_anim_dec_8f");
        let dec_inp = InputMeta {
            category: SotaCategory::Codecs,
            workload_id: "seq_anim_simd",
            input_id: &dec_id,
            format_family: fam,
            format_variant: &dec_var,
            vendor: None,
            width: side,
            height: side,
            frames: 8,
            input_bytes: u64::try_from(wire.len()).unwrap_or(u64::MAX),
            input_sha256: None,
        };
        let (st_ds, ds) = time_op(w.min(1), runs, 0, || {
            Ok(ctx_safe.decode_frames_with(wire, &seq_exec)?)
        })?;
        let ds_sha = sha256_sequence(&ds);
        push_m25_exact_pair_row(
            ctx,
            &dec_inp,
            &seq_safe_eng,
            st_ds,
            &ds_sha,
            None,
            format!("frames={}; wire_bytes={}", ds.frames.len(), wire.len()),
        )?;
        let (st_dv, dv) = time_op(w.min(1), runs, 0, || {
            Ok(ctx_simd.decode_frames_with(wire, &seq_exec)?)
        })?;
        push_m25_exact_pair_row(
            ctx,
            &dec_inp,
            &seq_simd_eng,
            st_dv,
            &sha256_sequence(&dv),
            Some(&ds_sha),
            format!("frames={}; bit-exact vs safe", dv.frames.len()),
        )?;
        let (st_dm, dm) = time_op(w.min(1), runs, 0, || {
            Ok(ctx_simd.decode_frames_with(wire, &mt_exec)?)
        })?;
        push_m25_exact_pair_row(
            ctx,
            &dec_inp,
            &seq_mt_eng,
            st_dm,
            &sha256_sequence(&dm),
            Some(&ds_sha),
            format!("frames={}; bit-exact vs safe", dm.frames.len()),
        )?;
    }
    Ok(())
}

/// M25 single-pair `StyleProfile` fit/apply (CIEDE2000 & PSNR)
/// and single-pass editorial `GeometryTransform` throughput & accuracy rows.
fn run_m25_style_match_sota(
    ctx: &mut SotaCtx,
    budget: &ResourceBudget,
    w: u32,
    r: u32,
    side: u32,
) -> Result<()> {
    let s = side.max(32) & !1;
    let runs = r.max(3);
    let img_ctx = ImgContext::new(budget.clone())?.with_simd_enabled(cfg!(feature = "simd"));
    let tier = if cfg!(feature = "simd") {
        UnsafeTier::IsolatedSimdAsm
    } else {
        UnsafeTier::ForbidUnsafe
    };
    let mosaic = make_m25_synth_bayer_mosaic(s)?;
    let dev = DevelopParams {
        algorithm: DemosaicAlgorithm::MalvarHeCutler,
        ..DevelopParams::default()
    };
    let (color_prof, color_lut) = make_m25_synth_style_profile(false, budget)?;
    let (tgt_lin, _) = libimg::raw::develop_raw_with_style(
        &mosaic,
        &dev,
        &libimg::RawStyleApply {
            profile: &color_prof,
            residual_lut: Some(&color_lut),
            dcp_override: None,
            options: libimg::StyleApplyOptions::default(),
        },
        budget,
    )?;
    let tgt_srgb: Vec<[f32; 4]> = tgt_lin
        .iter()
        .map(|p| {
            [
                linear_to_srgb_f64(f64::from(p[0])).clamp(0.0, 1.0) as f32,
                linear_to_srgb_f64(f64::from(p[1])).clamp(0.0, 1.0) as f32,
                linear_to_srgb_f64(f64::from(p[2])).clamp(0.0, 1.0) as f32,
                1.0,
            ]
        })
        .collect();
    let fit_opts = libimg::ops::LookFitOptions {
        lut_size: 17,
        grain_seed: 2025,
        ..libimg::ops::LookFitOptions::single_pair()
    };
    let pair = libimg::raw::RawStylePair {
        mosaic: &mosaic,
        develop: &dev,
        target_rgba: &tgt_srgb,
        target_color_space: libimg::LutColorSpace::Srgb,
    };
    let (st_fit, fitted) = time_op(w.min(1), runs, 0, || {
        Ok(img_ctx.fit_style_from_raw_pairs(&[pair], None, &fit_opts)?)
    })?;
    let (got_lin, _) = libimg::raw::develop_raw_with_style(
        &mosaic,
        &dev,
        &libimg::RawStyleApply {
            profile: &fitted.profile,
            residual_lut: Some(&fitted.residual_lut),
            dcp_override: None,
            options: libimg::StyleApplyOptions::default(),
        },
        budget,
    )?;
    let (mut de_sum, mut de_max, mut sq, mut max_d, mut n_px) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0u64);
    for (g, t) in got_lin.iter().zip(&tgt_srgb) {
        let gs = [
            linear_to_srgb_f64(f64::from(g[0])).clamp(0.0, 1.0),
            linear_to_srgb_f64(f64::from(g[1])).clamp(0.0, 1.0),
            linear_to_srgb_f64(f64::from(g[2])).clamp(0.0, 1.0),
        ];
        let ts = [f64::from(t[0]), f64::from(t[1]), f64::from(t[2])];
        let de = ciede2000(srgb_to_lab(ts), srgb_to_lab(gs));
        de_sum += de;
        de_max = de_max.max(de);
        for c in 0..3 {
            let d = (gs[c] - ts[c]).abs();
            max_d = max_d.max(d);
            sq += d * d;
        }
        n_px += 1;
    }
    let mse = sq / ((n_px.max(1) * 3) as f64);
    let de_mean = de_sum / (n_px.max(1) as f64);
    let fit_psnr = psnr_from_mse(mse);
    let fit_sha = sha256_rgba_f32_le(&got_lin);
    let fit_id = format!("synth_style_fit_single_pair_{s}x{s}");
    let mut r_fit = ctx.base_row(
        &InputMeta {
            category: SotaCategory::ColorScience,
            workload_id: "style_match_sota",
            input_id: &fit_id,
            format_family: "bayer_rggb",
            format_variant: "single_pair_lut17_fit",
            vendor: None,
            width: s,
            height: s,
            frames: 1,
            input_bytes: u64::from(s) * u64::from(s) * 2,
            input_sha256: None,
        },
        &EngineMeta {
            id: "libimg-style-fit",
            label: "libimg StyleProfile Fit (1-pair)",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: tier,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_fit),
        SotaParityStatus::Verified,
    );
    r_fit.output_sha256 = Some(fit_sha);
    r_fit.de00_mean = Some(de_mean);
    r_fit.de00_max = Some(de_max);
    r_fit.psnr_db = fit_psnr.is_finite().then_some(fit_psnr);
    r_fit.rmse = Some(mse.sqrt());
    r_fit.max_abs_err = Some(max_d);
    r_fit.notes = Some(format!(
        "fit_style_from_raw_pairs(single_pair, lut_size=17); de00_mean={de_mean:.3}; de00_max={de_max:.3}"
    ));
    ctx.push_row(r_fit)?;

    // Full 6-stage StyleProfile apply on linear RGBA f32.
    let rgba_src = make_m25_synth_rgba(s);
    let rgba_bytes = u64::from(s) * u64::from(s) * 16;
    let (full_prof, full_lut) = make_m25_synth_style_profile(true, budget)?;
    let full_apply = libimg::RawStyleApply {
        profile: &full_prof,
        residual_lut: Some(&full_lut),
        dcp_override: None,
        options: libimg::StyleApplyOptions::default(),
    };
    let (st_app, app_out) = time_op(w.min(1), runs, 0, || {
        let mut buf = rgba_src.clone();
        let _ = img_ctx.apply_style_profile_rgba_f32(s, s, &mut buf, &full_apply)?;
        Ok(buf)
    })?;
    let app_id = format!("synth_style_apply_6stage_{s}x{s}");
    let mut r_app = ctx.base_row(
        &InputMeta {
            category: SotaCategory::ColorScience,
            workload_id: "style_match_sota",
            input_id: &app_id,
            format_family: "rgba_f32",
            format_variant: "style_profile_6stage_apply",
            vendor: None,
            width: s,
            height: s,
            frames: 1,
            input_bytes: rgba_bytes,
            input_sha256: None,
        },
        &EngineMeta {
            id: "libimg-style-apply",
            label: "libimg StyleProfile Apply (6-stage)",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_app),
        SotaParityStatus::Verified,
    );
    r_app.output_sha256 = Some(sha256_rgba_f32_le(&app_out));
    r_app.notes = Some(
        "raw_edit+vignette+halation+curve+lut17+clarity+sharpen+grain (deterministic seed=2025)"
            .to_string(),
    );
    ctx.push_row(r_app)?;

    // Single-pass editorial geometry (distortion + keystone + straighten + auto_crop).
    let geom = make_m25_synth_geom(libimg::ops::ResampleFilter::Lanczos3);
    let (st_g, g_out) = time_op(w.min(1), runs, 0, || {
        Ok(libimg::ops::apply_geometry_rgba_f32(
            s, s, &rgba_src, &geom, budget,
        )?)
    })?;
    let g_id = format!("synth_geom_single_pass_{s}x{s}");
    let mut r_g = ctx.base_row(
        &InputMeta {
            category: SotaCategory::ColorScience,
            workload_id: "style_match_sota",
            input_id: &g_id,
            format_family: "rgba_f32",
            format_variant: "geom_k1k2_keystone_rot_lanczos3",
            vendor: None,
            width: s,
            height: s,
            frames: 1,
            input_bytes: rgba_bytes,
            input_sha256: None,
        },
        &EngineMeta {
            id: "libimg-geom-cpu",
            label: "libimg Geometry Single-Pass (CPU)",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_g),
        SotaParityStatus::Verified,
    );
    r_g.output_sha256 = Some(sha256_rgba_f32_le(&g_out.pixels));
    r_g.notes = Some(format!(
        "k1=-0.06 k2=0.01 keystone=(4,-2) rot=3.5deg scale=1.08 auto_crop -> {}x{}",
        g_out.width, g_out.height
    ));
    ctx.push_row(r_g)?;

    // Invertible +15/-15 deg rotation round-trip accuracy over the central 50% ROI.
    let rot_fwd = libimg::GeometryTransform {
        rotate_deg: 15.0,
        filter: libimg::ops::ResampleFilter::Lanczos3,
        border: libimg::ops::BorderMode::Clamp,
        ..libimg::GeometryTransform::default()
    };
    let rot_inv = libimg::GeometryTransform {
        rotate_deg: -15.0,
        ..rot_fwd
    };
    let (st_rt, rt_out) = time_op(w.min(1), runs, 0, || {
        let mid = libimg::ops::apply_geometry_rgba_f32(s, s, &rgba_src, &rot_fwd, budget)?;
        Ok(libimg::ops::apply_geometry_rgba_f32(
            mid.width,
            mid.height,
            &mid.pixels,
            &rot_inv,
            budget,
        )?)
    })?;
    let m = (s / 4) as usize;
    let su = s as usize;
    let (mut r_sq, mut r_max, mut r_n) = (0.0f64, 0.0f64, 0u64);
    for y in m..(su - m) {
        for x in m..(su - m) {
            let idx = y * su + x;
            for (&gv, &sv) in rt_out.pixels[idx][..3].iter().zip(&rgba_src[idx][..3]) {
                let d = f64::from((gv - sv).abs());
                r_max = r_max.max(d);
                r_sq += d * d;
                r_n += 1;
            }
        }
    }
    let r_mse = r_sq / (r_n.max(1) as f64);
    let r_psnr = psnr_from_mse(r_mse);
    let rt_id = format!("synth_geom_roundtrip_{s}x{s}");
    let mut r_rt = ctx.base_row(
        &InputMeta {
            category: SotaCategory::ColorScience,
            workload_id: "style_match_sota",
            input_id: &rt_id,
            format_family: "rgba_f32",
            format_variant: "geom_rot15_roundtrip_lanczos3",
            vendor: None,
            width: s,
            height: s,
            frames: 1,
            input_bytes: rgba_bytes,
            input_sha256: None,
        },
        &EngineMeta {
            id: "libimg-geom-cpu",
            label: "libimg Geometry Single-Pass (CPU)",
            version: LIBIMG_VERSION,
            is_libimg: true,
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            methodology: SotaMethodology::InProcess,
            threads: 1,
        },
        Some(st_rt),
        SotaParityStatus::Verified,
    );
    r_rt.output_sha256 = Some(sha256_rgba_f32_le(&rt_out.pixels));
    r_rt.psnr_db = r_psnr.is_finite().then_some(r_psnr);
    r_rt.rmse = Some(r_mse.sqrt());
    r_rt.max_abs_err = Some(r_max);
    r_rt.notes = Some("rot +15deg then -15deg (Lanczos3); central 50% ROI accuracy".to_string());
    ctx.push_row(r_rt)
}

/// M25 W2 GPU `StyleProfile` (6-stage) + `Geometry` fusion, warm workspace,
/// zero-readback display export, and 2D-tiled `0.0` seam rows. Uses dedicated
/// `libimg-sg-*` engine IDs so the historical `wgpu-vs-cpu` matchup denominator
/// (`libimg-wgpu-tiled` vs `libimg-cpu-1t`) remains untouched.
#[cfg(feature = "wgpu")]
fn run_m25_wgpu_style_geom(
    ctx: &mut SotaCtx,
    backend: &libimg::wgpu::WgpuBackend,
    adapter_name: &str,
    budget: &ResourceBudget,
    w: u32,
    r: u32,
) -> Result<()> {
    let side = 512u32;
    let runs = r.max(3);
    let adapter_tag = format!(
        "{adapter_name} ({}); unified_memory={}",
        backend.adapter_info().backend,
        backend.adapter_info().unified_memory
    );
    let rgba_src = make_m25_synth_rgba(side);
    let rgba_bytes = u64::from(side) * u64::from(side) * 16;
    let (prof, lut) = make_m25_synth_style_profile(true, budget)?;
    let apply_opts = libimg::StyleApplyOptions::default();
    let apply = libimg::RawStyleApply {
        profile: &prof,
        residual_lut: Some(&lut),
        dcp_override: None,
        options: apply_opts,
    };
    let (sp_gpu, _) = libimg::gpu_style_params_from_profile_for_rgba_f32(
        &prof,
        (side, side),
        &rgba_src,
        Some(&lut),
        &apply_opts,
        budget,
    )?;
    let geom = make_m25_synth_geom(libimg::ops::ResampleFilter::Bicubic);
    let img_ctx = ImgContext::new(budget.clone())?.with_simd_enabled(cfg!(feature = "simd"));

    let cpu_eng = EngineMeta {
        id: "libimg-sg-cpu-1t",
        label: "libimg Style+Geom CPU 1T",
        version: LIBIMG_VERSION,
        is_libimg: false,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let mk_gpu = |id, label| EngineMeta {
        id,
        label,
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::WgpuCompute,
        threads: 1,
    };

    // (a) RgbaF32 -> StyleProfile (6-stage) -> Geometry: CPU / split / fused / ws_warm / display.
    let sg_inp = InputMeta {
        category: SotaCategory::WgpuTiled,
        workload_id: "wgpu_style_geom",
        input_id: "synth_rgba_style_geom_512x512",
        format_family: "rgba_f32",
        format_variant: "style6_geom_bicubic",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: rgba_bytes,
        input_sha256: None,
    };
    let (st_cpu, cpu_out) = time_op(w.min(1), runs, 0, || {
        let mut buf = rgba_src.clone();
        let _ = img_ctx.apply_style_profile_rgba_f32(side, side, &mut buf, &apply)?;
        Ok(libimg::ops::apply_geometry_rgba_f32(
            side, side, &buf, &geom, budget,
        )?)
    })?;
    let mut r_cpu = ctx.base_row(&sg_inp, &cpu_eng, Some(st_cpu), SotaParityStatus::Reference);
    r_cpu.output_sha256 = Some(sha256_rgba_f32_le(&cpu_out.pixels));
    ctx.push_row(r_cpu)?;

    let (st_split, (sp_out, gm_out)) = time_op(w.min(1), runs, 0, || {
        let s_out =
            backend.apply_style_profile_rgba_f32(side, side, &rgba_src, sp_gpu.clone(), budget)?;
        let g_out = backend.apply_geometry_rgba_f32(side, side, &s_out.pixels, &geom, budget)?;
        Ok((s_out, g_out))
    })?;
    let (sp_max, sp_rmse) = diff_rgba_f32(&gm_out.pixels, &cpu_out.pixels);
    let sp_par = check_wgpu_parity_tol(sg_inp.workload_id, sg_inp.input_id, 0.0, sp_max, sp_rmse)?;
    let mut r_split = ctx.base_row(
        &sg_inp,
        &mk_gpu("libimg-sg-wgpu-split", "libimg wgpu Style+Geom Split"),
        Some(st_split),
        sp_par,
    );
    r_split.output_sha256 = Some(sha256_rgba_f32_le(&gm_out.pixels));
    r_split.peak_vram_bytes = Some(
        sp_out
            .telemetry
            .transfer
            .vram_peak_bytes
            .max(gm_out.telemetry.transfer.vram_peak_bytes),
    );
    r_split.h2d_bytes =
        Some(sp_out.telemetry.transfer.h2d_bytes + gm_out.telemetry.transfer.h2d_bytes);
    r_split.d2h_bytes =
        Some(sp_out.telemetry.transfer.d2h_bytes + gm_out.telemetry.transfer.d2h_bytes);
    r_split.max_abs_err = Some(sp_max);
    r_split.rmse = Some(sp_rmse);
    r_split.notes = Some(format!(
        "{adapter_tag}; split readbacks={}",
        sp_out.telemetry.transfer.readback_count + gm_out.telemetry.transfer.readback_count
    ));
    ctx.push_row(r_split)?;

    let mut sg_graph = libimg::wgpu::GpuGraph::new();
    sg_graph.style_profile(sp_gpu.clone()).geometry(geom);
    let (st_fused, f_out) = time_op(w.min(1), runs, 0, || {
        Ok(backend.run_graph_rgba_f32(side, side, &rgba_src, &sg_graph, budget)?)
    })?;
    let (f_max, f_rmse) = diff_rgba_f32(&f_out.pixels, &cpu_out.pixels);
    let f_par = check_wgpu_parity_tol(sg_inp.workload_id, sg_inp.input_id, 0.0, f_max, f_rmse)?;
    let mut r_fused = ctx.base_row(
        &sg_inp,
        &mk_gpu("libimg-sg-wgpu-fused", "libimg wgpu Style+Geom Fused"),
        Some(st_fused),
        f_par,
    );
    r_fused.output_sha256 = Some(sha256_rgba_f32_le(&f_out.pixels));
    r_fused.peak_vram_bytes = Some(f_out.telemetry.transfer.vram_peak_bytes);
    r_fused.h2d_bytes = Some(f_out.telemetry.transfer.h2d_bytes);
    r_fused.d2h_bytes = Some(f_out.telemetry.transfer.d2h_bytes);
    r_fused.max_abs_err = Some(f_max);
    r_fused.rmse = Some(f_rmse);
    r_fused.notes = Some(format!(
        "{adapter_tag}; fused dispatches={} readbacks={}",
        f_out.telemetry.transfer.compute_dispatches, f_out.telemetry.transfer.readback_count
    ));
    ctx.push_row(r_fused)?;

    let mut ws = backend.create_graph_workspace();
    let _ = backend.run_graph_rgba_f32_in_workspace(
        &mut ws,
        (side, side),
        &rgba_src,
        &sg_graph,
        budget,
    )?;
    let (st_ws, ws_out) = time_op(w.min(1), runs, 0, || {
        Ok(backend.run_graph_rgba_f32_in_workspace(
            &mut ws,
            (side, side),
            &rgba_src,
            &sg_graph,
            budget,
        )?)
    })?;
    let (ws_max, ws_rmse) = diff_rgba_f32(&ws_out.pixels, &cpu_out.pixels);
    let ws_par = check_wgpu_parity_tol(sg_inp.workload_id, sg_inp.input_id, 0.0, ws_max, ws_rmse)?;
    let mut r_ws = ctx.base_row(
        &sg_inp,
        &mk_gpu("libimg-sg-wgpu-ws-warm", "libimg wgpu Style+Geom WS Warm"),
        Some(st_ws),
        ws_par,
    );
    r_ws.output_sha256 = Some(sha256_rgba_f32_le(&ws_out.pixels));
    r_ws.peak_vram_bytes = Some(ws_out.telemetry.transfer.vram_peak_bytes);
    r_ws.h2d_bytes = Some(ws_out.telemetry.transfer.h2d_bytes);
    r_ws.d2h_bytes = Some(ws_out.telemetry.transfer.d2h_bytes);
    r_ws.max_abs_err = Some(ws_max);
    r_ws.rmse = Some(ws_rmse);
    r_ws.notes = Some(format!(
        "{adapter_tag}; ws_warm dispatches={} readbacks={} reserved={} B",
        ws_out.telemetry.transfer.compute_dispatches,
        ws_out.telemetry.transfer.readback_count,
        ws.reserved_bytes()
    ));
    ctx.push_row(r_ws)?;

    // Zero-readback GPU-resident workspace execution + display texture export.
    let (in_h, _) = backend.upload_rgba_f32(side, side, &rgba_src, budget)?;
    for (eid, elbl, fmt, tag) in [
        (
            "libimg-sg-wgpu-display-bgra8",
            "libimg wgpu Style+Geom -> BGRA8 P3",
            libimg::wgpu::GpuDisplayFormat::Bgra8UnormSrgb,
            "Bgra8UnormSrgb/DisplayP3",
        ),
        (
            "libimg-sg-wgpu-display-f16",
            "libimg wgpu Style+Geom -> RGBA16F P3",
            libimg::wgpu::GpuDisplayFormat::Rgba16Float,
            "Rgba16Float/DisplayP3",
        ),
    ] {
        let dopts = libimg::wgpu::GpuDisplayExportOptions {
            format: fmt,
            color_space: libimg::wgpu::GpuDisplayColorSpace::DisplayP3,
            ..libimg::wgpu::GpuDisplayExportOptions::default()
        };
        let (st_d, (tex, out_h_bytes, g_tel, d_tel)) = time_op(w.min(1), runs, 0, || {
            let (out_h, gt) =
                backend.execute_graph_in_workspace(&mut ws, &in_h, &sg_graph, budget)?;
            let out_len = out_h.byte_len();
            let (tx, dt) = backend.export_display_texture(&out_h, dopts, budget)?;
            Ok((tx, out_len, gt, dt))
        })?;
        if g_tel.transfer.readback_count != 0
            || d_tel.transfer.readback_count != 0
            || d_tel.t_readback_ns != 0
        {
            bail!("display export {tag} unexpectedly performed a CPU readback");
        }
        let rb = backend.readback_display_texture(&tex, budget)?;
        // `export_display_texture` tracks its own ledger (`out_h` reservation +
        // `tex` + `packed` + uniforms) while `ws`, `in_h`, and `out_h` remain
        // live; include the incremental export allocation without double-counting
        // `out_h`.
        let export_ledger_peak = d_tel.transfer.vram_peak_bytes;
        let export_extra = export_ledger_peak.saturating_sub(out_h_bytes);
        let export_concurrent = ws
            .reserved_bytes()
            .saturating_add(in_h.byte_len())
            .saturating_add(g_tel.transfer.vram_live_bytes)
            .saturating_add(export_extra);
        let combined_peak = g_tel.transfer.vram_peak_bytes.max(export_concurrent);
        let mut r_d = ctx.base_row(
            &sg_inp,
            &mk_gpu(eid, elbl),
            Some(st_d),
            SotaParityStatus::Verified,
        );
        r_d.output_sha256 = Some(sha256_hex(&rb));
        r_d.peak_vram_bytes = Some(combined_peak);
        r_d.h2d_bytes = Some(g_tel.transfer.h2d_bytes);
        r_d.d2h_bytes = Some(0);
        r_d.notes = Some(format!(
            "{adapter_tag}; zero-readback {tag}; readbacks=0; out_bytes={}; graph_vram_peak={} B; export_ledger_peak={export_ledger_peak} B; export_extra={export_extra} B (tex={} B + packed/uniforms)",
            rb.len(),
            g_tel.transfer.vram_peak_bytes,
            tex.byte_len()
        ));
        ctx.push_row(r_d)?;
    }

    // (b) 2D-tiled StyleProfile (6-stage) verifying 0.000e0 tile seam.
    let mut st_graph = libimg::wgpu::GpuGraph::new();
    st_graph.style_profile(sp_gpu);
    let untiled_cfg = libimg::GpuTileConfig {
        max_tile_edge: Some(side),
        ..libimg::GpuTileConfig::default()
    };
    let tiled_cfg = libimg::GpuTileConfig {
        max_tile_edge: Some(128),
        ..libimg::GpuTileConfig::default()
    };
    let (st_scpu, scpu) = time_op(w.min(1), runs, 0, || {
        let mut buf = rgba_src.clone();
        let _ = img_ctx.apply_style_profile_rgba_f32(side, side, &mut buf, &apply)?;
        Ok(buf)
    })?;
    let untiled = backend.run_graph_rgba_f32_tiled(
        (side, side),
        &rgba_src,
        &st_graph,
        untiled_cfg,
        budget,
    )?;
    let (st_t, tiled) = time_op(w.min(1), runs, 0, || {
        Ok(backend.run_graph_rgba_f32_tiled(
            (side, side),
            &rgba_src,
            &st_graph,
            tiled_cfg,
            budget,
        )?)
    })?;
    let (t_seam, _) = diff_rgba_f32(&tiled.pixels, &untiled.pixels);
    let (t_max, t_rmse) = diff_rgba_f32(&tiled.pixels, &scpu);
    let t_inp = InputMeta {
        category: SotaCategory::WgpuTiled,
        workload_id: "wgpu_style_geom",
        input_id: "synth_rgba_style_tiled_512x512",
        format_family: "rgba_f32",
        format_variant: "style6_tiled_128",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: rgba_bytes,
        input_sha256: None,
    };
    let t_par = check_wgpu_parity_tol(t_inp.workload_id, t_inp.input_id, t_seam, t_max, t_rmse)?;
    let mut r_scpu = ctx.base_row(&t_inp, &cpu_eng, Some(st_scpu), SotaParityStatus::Reference);
    r_scpu.output_sha256 = Some(sha256_rgba_f32_le(&scpu));
    ctx.push_row(r_scpu)?;
    let mut r_t = ctx.base_row(
        &t_inp,
        &mk_gpu("libimg-sg-wgpu-tiled", "libimg wgpu Style6 2D-Tiled"),
        Some(st_t),
        t_par,
    );
    r_t.output_sha256 = Some(sha256_rgba_f32_le(&tiled.pixels));
    r_t.peak_vram_bytes = Some(tiled.telemetry.transfer.vram_peak_bytes);
    r_t.h2d_bytes = Some(tiled.telemetry.transfer.h2d_bytes);
    r_t.d2h_bytes = Some(tiled.telemetry.transfer.d2h_bytes);
    r_t.tile_count = u32::try_from(tiled.plan.tile_count).ok();
    r_t.tile_inner_px = Some(tiled.plan.inner_tile_w);
    r_t.tile_halo_px = Some(tiled.plan.halo);
    r_t.seam_max_err = Some(t_seam);
    r_t.max_abs_err = Some(t_max);
    r_t.rmse = Some(t_rmse);
    r_t.notes = Some(format!(
        "{adapter_tag}; tiles={} halo={} seam={t_seam:.3e}",
        tiled.plan.tile_count, tiled.plan.halo
    ));
    ctx.push_row(r_t)?;

    // (c) RAW BayerF32 -> SmartRAW -> StyleProfile (6-stage) -> Geometry.
    let mosaic = make_m25_synth_bayer_mosaic(side)?;
    let dev = DevelopParams {
        algorithm: DemosaicAlgorithm::MalvarHeCutler,
        ..DevelopParams::default()
    };
    let raw_inp = InputMeta {
        category: SotaCategory::WgpuTiled,
        workload_id: "wgpu_style_geom",
        input_id: "synth_raw_style_geom_512x512",
        format_family: "bayer_rggb",
        format_variant: "smartraw_style6_geom_bicubic",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: u64::from(side) * u64::from(side) * 2,
        input_sha256: None,
    };
    let (st_rcpu, rcpu) = time_op(w.min(1), runs, 0, || {
        let (styled, _) = libimg::raw::develop_raw_with_style(&mosaic, &dev, &apply, budget)?;
        Ok(libimg::ops::apply_geometry_rgba_f32(
            side, side, &styled, &geom, budget,
        )?)
    })?;
    let mut r_rcpu = ctx.base_row(
        &raw_inp,
        &cpu_eng,
        Some(st_rcpu),
        SotaParityStatus::Reference,
    );
    r_rcpu.output_sha256 = Some(sha256_rgba_f32_le(&rcpu.pixels));
    ctx.push_row(r_rcpu)?;

    let (st_rf, rf_out) = time_op(w.min(1), runs, 0, || {
        Ok(libimg::develop_raw_with_style_wgpu(
            backend,
            &mosaic,
            &dev,
            &apply,
            Some(&geom),
            budget,
        )?)
    })?;
    let (rf_max, rf_rmse) = diff_rgba_f32(&rf_out.pixels, &rcpu.pixels);
    let rf_par =
        check_wgpu_parity_tol(raw_inp.workload_id, raw_inp.input_id, 0.0, rf_max, rf_rmse)?;
    let mut r_rf = ctx.base_row(
        &raw_inp,
        &mk_gpu("libimg-sg-wgpu-fused", "libimg wgpu RAW->Style+Geom Fused"),
        Some(st_rf),
        rf_par,
    );
    r_rf.output_sha256 = Some(sha256_rgba_f32_le(&rf_out.pixels));
    r_rf.peak_vram_bytes = Some(rf_out.telemetry.transfer.vram_peak_bytes);
    r_rf.h2d_bytes = Some(rf_out.telemetry.transfer.h2d_bytes);
    r_rf.d2h_bytes = Some(rf_out.telemetry.transfer.d2h_bytes);
    r_rf.max_abs_err = Some(rf_max);
    r_rf.rmse = Some(rf_rmse);
    r_rf.notes = Some(format!(
        "{adapter_tag}; e2e readbacks={}",
        rf_out.telemetry.transfer.readback_count
    ));
    ctx.push_row(r_rf)?;

    let raw_graph =
        libimg::build_smartraw_style_gpu_graph(CfaPattern::Rggb, None, &dev, &apply, Some(&geom))?;
    let norm = libimg::raw::normalize_mosaic_f32(&mosaic, &dev, budget)?;
    let mut rws = backend.create_graph_workspace();
    let _ = backend.run_graph_bayer_f32_in_workspace(
        &mut rws,
        (side, side),
        &norm,
        &raw_graph,
        budget,
    )?;
    let (st_rws, rws_out) = time_op(w.min(1), runs, 0, || {
        Ok(backend.run_graph_bayer_f32_in_workspace(
            &mut rws,
            (side, side),
            &norm,
            &raw_graph,
            budget,
        )?)
    })?;
    let (rws_max, rws_rmse) = diff_rgba_f32(&rws_out.pixels, &rcpu.pixels);
    let rws_par = check_wgpu_parity_tol(
        raw_inp.workload_id,
        raw_inp.input_id,
        0.0,
        rws_max,
        rws_rmse,
    )?;
    let mut r_rws = ctx.base_row(
        &raw_inp,
        &mk_gpu(
            "libimg-sg-wgpu-ws-warm",
            "libimg wgpu RAW->Style+Geom WS Warm",
        ),
        Some(st_rws),
        rws_par,
    );
    r_rws.output_sha256 = Some(sha256_rgba_f32_le(&rws_out.pixels));
    r_rws.peak_vram_bytes = Some(rws_out.telemetry.transfer.vram_peak_bytes);
    r_rws.h2d_bytes = Some(rws_out.telemetry.transfer.h2d_bytes);
    r_rws.d2h_bytes = Some(rws_out.telemetry.transfer.d2h_bytes);
    r_rws.max_abs_err = Some(rws_max);
    r_rws.rmse = Some(rws_rmse);
    r_rws.notes = Some(format!(
        "{adapter_tag}; ws_warm readbacks={} reserved={} B",
        rws_out.telemetry.transfer.readback_count,
        rws.reserved_bytes()
    ));
    ctx.push_row(r_rws)
}

const M26_POISON_PX: [f32; 4] = [-999.0, -888.0, -777.0, -666.0];

#[derive(Clone, Copy)]
struct M26OpsConfig {
    warmup: u32,
    runs: u32,
    mt_threads: u32,
    side: u32,
    blend24_side: u32,
    lut_size: usize,
}

fn time_op_with_reset<S, T, R, F>(
    warmup: u32,
    runs: u32,
    state: &mut S,
    mut reset: R,
    mut f: F,
) -> Result<(SampleStats, T)>
where
    R: FnMut(&mut S),
    F: FnMut(&mut S) -> Result<T>,
{
    let runs = runs.max(1);
    for _ in 0..warmup {
        reset(state);
        let v = f(state)?;
        black_box(&v);
    }
    let mut samples = Vec::with_capacity(runs as usize);
    let mut cpu_samples = Vec::with_capacity(runs as usize);
    let mut last: Option<T> = None;
    for _ in 0..runs {
        reset(state);
        let c0 = read_process_cpu_time_ns();
        let t0 = Instant::now();
        let v = f(state)?;
        black_box(&v);
        let dt = u64::try_from(t0.elapsed().as_nanos())
            .unwrap_or(u64::MAX)
            .max(1);
        let dc = read_process_cpu_time_ns().saturating_sub(c0);
        samples.push(dt);
        cpu_samples.push(dc);
        last = Some(v);
    }
    let mut st = stats_from_samples_ns(&samples)?;
    cpu_samples.sort_unstable();
    st.cpu_time_ns = median_sorted_u64(&cpu_samples);
    let val = last.context("timed loop produced no sample")?;
    Ok((st, val))
}

fn make_m26_rgba(n: usize, mut s: u64) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(n);
    let mut nx = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32) / ((1u32 << 24) as f32)
    };
    for _ in 0..n {
        out.push([nx(), nx(), nx(), 0.2 + 0.8 * nx()]);
    }
    out
}

fn make_m26_grade_chain(budget: &ResourceBudget) -> Result<libimg::PointwiseGradeChain> {
    let size = 17usize;
    let d = (size - 1) as f32;
    let mut entries = Vec::with_capacity(size * size * size);
    for bi in 0..size {
        for gi in 0..size {
            for ri in 0..size {
                let (r, g, b) = (ri as f32 / d, gi as f32 / d, bi as f32 / d);
                entries.push([
                    (0.88 * r + 0.08 * g + 0.04 * b).clamp(0.0, 1.0),
                    (0.03 * r + 0.92 * g + 0.05 * b).clamp(0.0, 1.0),
                    (0.05 * r + 0.03 * g + 0.90 * b).clamp(0.0, 1.0),
                ]);
            }
        }
    }
    let mut bands = [libimg::HueBandDelta::IDENTITY; 8];
    bands[0] = libimg::HueBandDelta {
        hue_shift_deg: 10.0,
        sat_scale: 1.12,
        luma_shift: 0.02,
    };
    bands[4] = libimg::HueBandDelta {
        hue_shift_deg: -12.0,
        sat_scale: 0.9,
        luma_shift: -0.01,
    };
    let mut params = libimg::ColorGradeParams {
        exposure_ev: 0.25,
        matrix_3x3: [
            [1.03, -0.02, -0.01],
            [-0.01, 1.02, -0.01],
            [0.0, -0.02, 1.02],
        ],
        hue_bands: libimg::HueBandAdjust {
            bands,
            chroma_gate: 0.02,
        },
        curves: libimg::ChannelCurves {
            master: Some(libimg::Curve1D::Lut(libimg::Lut1D::new(vec![
                0.0, 0.2, 0.5, 0.8, 1.0,
            ])?)),
            ..libimg::ChannelCurves::default()
        },
        lut_options: libimg::LutApplyOptions {
            interpolation: libimg::ClutInterpolation::Tetrahedral,
            color_space: libimg::LutColorSpace::LinearSrgb,
            strength: 0.75,
        },
        ..libimg::ColorGradeParams::default()
    };
    params.zones.shadows = libimg::LiftGammaGain {
        lift: [0.01, 0.0, -0.01],
        gamma: [1.05, 1.0, 0.97],
        gain: [1.0, 1.0, 1.02],
        offset: [0.0; 3],
    };
    params.zones.global.gamma = [1.02, 1.0, 0.99];
    Ok(libimg::PointwiseGradeChain {
        params,
        lut: Some(libimg::CubeLut::from_3d(
            size, [0.0; 3], [1.0; 3], entries, budget,
        )?),
    })
}

fn make_m26_radial_sp10(
    side: u32,
    budget: &ResourceBudget,
    workers: usize,
) -> Result<(Vec<f32>, libimg::MaskTileSummary)> {
    // pi * (730 / 4096)^2 = 9.98% active area.
    let half = (side as f32) * 0.5;
    let rad = ((side as f32) * (730.0 / 4096.0)).max(1.0);
    let prep = libimg::MaskSpec::Radial(libimg::RadialGradientMask {
        center: [half, half],
        radii: [rad, rad],
        rotation_rad: 0.0,
        feather: 0.5,
        falloff: libimg::MaskFalloff::Smoothstep,
        invert: false,
    })
    .prepare()?;
    Ok(prep.eval_with_summary_parallel(side, side, None, budget, Some(workers))?)
}

fn rgba_px_bits_eq(a: [f32; 4], b: [f32; 4]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
        && a[3].to_bits() == b[3].to_bits()
}

fn verify_m26_sparse_against_dense(
    width: usize,
    got: &[[f32; 4]],
    dense_ref: &[[f32; 4]],
    summary: &libimg::MaskTileSummary,
    label: &str,
) -> Result<()> {
    let mut bad_active = 0u64;
    let mut bad_empty = 0u64;
    for ty in 0..summary.rows() {
        for tx in 0..summary.cols() {
            let (Some(cov), Some(rect)) = (summary.get(tx, ty), summary.tile_rect(tx, ty)) else {
                bail!("{label}: missing tile ({tx}, {ty}) in MaskTileSummary");
            };
            let active = cov.is_active();
            let x0 = rect.x as usize;
            let x1 = x0 + rect.width as usize;
            let y0 = rect.y as usize;
            let y1 = y0 + rect.height as usize;
            for y in y0..y1 {
                let off = y * width;
                for (&g, &d) in got[off + x0..off + x1]
                    .iter()
                    .zip(&dense_ref[off + x0..off + x1])
                {
                    if active {
                        if !rgba_px_bits_eq(g, d) {
                            bad_active += 1;
                        }
                    } else if !rgba_px_bits_eq(g, M26_POISON_PX) {
                        bad_empty += 1;
                    }
                }
            }
        }
    }
    if bad_active != 0 || bad_empty != 0 {
        bail!("{label}: sparse parity failed (bad_active={bad_active}, bad_empty={bad_empty})");
    }
    Ok(())
}

fn m26_cpu_eng<'a>(id: &'a str, label: &'a str, simd: bool, threads: u32) -> EngineMeta<'a> {
    EngineMeta {
        id,
        label,
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: if simd {
            UnsafeTier::IsolatedSimdAsm
        } else {
            UnsafeTier::ForbidUnsafe
        },
        methodology: SotaMethodology::InProcess,
        threads,
    }
}

fn push_m26_exact_row(
    ctx: &mut SotaCtx,
    inp: &InputMeta<'_>,
    eng: &EngineMeta<'_>,
    st: SampleStats,
    sha: String,
    ref_sha: &str,
    notes: String,
) -> Result<()> {
    if sha != ref_sha {
        bail!(
            "M26 {} {} ({}) SHA-256 mismatch: {sha} != {ref_sha}",
            inp.workload_id,
            eng.id,
            inp.input_id
        );
    }
    let mut row = ctx.base_row(inp, eng, Some(st), SotaParityStatus::BitExact);
    row.output_sha256 = Some(sha);
    row.exact_mismatches = Some(0);
    row.max_abs_err = Some(0.0);
    row.notes = Some(notes);
    ctx.push_row(row)
}

/// M26 CPU SOTA workloads (placed in `color_science` with dedicated
/// `m26_{grade,blend,spatial}_sota` workloads and `libimg-m26-*` engine IDs so
/// all M20–M25 matchup denominators stay unchanged). Every output buffer is
/// reset or poisoned with `M26_POISON_PX` and hashed in full outside timing.
fn run_m26_ops_sota(ctx: &mut SotaCtx, budget: &ResourceBudget, cfg: M26OpsConfig) -> Result<()> {
    let side = cfg.side;
    let n = (side as usize) * (side as usize);
    let bytes = u64::from(side) * u64::from(side) * 16;
    let mt = cfg.mt_threads.max(1);
    let mt_u = mt as usize;
    let has_simd = cfg!(feature = "simd");
    let ctx_safe = ImgContext::new(budget.clone())?.with_simd_enabled(false);
    let ctx_simd = ImgContext::new(budget.clone())?.with_simd_enabled(has_simd);

    let src = make_m26_rgba(n, 0x2604_0001);
    let mut out_a = vec![M26_POISON_PX; n];
    let mut out_b = vec![M26_POISON_PX; n];

    // 1. m26_grade_sota: fused PointwiseGradeChain + baked N^3 CubeLut (in-place).
    let chain = make_m26_grade_chain(budget)?;
    let prep = chain.prepare_with_budget(budget)?;
    let t_bake = Instant::now();
    let baked_lut = prep.bake_to_cube_lut(cfg.lut_size, budget)?;
    let bake_ms = t_bake.elapsed().as_secs_f64() * 1e3;
    let lut_opts = libimg::LutApplyOptions {
        interpolation: libimg::ClutInterpolation::Tetrahedral,
        color_space: libimg::LutColorSpace::LinearSrgb,
        strength: 1.0,
    };
    let grade_id = format!("synth_grade_chain_{side}x{side}");
    let grade_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "m26_grade_sota",
        input_id: &grade_id,
        format_family: "rgba_f32",
        format_variant: "ev_mat_zone_oklch8_curve_lut17",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: bytes,
        input_sha256: None,
    };
    let (st_gs, ()) = time_op_with_reset(
        cfg.warmup,
        cfg.runs,
        &mut out_a,
        |b| b.copy_from_slice(&src),
        |b| {
            ctx_safe.apply_pointwise_grade_rgba_f32(&prep, b);
            Ok(())
        },
    )?;
    let grade_ref_sha = sha256_rgba_f32_le(&out_a);
    let mut r_gs = ctx.base_row(
        &grade_inp,
        &m26_cpu_eng("libimg-m26-grade-safe-1t", "libimg Grade Safe 1T", false, 1),
        Some(st_gs),
        SotaParityStatus::Reference,
    );
    r_gs.output_sha256 = Some(grade_ref_sha.clone());
    r_gs.notes = Some("in-place fused PointwiseGradeChain; reset & SHA-256 outside timing".into());
    ctx.push_row(r_gs)?;

    if has_simd {
        let (st_gv1, ()) = time_op_with_reset(
            cfg.warmup,
            cfg.runs,
            &mut out_b,
            |b| b.copy_from_slice(&src),
            |b| {
                ctx_simd.apply_pointwise_grade_rgba_f32(&prep, b);
                Ok(())
            },
        )?;
        push_m26_exact_row(
            ctx,
            &grade_inp,
            &m26_cpu_eng("libimg-m26-grade-simd-1t", "libimg Grade SIMD 1T", true, 1),
            st_gv1,
            sha256_rgba_f32_le(&out_b),
            &grade_ref_sha,
            "in-place fused PointwiseGradeChain; reset & SHA-256 outside timing".into(),
        )?;

        let (st_gvm, ()) = time_op_with_reset(
            cfg.warmup,
            cfg.runs,
            &mut out_b,
            |b| b.copy_from_slice(&src),
            |b| {
                let _ = ctx_simd.apply_pointwise_grade_parallel_rgba_f32(&prep, b, Some(mt_u))?;
                Ok(())
            },
        )?;
        push_m26_exact_row(
            ctx,
            &grade_inp,
            &m26_cpu_eng("libimg-m26-grade-simd-mt", "libimg Grade SIMD MT", true, mt),
            st_gvm,
            sha256_rgba_f32_le(&out_b),
            &grade_ref_sha,
            format!("in-place fused PointwiseGradeChain ({mt}T); reset & SHA-256 outside timing"),
        )?;
    }

    let (st_l1, ()) = time_op_with_reset(
        cfg.warmup,
        cfg.runs,
        &mut out_b,
        |b| b.copy_from_slice(&src),
        |b| {
            ctx_simd.apply_cube_lut_rgba_f32(&baked_lut, lut_opts, b)?;
            Ok(())
        },
    )?;
    let (lut_max, lut_rmse) = diff_rgba_f32(&out_b, &out_a);
    let lut_tol = if cfg.lut_size >= 65 { 0.05 } else { 0.25 };
    if !lut_max.is_finite() || !lut_rmse.is_finite() || lut_max > lut_tol {
        bail!(
            "M26 baked {}^3 LUT exceeded tolerance: max_abs={lut_max:.3e} (<= {lut_tol}), rmse={lut_rmse:.3e}",
            cfg.lut_size
        );
    }
    let lut_psnr = if lut_rmse > 0.0 {
        -20.0 * lut_rmse.log10()
    } else {
        120.0
    };
    let lut_ref_sha = sha256_rgba_f32_le(&out_b);
    let lut_label_1 = format!("libimg Baked {}^3 LUT 1T", cfg.lut_size);
    let mut r_l1 = ctx.base_row(
        &grade_inp,
        &m26_cpu_eng("libimg-m26-lut65-simd-1t", &lut_label_1, has_simd, 1),
        Some(st_l1),
        SotaParityStatus::WithinTol,
    );
    r_l1.output_sha256 = Some(lut_ref_sha.clone());
    r_l1.max_abs_err = Some(lut_max);
    r_l1.rmse = Some(lut_rmse);
    r_l1.psnr_db = Some(lut_psnr);
    r_l1.notes = Some(format!(
        "in-place baked {}^3 tetrahedral LUT (bake={bake_ms:.2}ms); err vs fused chain; reset outside timing",
        cfg.lut_size
    ));
    ctx.push_row(r_l1)?;

    // Also verify baked LUT Safe == SIMD bit-exact outside timing.
    if has_simd {
        out_a.copy_from_slice(&src);
        ctx_safe.apply_cube_lut_rgba_f32(&baked_lut, lut_opts, &mut out_a)?;
        let lut_safe_sha = sha256_rgba_f32_le(&out_a);
        if lut_safe_sha != lut_ref_sha {
            bail!("M26 baked LUT SIMD vs Safe SHA-256 mismatch: {lut_ref_sha} != {lut_safe_sha}");
        }
    }
    let (st_lm, ()) = time_op_with_reset(
        cfg.warmup,
        cfg.runs,
        &mut out_b,
        |b| b.copy_from_slice(&src),
        |b| {
            let _ =
                ctx_simd.apply_cube_lut_parallel_rgba_f32(&baked_lut, lut_opts, b, Some(mt_u))?;
            Ok(())
        },
    )?;
    let lut_label_m = format!("libimg Baked {}^3 LUT MT", cfg.lut_size);
    push_m26_exact_row(
        ctx,
        &grade_inp,
        &m26_cpu_eng("libimg-m26-lut65-simd-mt", &lut_label_m, has_simd, mt),
        st_lm,
        sha256_rgba_f32_le(&out_b),
        &lut_ref_sha,
        format!(
            "in-place baked {}^3 tetrahedral LUT ({mt}T); bit-exact vs 1T LUT (max_abs={lut_max:.3e} vs fused)",
            cfg.lut_size
        ),
    )?;
    drop(baked_lut);

    // 2. m26_blend_sota: 10% mask-sparse SoftLight + all 24 BlendModes sweep.
    let (mask, sp10) = make_m26_radial_sp10(side, budget, mt_u)?;
    let dst0 = make_m26_rgba(n, 0x2604_0002);
    let bopts = libimg::BlendOptions {
        mode: libimg::BlendMode::SoftLight,
        opacity: 0.75,
        alpha_mode: libimg::AlphaMode::Straight,
    };
    let sp_note = format!(
        "tiles e={}/u={}/p={}/total={}",
        sp10.empty_tiles(),
        sp10.uniform_tiles(),
        sp10.partial_tiles(),
        sp10.tile_count()
    );
    let blend_id = format!("synth_blend_softlight_sp10_{side}x{side}");
    let blend_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "m26_blend_sota",
        input_id: &blend_id,
        format_family: "rgba_f32",
        format_variant: "softlight_straight_radial10",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: bytes,
        input_sha256: None,
    };
    let (st_bs, ()) = time_op_with_reset(
        cfg.warmup,
        cfg.runs,
        &mut out_a,
        |b| b.copy_from_slice(&dst0),
        |b| {
            ctx_safe.blend_rgba_f32(side, side, &src, b, bopts, Some(&mask))?;
            Ok(())
        },
    )?;
    let blend_ref_sha = sha256_rgba_f32_le(&out_a);
    let mut r_bs = ctx.base_row(
        &blend_inp,
        &m26_cpu_eng(
            "libimg-m26-blend-safe-1t",
            "libimg Blend Dense Safe 1T",
            false,
            1,
        ),
        Some(st_bs),
        SotaParityStatus::Reference,
    );
    r_bs.output_sha256 = Some(blend_ref_sha.clone());
    r_bs.notes = Some(format!(
        "in-place dense SoftLight; {sp_note}; reset outside timing"
    ));
    ctx.push_row(r_bs)?;

    if has_simd {
        let (st_bv1, ()) = time_op_with_reset(
            cfg.warmup,
            cfg.runs,
            &mut out_b,
            |b| b.copy_from_slice(&dst0),
            |b| {
                ctx_simd.blend_rgba_f32(side, side, &src, b, bopts, Some(&mask))?;
                Ok(())
            },
        )?;
        push_m26_exact_row(
            ctx,
            &blend_inp,
            &m26_cpu_eng(
                "libimg-m26-blend-simd-1t",
                "libimg Blend Dense SIMD 1T",
                true,
                1,
            ),
            st_bv1,
            sha256_rgba_f32_le(&out_b),
            &blend_ref_sha,
            format!("in-place dense SoftLight; {sp_note}; reset outside timing"),
        )?;

        let (st_bvm, ()) = time_op_with_reset(
            cfg.warmup,
            cfg.runs,
            &mut out_b,
            |b| b.copy_from_slice(&dst0),
            |b| {
                let _ =
                    ctx_simd.blend_rgba_f32_parallel(&src, b, bopts, Some(&mask), Some(mt_u))?;
                Ok(())
            },
        )?;
        push_m26_exact_row(
            ctx,
            &blend_inp,
            &m26_cpu_eng(
                "libimg-m26-blend-simd-mt",
                "libimg Blend Dense SIMD MT",
                true,
                mt,
            ),
            st_bvm,
            sha256_rgba_f32_le(&out_b),
            &blend_ref_sha,
            format!("in-place dense SoftLight ({mt}T); {sp_note}; reset outside timing"),
        )?;
    }

    let (st_bsp, ()) = time_op_with_reset(
        cfg.warmup,
        cfg.runs,
        &mut out_b,
        |b| b.copy_from_slice(&dst0),
        |b| {
            let _ = ctx_simd.blend_rgba_f32_sparse_parallel(
                &src,
                b,
                bopts,
                Some(&mask),
                &sp10,
                Some(mt_u),
            )?;
            Ok(())
        },
    )?;
    let bsp_sha = sha256_rgba_f32_le(&out_b);
    if bsp_sha != blend_ref_sha {
        bail!("M26 sparse blend SHA-256 mismatch: {bsp_sha} != {blend_ref_sha}");
    }
    let mut r_bsp = ctx.base_row(
        &blend_inp,
        &m26_cpu_eng(
            "libimg-m26-blend-sparse-mt",
            "libimg Blend Sparse 10% MT",
            has_simd,
            mt,
        ),
        Some(st_bsp),
        SotaParityStatus::BitExact,
    );
    r_bsp.output_sha256 = Some(bsp_sha);
    r_bsp.exact_mismatches = Some(0);
    r_bsp.max_abs_err = Some(0.0);
    r_bsp.tile_count = Some(u32::try_from(sp10.tile_count()).unwrap_or(u32::MAX));
    r_bsp.tile_inner_px = Some(sp10.tile_size());
    r_bsp.notes = Some(format!(
        "in-place sparse 256x256 tiled SoftLight ({mt}T); {sp_note}; reset outside timing"
    ));
    ctx.push_row(r_bsp)?;
    drop(dst0);
    drop(mask);

    // All 24 BlendModes chained across 24 independent frames (full-frame SHA-256).
    let b24 = cfg.blend24_side;
    let b24_n = (b24 as usize) * (b24 as usize);
    let b24_src = make_m26_rgba(b24_n, 0x2604_0011);
    let b24_dst0 = make_m26_rgba(b24_n, 0x2604_0012);
    let mut b24_buf = vec![M26_POISON_PX; b24_n * 24];
    let reset_b24 = |buf: &mut Vec<[f32; 4]>| {
        for chunk in buf.chunks_exact_mut(b24_n) {
            chunk.copy_from_slice(&b24_dst0);
        }
    };
    let b24_id = format!("synth_blend_all24_{b24}x{b24}");
    let b24_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "m26_blend_sota",
        input_id: &b24_id,
        format_family: "rgba_f32",
        format_variant: "all24_modes_straight",
        vendor: None,
        width: b24,
        height: b24,
        frames: 24,
        input_bytes: u64::from(b24) * u64::from(b24) * 16 * 24,
        input_sha256: None,
    };
    let (st_24s, ()) = time_op_with_reset(cfg.warmup, cfg.runs, &mut b24_buf, reset_b24, |buf| {
        for (&mode, dst) in libimg::BlendMode::ALL
            .iter()
            .zip(buf.chunks_exact_mut(b24_n))
        {
            let opts = libimg::BlendOptions::new(mode).with_opacity(0.8);
            ctx_safe.blend_rgba_f32(b24, b24, &b24_src, dst, opts, None)?;
        }
        Ok(())
    })?;
    let b24_ref_sha = sha256_rgba_f32_le(&b24_buf);
    let mut r_24s = ctx.base_row(
        &b24_inp,
        &m26_cpu_eng(
            "libimg-m26-blend24-safe-1t",
            "libimg 24-Blend Safe 1T",
            false,
            1,
        ),
        Some(st_24s),
        SotaParityStatus::Reference,
    );
    r_24s.output_sha256 = Some(b24_ref_sha.clone());
    r_24s.cases_passed = Some(24);
    r_24s.notes = Some(
        "all 24 BlendMode::ALL (Straight, opacity=0.8); reset & SHA-256 outside timing".into(),
    );
    ctx.push_row(r_24s)?;

    if has_simd {
        let (st_24v1, ()) =
            time_op_with_reset(cfg.warmup, cfg.runs, &mut b24_buf, reset_b24, |buf| {
                for (&mode, dst) in libimg::BlendMode::ALL
                    .iter()
                    .zip(buf.chunks_exact_mut(b24_n))
                {
                    let opts = libimg::BlendOptions::new(mode).with_opacity(0.8);
                    ctx_simd.blend_rgba_f32(b24, b24, &b24_src, dst, opts, None)?;
                }
                Ok(())
            })?;
        let sha_24v1 = sha256_rgba_f32_le(&b24_buf);
        if sha_24v1 != b24_ref_sha {
            bail!("M26 24-blend SIMD 1T SHA-256 mismatch: {sha_24v1} != {b24_ref_sha}");
        }
        let mut r_24v1 = ctx.base_row(
            &b24_inp,
            &m26_cpu_eng(
                "libimg-m26-blend24-simd-1t",
                "libimg 24-Blend SIMD 1T",
                true,
                1,
            ),
            Some(st_24v1),
            SotaParityStatus::BitExact,
        );
        r_24v1.output_sha256 = Some(sha_24v1);
        r_24v1.exact_mismatches = Some(0);
        r_24v1.max_abs_err = Some(0.0);
        r_24v1.cases_passed = Some(24);
        r_24v1.notes =
            Some("all 24 BlendMode::ALL (Straight, opacity=0.8); 24/24 bit-exact".into());
        ctx.push_row(r_24v1)?;

        let (st_24vm, ()) =
            time_op_with_reset(cfg.warmup, cfg.runs, &mut b24_buf, reset_b24, |buf| {
                for (&mode, dst) in libimg::BlendMode::ALL
                    .iter()
                    .zip(buf.chunks_exact_mut(b24_n))
                {
                    let opts = libimg::BlendOptions::new(mode).with_opacity(0.8);
                    let _ =
                        ctx_simd.blend_rgba_f32_parallel(&b24_src, dst, opts, None, Some(mt_u))?;
                }
                Ok(())
            })?;
        let sha_24vm = sha256_rgba_f32_le(&b24_buf);
        if sha_24vm != b24_ref_sha {
            bail!("M26 24-blend SIMD MT SHA-256 mismatch: {sha_24vm} != {b24_ref_sha}");
        }
        let mut r_24vm = ctx.base_row(
            &b24_inp,
            &m26_cpu_eng(
                "libimg-m26-blend24-simd-mt",
                "libimg 24-Blend SIMD MT",
                true,
                mt,
            ),
            Some(st_24vm),
            SotaParityStatus::BitExact,
        );
        r_24vm.output_sha256 = Some(sha_24vm);
        r_24vm.exact_mismatches = Some(0);
        r_24vm.max_abs_err = Some(0.0);
        r_24vm.cases_passed = Some(24);
        r_24vm.notes = Some(format!(
            "all 24 BlendMode::ALL ({mt}T, Straight, opacity=0.8); 24/24 bit-exact"
        ));
        ctx.push_row(r_24vm)?;
    }
    drop(b24_buf);

    // 3. m26_spatial_sota: UnsharpMask (+ 10% sparse), Median 3x3, Guided r=4, Bandpass 3-band.
    let dims = (side, side);
    let usm = libimg::UnsharpMask {
        radius: 2.0,
        amount: 1.5,
        threshold: 0.02,
    };
    let usm_fx = libimg::SpatialFx::UnsharpMask(usm);
    let usm_id = format!("synth_usm_s2_{side}x{side}");
    let usm_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "m26_spatial_sota",
        input_id: &usm_id,
        format_family: "rgba_f32",
        format_variant: "unsharp_r2_a1.5_t0.02",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: bytes,
        input_sha256: None,
    };
    out_a.fill(M26_POISON_PX);
    let (st_us, ()) = time_op(cfg.warmup, cfg.runs, 0, || {
        let _ = ctx_safe.apply_spatial_fx_rgba_f32_into(
            dims,
            &src,
            &mut out_a,
            usm_fx,
            libimg::SpatialFxOptions::sequential(),
            budget,
        )?;
        Ok(())
    })?;
    let usm_ref_sha = sha256_rgba_f32_le(&out_a);
    let mut r_us = ctx.base_row(
        &usm_inp,
        &m26_cpu_eng(
            "libimg-m26-sfx-safe-1t",
            "libimg SpatialFx Safe 1T",
            false,
            1,
        ),
        Some(st_us),
        SotaParityStatus::Reference,
    );
    r_us.output_sha256 = Some(usm_ref_sha.clone());
    r_us.notes = Some("halo-tiled 256x256; poisoned output & SHA-256 outside timing".into());
    ctx.push_row(r_us)?;

    if has_simd {
        out_b.fill(M26_POISON_PX);
        let (st_uv1, ()) = time_op(cfg.warmup, cfg.runs, 0, || {
            let _ = ctx_simd.apply_spatial_fx_rgba_f32_into(
                dims,
                &src,
                &mut out_b,
                usm_fx,
                libimg::SpatialFxOptions::sequential(),
                budget,
            )?;
            Ok(())
        })?;
        push_m26_exact_row(
            ctx,
            &usm_inp,
            &m26_cpu_eng(
                "libimg-m26-sfx-simd-1t",
                "libimg SpatialFx SIMD 1T",
                true,
                1,
            ),
            st_uv1,
            sha256_rgba_f32_le(&out_b),
            &usm_ref_sha,
            "halo-tiled 256x256; poisoned output & SHA-256 outside timing".into(),
        )?;

        out_b.fill(M26_POISON_PX);
        let (st_uvm, ()) = time_op(cfg.warmup, cfg.runs, 0, || {
            let _ = ctx_simd.apply_spatial_fx_rgba_f32_into(
                dims,
                &src,
                &mut out_b,
                usm_fx,
                libimg::SpatialFxOptions::parallel(Some(mt_u)),
                budget,
            )?;
            Ok(())
        })?;
        push_m26_exact_row(
            ctx,
            &usm_inp,
            &m26_cpu_eng(
                "libimg-m26-sfx-simd-mt",
                "libimg SpatialFx SIMD MT",
                true,
                mt,
            ),
            st_uvm,
            sha256_rgba_f32_le(&out_b),
            &usm_ref_sha,
            format!("halo-tiled 256x256 ({mt}T); poisoned output & SHA-256 outside timing"),
        )?;
    }

    out_b.fill(M26_POISON_PX);
    let (st_usp, ()) = time_op(cfg.warmup, cfg.runs, 0, || {
        let _ = ctx_simd.apply_spatial_fx_rgba_f32_into(
            dims,
            &src,
            &mut out_b,
            usm_fx,
            libimg::SpatialFxOptions::parallel(Some(mt_u)).with_mask_summary(&sp10),
            budget,
        )?;
        Ok(())
    })?;
    verify_m26_sparse_against_dense(side as usize, &out_b, &out_a, &sp10, "m26_usm_sp10")?;
    let mut r_usp = ctx.base_row(
        &usm_inp,
        &m26_cpu_eng(
            "libimg-m26-sfx-sparse-mt",
            "libimg SpatialFx Sparse 10% MT",
            has_simd,
            mt,
        ),
        Some(st_usp),
        SotaParityStatus::BitExact,
    );
    r_usp.output_sha256 = Some(sha256_rgba_f32_le(&out_b));
    r_usp.exact_mismatches = Some(0);
    r_usp.max_abs_err = Some(0.0);
    r_usp.tile_count = Some(u32::try_from(sp10.tile_count()).unwrap_or(u32::MAX));
    r_usp.tile_inner_px = Some(sp10.tile_size());
    r_usp.tile_halo_px = Some(usm.halo_radius());
    r_usp.notes = Some(format!(
        "sparse halo-tiled ({mt}T); {sp_note}; active tiles exact vs dense, empty tiles sentinel-verified"
    ));
    ctx.push_row(r_usp)?;

    let med_fx = libimg::SpatialFx::Median(libimg::MedianFilter { radius: 1 });
    let med_id = format!("synth_median3_{side}x{side}");
    let med_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "m26_spatial_sota",
        input_id: &med_id,
        format_family: "rgba_f32",
        format_variant: "median_3x3",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: bytes,
        input_sha256: None,
    };
    out_a.fill(M26_POISON_PX);
    let (st_ms, ()) = time_op(cfg.warmup, cfg.runs, 0, || {
        let _ = ctx_safe.apply_spatial_fx_rgba_f32_into(
            dims,
            &src,
            &mut out_a,
            med_fx,
            libimg::SpatialFxOptions::sequential(),
            budget,
        )?;
        Ok(())
    })?;
    let med_ref_sha = sha256_rgba_f32_le(&out_a);
    let mut r_ms = ctx.base_row(
        &med_inp,
        &m26_cpu_eng(
            "libimg-m26-sfx-safe-1t",
            "libimg SpatialFx Safe 1T",
            false,
            1,
        ),
        Some(st_ms),
        SotaParityStatus::Reference,
    );
    r_ms.output_sha256 = Some(med_ref_sha.clone());
    r_ms.notes = Some("exact 3x3 sorting network; poisoned output & SHA-256 outside timing".into());
    ctx.push_row(r_ms)?;

    if has_simd {
        out_b.fill(M26_POISON_PX);
        let (st_mv1, ()) = time_op(cfg.warmup, cfg.runs, 0, || {
            let _ = ctx_simd.apply_spatial_fx_rgba_f32_into(
                dims,
                &src,
                &mut out_b,
                med_fx,
                libimg::SpatialFxOptions::sequential(),
                budget,
            )?;
            Ok(())
        })?;
        push_m26_exact_row(
            ctx,
            &med_inp,
            &m26_cpu_eng(
                "libimg-m26-sfx-simd-1t",
                "libimg SpatialFx SIMD 1T",
                true,
                1,
            ),
            st_mv1,
            sha256_rgba_f32_le(&out_b),
            &med_ref_sha,
            "exact 3x3 sorting network; poisoned output & SHA-256 outside timing".into(),
        )?;

        out_b.fill(M26_POISON_PX);
        let (st_mvm, ()) = time_op(cfg.warmup, cfg.runs, 0, || {
            let _ = ctx_simd.apply_spatial_fx_rgba_f32_into(
                dims,
                &src,
                &mut out_b,
                med_fx,
                libimg::SpatialFxOptions::parallel(Some(mt_u)),
                budget,
            )?;
            Ok(())
        })?;
        push_m26_exact_row(
            ctx,
            &med_inp,
            &m26_cpu_eng(
                "libimg-m26-sfx-simd-mt",
                "libimg SpatialFx SIMD MT",
                true,
                mt,
            ),
            st_mvm,
            sha256_rgba_f32_le(&out_b),
            &med_ref_sha,
            format!("exact 3x3 sorting network ({mt}T); poisoned output & SHA-256 outside timing"),
        )?;
    }

    let gf_fx = libimg::SpatialFx::Guided(libimg::GuidedFilter {
        radius: 4,
        eps: 0.01,
        detail_gain: 0.5,
    });
    let gf_id = format!("synth_guided_r4_{side}x{side}");
    let gf_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "m26_spatial_sota",
        input_id: &gf_id,
        format_family: "rgba_f32",
        format_variant: "guided_r4_eps0.01_g0.5",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: bytes,
        input_sha256: None,
    };
    out_a.fill(M26_POISON_PX);
    let (st_gfs, ()) = time_op(cfg.warmup, cfg.runs, 0, || {
        let _ = ctx_safe.apply_spatial_fx_rgba_f32_into(
            dims,
            &src,
            &mut out_a,
            gf_fx,
            libimg::SpatialFxOptions::sequential(),
            budget,
        )?;
        Ok(())
    })?;
    let gf_ref_sha = sha256_rgba_f32_le(&out_a);
    let mut r_gfs = ctx.base_row(
        &gf_inp,
        &m26_cpu_eng(
            "libimg-m26-sfx-safe-1t",
            "libimg SpatialFx Safe 1T",
            false,
            1,
        ),
        Some(st_gfs),
        SotaParityStatus::Reference,
    );
    r_gfs.output_sha256 = Some(gf_ref_sha.clone());
    r_gfs.notes =
        Some("O(1)-radius box-guided f64; poisoned output & SHA-256 outside timing".into());
    ctx.push_row(r_gfs)?;

    out_b.fill(M26_POISON_PX);
    let (st_gfm, ()) = time_op(cfg.warmup, cfg.runs, 0, || {
        let _ = ctx_safe.apply_spatial_fx_rgba_f32_into(
            dims,
            &src,
            &mut out_b,
            gf_fx,
            libimg::SpatialFxOptions::parallel(Some(mt_u)),
            budget,
        )?;
        Ok(())
    })?;
    push_m26_exact_row(
        ctx,
        &gf_inp,
        &m26_cpu_eng(
            "libimg-m26-sfx-safe-mt",
            "libimg SpatialFx Safe MT",
            false,
            mt,
        ),
        st_gfm,
        sha256_rgba_f32_le(&out_b),
        &gf_ref_sha,
        format!("O(1)-radius box-guided f64 ({mt}T); poisoned output & SHA-256 outside timing"),
    )?;

    let bp_fx = libimg::SpatialFx::Bandpass(libimg::BandpassDetail::three_band(
        1.0, 2.5, 5.0, 1.4, 0.8, 1.2,
    ));
    let bp_id = format!("synth_bandpass_3b_{side}x{side}");
    let bp_inp = InputMeta {
        category: SotaCategory::ColorScience,
        workload_id: "m26_spatial_sota",
        input_id: &bp_id,
        format_family: "rgba_f32",
        format_variant: "bandpass_3band_dog",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: bytes,
        input_sha256: None,
    };
    out_a.fill(M26_POISON_PX);
    let _ = ctx_safe.apply_spatial_fx_rgba_f32_into(
        dims,
        &src,
        &mut out_a,
        bp_fx,
        libimg::SpatialFxOptions::sequential(),
        budget,
    )?;
    let bp_ref_sha = sha256_rgba_f32_le(&out_a);
    out_b.fill(M26_POISON_PX);
    let (st_bpm, ()) = time_op(cfg.warmup, cfg.runs, 0, || {
        let _ = ctx_simd.apply_spatial_fx_rgba_f32_into(
            dims,
            &src,
            &mut out_b,
            bp_fx,
            libimg::SpatialFxOptions::parallel(Some(mt_u)),
            budget,
        )?;
        Ok(())
    })?;
    push_m26_exact_row(
        ctx,
        &bp_inp,
        &m26_cpu_eng(
            "libimg-m26-sfx-simd-mt",
            "libimg SpatialFx SIMD MT",
            has_simd,
            mt,
        ),
        st_bpm,
        sha256_rgba_f32_le(&out_b),
        &bp_ref_sha,
        format!("3-band telescoping DoG ({mt}T); bit-exact vs 1T Safe; poisoned output"),
    )
}

/// M26 GPU SOTA workloads (`wgpu_m26_ops`): fused `M26_POINTWISE_GRADE_WGSL`,
/// `M26_BLEND_MASK_WGSL` (dense vs 10% sparse tile-skip), `M26_SPATIAL_FX_WGSL`
/// (UnsharpMask & GuidedFilter), and `BatchDoubleBuffer` 8×1 MP overlap.
/// Uses dedicated `libimg-m26-*` engine IDs and omits `vram_cap_bytes` so the
/// historical `wgpu-vs-cpu` denominator and 51.1 MP VRAM fallback stay intact.
#[cfg(feature = "wgpu")]
fn run_m26_wgpu_ops(
    ctx: &mut SotaCtx,
    backend: &libimg::wgpu::WgpuBackend,
    adapter_name: &str,
    budget: &ResourceBudget,
    w: u32,
    r: u32,
) -> Result<()> {
    let runs = r.max(3);
    let warmup = w.min(1);
    let adapter_tag = format!(
        "{adapter_name} ({}); unified_memory={}",
        backend.adapter_info().backend,
        backend.adapter_info().unified_memory
    );
    let img_ctx = ImgContext::new(budget.clone())?.with_simd_enabled(cfg!(feature = "simd"));
    let cpu_eng = EngineMeta {
        id: "libimg-m26-cpu-1t",
        label: "libimg M26 CPU 1T",
        version: LIBIMG_VERSION,
        is_libimg: false,
        unsafe_tier: if cfg!(feature = "simd") {
            UnsafeTier::IsolatedSimdAsm
        } else {
            UnsafeTier::ForbidUnsafe
        },
        methodology: SotaMethodology::InProcess,
        threads: 1,
    };
    let mk_gpu = |id, label| EngineMeta {
        id,
        label,
        version: LIBIMG_VERSION,
        is_libimg: true,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::WgpuCompute,
        threads: 1,
    };

    let side = 1024u32;
    let n = (side as usize) * (side as usize);
    let bytes = u64::from(side) * u64::from(side) * 16;
    let src = make_m26_rgba(n, 0x2604_1001);
    let chain = make_m26_grade_chain(budget)?;
    let prep = chain.prepare_with_budget(budget)?;
    let gparams = libimg::GpuPointwiseGradeParams::from_prepared(&prep, budget)?;

    // (a) Fused PointwiseGradeChain 1024x1024
    let g_inp = InputMeta {
        category: SotaCategory::WgpuTiled,
        workload_id: "wgpu_m26_ops",
        input_id: "synth_m26_grade_1024x1024",
        format_family: "rgba_f32",
        format_variant: "m26_pointwise_grade",
        vendor: None,
        width: side,
        height: side,
        frames: 1,
        input_bytes: bytes,
        input_sha256: None,
    };
    let (st_gc, gc_out) = time_op(warmup, runs, 0, || {
        let mut buf = src.clone();
        img_ctx.apply_pointwise_grade_rgba_f32(&prep, &mut buf);
        Ok(buf)
    })?;
    let mut r_gc = ctx.base_row(&g_inp, &cpu_eng, Some(st_gc), SotaParityStatus::Reference);
    r_gc.output_sha256 = Some(sha256_rgba_f32_le(&gc_out));
    ctx.push_row(r_gc)?;

    let (st_gg, gg_out) = time_op(warmup, runs, 0, || {
        Ok(backend.apply_pointwise_grade_params_rgba_f32((side, side), &src, &gparams, budget)?)
    })?;
    if gg_out.telemetry.transfer.vram_live_bytes != 0 {
        bail!(
            "m26 wgpu grade leaked {} B VRAM",
            gg_out.telemetry.transfer.vram_live_bytes
        );
    }
    let (g_max, g_rmse) = diff_rgba_f32(&gg_out.pixels, &gc_out);
    let g_par = check_wgpu_parity_tol(g_inp.workload_id, g_inp.input_id, 0.0, g_max, g_rmse)?;
    let mut r_gg = ctx.base_row(
        &g_inp,
        &mk_gpu("libimg-m26-wgpu-grade", "libimg wgpu M26 Grade"),
        Some(st_gg),
        g_par,
    );
    r_gg.output_sha256 = Some(sha256_rgba_f32_le(&gg_out.pixels));
    r_gg.peak_vram_bytes = Some(gg_out.telemetry.transfer.vram_peak_bytes);
    r_gg.h2d_bytes = Some(gg_out.telemetry.transfer.h2d_bytes);
    r_gg.d2h_bytes = Some(gg_out.telemetry.transfer.d2h_bytes);
    r_gg.max_abs_err = Some(g_max);
    r_gg.rmse = Some(g_rmse);
    r_gg.notes = Some(format!(
        "{adapter_tag}; dispatches={} shader={:.2}ms",
        gg_out.telemetry.transfer.compute_dispatches,
        gg_out.telemetry.t_shader_ns as f64 / 1e6
    ));
    ctx.push_row(r_gg)?;

    // (b) Blend + 10% radial mask 2048x2048 (64 tiles): CPU / GPU dense / GPU sparse
    let bside = 2048u32;
    let bn = (bside as usize) * (bside as usize);
    let bsrc = make_m26_rgba(bn, 0x2604_1002);
    let bdst = make_m26_rgba(bn, 0x2604_1003);
    let (bmask, bsp10) =
        make_m26_radial_sp10(bside, budget, ctx.protocol.mt_threads.max(1) as usize)?;
    let bopts = libimg::BlendOptions {
        mode: libimg::BlendMode::SoftLight,
        opacity: 0.75,
        alpha_mode: libimg::AlphaMode::Straight,
    };
    let b_inp = InputMeta {
        category: SotaCategory::WgpuTiled,
        workload_id: "wgpu_m26_ops",
        input_id: "synth_m26_blend_sp10_2048x2048",
        format_family: "rgba_f32",
        format_variant: "m26_blend_softlight_sp10",
        vendor: None,
        width: bside,
        height: bside,
        frames: 1,
        input_bytes: u64::from(bside) * u64::from(bside) * 16,
        input_sha256: None,
    };
    let (st_bc, bc_out) = time_op(warmup, runs, 0, || {
        let mut buf = bdst.clone();
        img_ctx.blend_rgba_f32(bside, bside, &bsrc, &mut buf, bopts, Some(&bmask))?;
        Ok(buf)
    })?;
    let mut r_bc = ctx.base_row(&b_inp, &cpu_eng, Some(st_bc), SotaParityStatus::Reference);
    r_bc.output_sha256 = Some(sha256_rgba_f32_le(&bc_out));
    ctx.push_row(r_bc)?;

    for (eid, elbl, use_sparse) in [
        (
            "libimg-m26-wgpu-blend-dense",
            "libimg wgpu M26 Blend Dense",
            false,
        ),
        (
            "libimg-m26-wgpu-blend-sparse",
            "libimg wgpu M26 Blend Sparse",
            true,
        ),
    ] {
        let (st_bg, bg_out) = time_op(warmup, runs, 0, || {
            let req = libimg::GpuBlendMaskRequest {
                options: bopts,
                mask: libimg::GpuBlendMask::Buffer(&bmask),
                tile_summary: if use_sparse { Some(&bsp10) } else { None },
            };
            Ok(backend.apply_blend_mask_rgba_f32((bside, bside), &bsrc, &bdst, &req, budget)?)
        })?;
        let out = bg_out.output;
        if out.telemetry.transfer.vram_live_bytes != 0 {
            bail!(
                "m26 {eid} leaked {} B VRAM",
                out.telemetry.transfer.vram_live_bytes
            );
        }
        let (b_max, b_rmse) = diff_rgba_f32(&out.pixels, &bc_out);
        let b_par = check_wgpu_parity_tol(b_inp.workload_id, b_inp.input_id, 0.0, b_max, b_rmse)?;
        let mut row = ctx.base_row(&b_inp, &mk_gpu(eid, elbl), Some(st_bg), b_par);
        row.output_sha256 = Some(sha256_rgba_f32_le(&out.pixels));
        row.peak_vram_bytes = Some(out.telemetry.transfer.vram_peak_bytes);
        row.h2d_bytes = Some(out.telemetry.transfer.h2d_bytes);
        row.d2h_bytes = Some(out.telemetry.transfer.d2h_bytes);
        row.max_abs_err = Some(b_max);
        row.rmse = Some(b_rmse);
        if use_sparse {
            row.tile_count = Some(u32::try_from(bsp10.tile_count()).unwrap_or(u32::MAX));
            row.tile_inner_px = Some(bsp10.tile_size());
        }
        row.notes = Some(format!(
            "{adapter_tag}; dispatches={} shader={:.2}ms tiles_e={}/{}",
            out.telemetry.transfer.compute_dispatches,
            out.telemetry.t_shader_ns as f64 / 1e6,
            bsp10.empty_tiles(),
            bsp10.tile_count()
        ));
        ctx.push_row(row)?;
    }
    drop((bsrc, bdst, bmask, bc_out));

    // (c) SpatialFx 1024x1024: UnsharpMask (2-pass) & GuidedFilter (4-pass)
    let usm = libimg::UnsharpMask {
        radius: 2.0,
        amount: 1.5,
        threshold: 0.02,
    };
    let gf = libimg::GuidedFilter {
        radius: 4,
        eps: 0.01,
        detail_gain: 0.5,
    };
    for (iid, variant, eid, elbl, cfx, gfx) in [
        (
            "synth_m26_usm_s2_1024x1024",
            "m26_spatial_usm_r2",
            "libimg-m26-wgpu-usm",
            "libimg wgpu M26 UnsharpMask",
            libimg::SpatialFx::UnsharpMask(usm),
            libimg::GpuSpatialFx::UnsharpMask(usm),
        ),
        (
            "synth_m26_guided_r4_1024x1024",
            "m26_spatial_guided_r4",
            "libimg-m26-wgpu-guided",
            "libimg wgpu M26 GuidedFilter",
            libimg::SpatialFx::Guided(gf),
            libimg::GpuSpatialFx::Guided(gf),
        ),
    ] {
        let s_inp = InputMeta {
            category: SotaCategory::WgpuTiled,
            workload_id: "wgpu_m26_ops",
            input_id: iid,
            format_family: "rgba_f32",
            format_variant: variant,
            vendor: None,
            width: side,
            height: side,
            frames: 1,
            input_bytes: bytes,
            input_sha256: None,
        };
        let (st_sc, (sc_out, _)) = time_op(warmup, runs, 0, || {
            Ok(img_ctx.apply_spatial_fx_rgba_f32(
                (side, side),
                &src,
                cfx,
                libimg::SpatialFxOptions::sequential(),
                budget,
            )?)
        })?;
        let mut r_sc = ctx.base_row(&s_inp, &cpu_eng, Some(st_sc), SotaParityStatus::Reference);
        r_sc.output_sha256 = Some(sha256_rgba_f32_le(&sc_out));
        ctx.push_row(r_sc)?;

        let (st_sg, sg_out) = time_op(warmup, runs, 0, || {
            Ok(backend.apply_spatial_fx_rgba_f32((side, side), &src, None, gfx, budget)?)
        })?;
        if sg_out.telemetry.transfer.vram_live_bytes != 0 {
            bail!(
                "m26 {eid} leaked {} B VRAM",
                sg_out.telemetry.transfer.vram_live_bytes
            );
        }
        let (s_max, s_rmse) = diff_rgba_f32(&sg_out.pixels, &sc_out);
        let s_par = check_wgpu_parity_tol(s_inp.workload_id, s_inp.input_id, 0.0, s_max, s_rmse)?;
        let mut r_sg = ctx.base_row(&s_inp, &mk_gpu(eid, elbl), Some(st_sg), s_par);
        r_sg.output_sha256 = Some(sha256_rgba_f32_le(&sg_out.pixels));
        r_sg.peak_vram_bytes = Some(sg_out.telemetry.transfer.vram_peak_bytes);
        r_sg.h2d_bytes = Some(sg_out.telemetry.transfer.h2d_bytes);
        r_sg.d2h_bytes = Some(sg_out.telemetry.transfer.d2h_bytes);
        r_sg.max_abs_err = Some(s_max);
        r_sg.rmse = Some(s_rmse);
        r_sg.notes = Some(format!(
            "{adapter_tag}; dispatches={} shader={:.2}ms",
            sg_out.telemetry.transfer.compute_dispatches,
            sg_out.telemetry.t_shader_ns as f64 / 1e6
        ));
        ctx.push_row(r_sg)?;
    }

    // (d) BatchDoubleBuffer 8x1024x1024: CPU 1T Median 3x3 prep + GPU fused Grade.
    // Full-frame SHA-256 across all 8 frames is computed outside the timed runs.
    let bframes = 8usize;
    let raw_frames: Vec<Vec<[f32; 4]>> = (0..bframes)
        .map(|i| make_m26_rgba(n, 0x2604_2000 + i as u64))
        .collect();
    let mut batch = libimg::BatchDoubleBuffer::new(backend, side, side, budget)?;
    let prep_frame = |idx: usize, dst: &mut [[f32; 4]]| {
        libimg::apply_spatial_fx_rgba_f32_into(
            (side, side),
            &raw_frames[idx],
            dst,
            libimg::SpatialFx::Median(libimg::MedianFilter { radius: 1 }),
            libimg::SpatialFxOptions::sequential(),
            budget,
        )?;
        Ok(())
    };
    let mut hash_batch = |mode: libimg::BatchMode| -> Result<String> {
        let mut h = Sha256::new();
        let _ = batch.run_op(
            backend,
            bframes,
            libimg::BatchGpuOp::PointwiseGrade(&gparams),
            mode,
            budget,
            (prep_frame, |idx, out| {
                h.update((idx as u64).to_le_bytes());
                h.update(sha256_rgba_f32_le(out).as_bytes());
                Ok(())
            }),
        )?;
        Ok(hex::encode(h.finalize()))
    };
    let seq_sha = hash_batch(libimg::BatchMode::Sequential)?;
    let ov_sha = hash_batch(libimg::BatchMode::Overlapped)?;
    if seq_sha != ov_sha {
        bail!("M26 BatchDoubleBuffer full-frame SHA-256 mismatch: {ov_sha} != {seq_sha}");
    }

    let (st_seq, rep_seq) = time_op(warmup, runs, 0, || {
        Ok(batch.run_op(
            backend,
            bframes,
            libimg::BatchGpuOp::PointwiseGrade(&gparams),
            libimg::BatchMode::Sequential,
            budget,
            (prep_frame, |_idx, out| {
                black_box(out.last());
                Ok(())
            }),
        )?)
    })?;
    let (st_ov, rep_ov) = time_op(warmup, runs, 0, || {
        Ok(batch.run_op(
            backend,
            bframes,
            libimg::BatchGpuOp::PointwiseGrade(&gparams),
            libimg::BatchMode::Overlapped,
            budget,
            (prep_frame, |_idx, out| {
                black_box(out.last());
                Ok(())
            }),
        )?)
    })?;
    let final_stats = batch.into_stats();
    if final_stats.vram_live_bytes != 0 {
        bail!(
            "M26 BatchDoubleBuffer leaked {} B VRAM",
            final_stats.vram_live_bytes
        );
    }
    let batch_inp = InputMeta {
        category: SotaCategory::WgpuTiled,
        workload_id: "wgpu_m26_ops",
        input_id: "synth_m26_batch_8x1024x1024",
        format_family: "rgba_f32",
        format_variant: "batch_med3_prep_gpu_grade",
        vendor: None,
        width: side,
        height: side,
        frames: bframes as u32,
        input_bytes: bytes * (bframes as u64),
        input_sha256: None,
    };
    let mut r_seq = ctx.base_row(
        &batch_inp,
        &mk_gpu("libimg-m26-wgpu-batch-seq", "libimg wgpu Batch Sequential"),
        Some(st_seq),
        SotaParityStatus::Reference,
    );
    r_seq.output_sha256 = Some(seq_sha);
    r_seq.peak_vram_bytes = Some(final_stats.vram_peak_bytes);
    r_seq.notes = Some(format!(
        "{adapter_tag}; 8x1MP prep={:.1}ms gpu={:.1}ms; full-frame SHA-256 verified outside timing",
        rep_seq.cpu_prep_ns as f64 / 1e6,
        rep_seq.gpu_exec_ns as f64 / 1e6
    ));
    ctx.push_row(r_seq)?;

    let speedup = st_seq.median_ns as f64 / (st_ov.median_ns.max(1) as f64);
    let mut r_ov = ctx.base_row(
        &batch_inp,
        &mk_gpu(
            "libimg-m26-wgpu-batch-overlap",
            "libimg wgpu Batch Overlapped",
        ),
        Some(st_ov),
        SotaParityStatus::BitExact,
    );
    r_ov.output_sha256 = Some(ov_sha);
    r_ov.exact_mismatches = Some(0);
    r_ov.max_abs_err = Some(0.0);
    r_ov.peak_vram_bytes = Some(final_stats.vram_peak_bytes);
    r_ov.notes = Some(format!(
        "{adapter_tag}; 8x1MP {speedup:.2}x vs seq; prep={:.1}ms gpu={:.1}ms wait={:.1}ms saved={:.1}ms final_vram_live=0",
        rep_ov.cpu_prep_ns as f64 / 1e6,
        rep_ov.gpu_exec_ns as f64 / 1e6,
        rep_ov.prep_wait_ns as f64 / 1e6,
        rep_ov.overlap_saved_ns as f64 / 1e6
    ));
    ctx.push_row(r_ov)
}

fn stats_from_samples_ns(samples: &[u64]) -> Result<SampleStats> {
    if samples.is_empty() {
        bail!("wasm_simd128 kernel returned zero timing samples");
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let median_ns = median_sorted_u64(&sorted);
    let min_ns = sorted[0];
    let mut devs: Vec<u64> = sorted.iter().map(|&s| s.abs_diff(median_ns)).collect();
    devs.sort_unstable();
    let mad_ns = median_sorted_u64(&devs);
    Ok(SampleStats {
        runs: u32::try_from(sorted.len()).unwrap_or(u32::MAX),
        median_ns,
        min_ns,
        mad_ns,
        cpu_time_ns: 0,
    })
}

fn push_wasm_simd128_report(
    ctx: &mut SotaCtx,
    report: &crate::wasm_runner::WasmSimd128Report,
) -> Result<()> {
    let workload_id = format!("v8_rustc_{}", report.rustc_version);
    let scalar_label = format!("wasm32 scalar no-simd ({})", report.rustc_version);
    let simd_label = format!("wasm32::simd128 ({})", report.rustc_version);
    let scalar_eng = EngineMeta {
        id: "libimg-wasm-scalar",
        label: &scalar_label,
        version: &report.rustc_version,
        is_libimg: false,
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        methodology: SotaMethodology::V8Wasm,
        threads: 1,
    };
    let simd_eng = EngineMeta {
        id: "libimg-wasm-simd128",
        label: &simd_label,
        version: &report.rustc_version,
        is_libimg: true,
        unsafe_tier: UnsafeTier::IsolatedSimdAsm,
        methodology: SotaMethodology::V8Wasm,
        threads: 1,
    };
    for k in &report.kernels {
        if k.cases_passed == 0
            || k.scalar_mismatches != 0
            || k.simd_mismatches != 0
            || !k.checksum_match
        {
            bail!(
                "wasm_simd128 parity failure on {}: cases_passed={}, scalar_mismatches={}, simd_mismatches={}, checksum_match={}",
                k.input_id,
                k.cases_passed,
                k.scalar_mismatches,
                k.simd_mismatches,
                k.checksum_match
            );
        }
        let nosimd = stats_from_samples_ns(&k.nosimd_ns)?;
        let same_mod = stats_from_samples_ns(&k.same_mod_scalar_ns)?;
        let simd = stats_from_samples_ns(&k.simd_ns)?;
        let inp = InputMeta {
            category: SotaCategory::WasmSimd128,
            workload_id: &workload_id,
            input_id: &k.input_id,
            format_family: "wasm",
            format_variant: "simd128",
            vendor: None,
            width: 0,
            height: 0,
            frames: 1,
            input_bytes: 0,
            input_sha256: None,
        };
        let mut srow = ctx.base_row(&inp, &scalar_eng, Some(nosimd), SotaParityStatus::Reference);
        srow.cpu_time_ns = None;
        srow.cases_passed = Some(k.cases_passed);
        srow.notes = Some(format!(
            "{} (--no-liftoff); active_isa=Scalar (compiled with -simd128)",
            report.chrome_version
        ));
        ctx.push_row(srow)?;

        let same_ms = same_mod.median_ns as f64 / 1e6;
        let vs_same = same_mod.median_ns as f64 / (simd.median_ns.max(1) as f64);
        let vs_nosimd = nosimd.median_ns as f64 / (simd.median_ns.max(1) as f64);
        let mut vrow = ctx.base_row(&inp, &simd_eng, Some(simd), SotaParityStatus::BitExact);
        vrow.cpu_time_ns = None;
        vrow.cases_passed = Some(k.cases_passed);
        vrow.exact_mismatches = Some(0);
        vrow.max_abs_err = Some(0.0);
        vrow.notes = Some(format!(
            "{} (--no-liftoff); active_isa=WasmSimd128; same_mod_scalar={same_ms:.2}ms ({vs_same:.2}x); vs_nosimd={vs_nosimd:.2}x",
            report.chrome_version
        ));
        ctx.push_row(vrow)?;
    }
    Ok(())
}

fn run_wasm_simd128(ctx: &mut SotaCtx, warmup: u32, runs: u32) -> Result<()> {
    let report = crate::wasm_runner::run_headless_chrome_wasm_simd128(
        warmup,
        runs,
        std::time::Duration::from_secs(240),
    )?;
    push_wasm_simd128_report(ctx, &report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_simd128_kernel_table_and_row_builder_contract() {
        use crate::wasm_runner::{
            WASM_SIMD128_KERNELS, WasmSimd128KernelReport, WasmSimd128Report,
        };
        let names: std::collections::BTreeSet<&str> =
            WASM_SIMD128_KERNELS.iter().map(|&(n, _)| n).collect();
        assert_eq!(names.len(), 28);
        for expected in [
            "bayer_amaze_hv_row_f32",
            "rw2_unpack_lsb14_9_u16",
            "av1_quantize_block",
            "av1_sad_u16",
            "av1_satd_u16",
            "av1_sse_i32",
            "av1_rgb8_to_yuv444_row",
            "av1_rgb8_to_yuv420_pair",
            "rgba_blend_over_u8",
            "rgba_diff_bounds_u8",
            "rgba_to_rgb_copy",
            "gif_composite_indexed_row",
            "cube_lut_3d_tetra_rgba_f32",
            "pointwise_grade_rgba_f32",
            "blend_mode_rgba_f32",
            "mask_eval_f32",
            "convolve_sym_h_rgba_f32",
            "convolve_sym_v_rgba_f32",
            "median3x3_row_rgba_f32",
        ] {
            assert!(names.contains(expected), "missing {expected}");
        }
        assert!(!parse_categories_default(&[]).contains(&SotaCategory::WasmSimd128));

        let mut ctx = SotaCtx {
            run_id: "run-test-wasm-simd128".to_string(),
            host_env_sha256: "0".repeat(64),
            cache_dir: PathBuf::new(),
            assets: BTreeMap::new(),
            protocol: SotaProtocol {
                codec_warmup: 1,
                codec_runs: 1,
                codec_min_sample_ms: 0,
                jxl_warmup: 1,
                jxl_runs: 1,
                raw_warmup: 1,
                raw_runs: 1,
                raw_min_sample_ms: 0,
                color_warmup: 1,
                color_runs: 1,
                wgpu_warmup: 1,
                wgpu_runs: 1,
                burst_warmup: 1,
                burst_runs: 1,
                mt_threads: 1,
            },
            skip_real_assets: true,
            allow_missing: false,
            skipped_missing_assets: 0,
            #[cfg(feature = "wgpu")]
            gpu_backend: SotaGpuBackend::Auto,
            rows: Vec::new(),
        };
        let report = WasmSimd128Report {
            rustc_version: "1.101.0".to_string(),
            chrome_version: "Google Chrome 159.0".to_string(),
            kernels: vec![WasmSimd128KernelReport {
                input_id: "rgba_blend_over_u8".to_string(),
                cases_passed: 126,
                scalar_mismatches: 0,
                simd_mismatches: 0,
                checksum_match: true,
                nosimd_ns: vec![20_000_000, 22_000_000, 18_000_000],
                same_mod_scalar_ns: vec![19_000_000, 20_000_000, 21_000_000],
                simd_ns: vec![5_000_000, 5_500_000, 4_500_000],
            }],
        };
        push_wasm_simd128_report(&mut ctx, &report).unwrap();
        assert_eq!(ctx.rows.len(), 2);
        assert_eq!(ctx.rows[0].engine_id, "libimg-wasm-scalar");
        assert_eq!(ctx.rows[0].parity_status, SotaParityStatus::Reference);
        assert_eq!(ctx.rows[0].median_ns, Some(20_000_000));
        assert_eq!(ctx.rows[0].cpu_time_ns, None);
        assert_eq!(ctx.rows[1].engine_id, "libimg-wasm-simd128");
        assert_eq!(ctx.rows[1].parity_status, SotaParityStatus::BitExact);
        assert_eq!(ctx.rows[1].exact_mismatches, Some(0));
        assert_eq!(ctx.rows[1].max_abs_err, Some(0.0));
        assert_eq!(ctx.rows[1].cases_passed, Some(126));

        let mut bad = report.clone();
        bad.kernels[0].simd_mismatches = 1;
        assert!(push_wasm_simd128_report(&mut ctx, &bad).is_err());

        let mut zero_cases = report;
        zero_cases.kernels[0].cases_passed = 0;
        assert!(push_wasm_simd128_report(&mut ctx, &zero_cases).is_err());
    }

    #[test]
    fn ffmpeg_encoder_token_and_decode_rgb8_psnr_fail_closed() -> Result<()> {
        let enc_list = "\
Encoders:
 V..... = Video
 ------
 V....D libaom-av1           libaom AV1 (codec av1)
 V....D other_enc            wrapper mentioning librav1e in description
 V....D librav1e_exp         experimental encoder
";
        assert!(ffmpeg_has_encoder(enc_list, "libaom-av1"));
        assert!(!ffmpeg_has_encoder(enc_list, "libaom"));
        assert!(!ffmpeg_has_encoder(enc_list, "librav1e"));
        assert!(ffmpeg_has_encoder(enc_list, "librav1e_exp"));
        assert!(!ffmpeg_has_encoder(enc_list, "V....D"));

        let budget = large_budget();
        let img_ctx = ImgContext::new(budget)?;
        let caps = libimg::DecodeCapabilities::default();
        let rgb_spec = libimg::ImageSpec::new(4, 3, libimg::PixelFormat::RGB8)?;
        let rgb = DecodedImage::new(rgb_spec, caps, vec![120u8; 4 * 3 * 3])?;
        let rgb_wire = img_ctx.encode_bytes(&rgb, CodecFormat::Qoi)?;
        let psnr = decode_rgb8_psnr(&img_ctx, &rgb, &rgb_wire)?;
        assert!(psnr.is_finite() && psnr >= 100.0);

        // Corrupt / undecodable bytes fail closed.
        assert!(decode_rgb8_psnr(&img_ctx, &rgb, b"not-an-avif").is_err());

        // Non-RGB8 image with the exact same byte length (3*3*4 == 4*3*3 == 36)
        // must fail closed on PixelFormat mismatch.
        let rgba_spec = libimg::ImageSpec::new(3, 3, libimg::PixelFormat::RGBA8)?;
        let rgba = DecodedImage::new(rgba_spec, caps, vec![120u8; 3 * 3 * 4])?;
        let rgba_wire = img_ctx.encode_bytes(&rgba, CodecFormat::Qoi)?;
        assert!(decode_rgb8_psnr(&img_ctx, &rgb, &rgba_wire).is_err());

        // Same format & byte length, transposed dimensions (3x4 vs 4x3).
        let rot_spec = libimg::ImageSpec::new(3, 4, libimg::PixelFormat::RGB8)?;
        let rot = DecodedImage::new(rot_spec, caps, vec![120u8; 3 * 4 * 3])?;
        let rot_wire = img_ctx.encode_bytes(&rot, CodecFormat::Qoi)?;
        assert!(decode_rgb8_psnr(&img_ctx, &rgb, &rot_wire).is_err());
        Ok(())
    }

    #[test]
    fn m25_sota_rows_preserve_historical_denominators() -> Result<()> {
        let budget = large_budget();
        let tmp = tempfile::TempDir::new()?;
        let mut ctx = SotaCtx {
            run_id: "test-m25-w3".to_owned(),
            host_env_sha256: "0".repeat(64),
            cache_dir: tmp.path().to_path_buf(),
            assets: BTreeMap::new(),
            protocol: SotaProtocol {
                codec_warmup: 0,
                codec_runs: 3,
                codec_min_sample_ms: 0,
                jxl_warmup: 0,
                jxl_runs: 3,
                raw_warmup: 0,
                raw_runs: 3,
                raw_min_sample_ms: 0,
                color_warmup: 0,
                color_runs: 3,
                wgpu_warmup: 0,
                wgpu_runs: 3,
                burst_warmup: 0,
                burst_runs: 3,
                mt_threads: 2,
            },
            skip_real_assets: true,
            allow_missing: false,
            skipped_missing_assets: 0,
            #[cfg(feature = "wgpu")]
            gpu_backend: SotaGpuBackend::Auto,
            rows: Vec::new(),
        };
        let (fallback, _) = make_synth_sdr_hdr_pair(64, 64, 4.0, [1.0, 1.0, 1.0])?;
        run_m25_codec_simd(&mut ctx, &fallback, &budget, 0, 3, false)?;
        run_m25_style_match_sota(&mut ctx, &budget, 0, 3, 64)?;
        run_m26_ops_sota(
            &mut ctx,
            &budget,
            M26OpsConfig {
                warmup: 0,
                runs: 1,
                mt_threads: 2,
                side: 64,
                blend24_side: 16,
                lut_size: 17,
            },
        )?;

        let workloads: std::collections::BTreeSet<&str> =
            ctx.rows.iter().map(|r| r.workload_id.as_str()).collect();
        for expected in [
            "avif_encode_simd",
            "webp_vp8_mt",
            "seq_anim_simd",
            "style_match_sota",
            "m26_grade_sota",
            "m26_blend_sota",
            "m26_spatial_sota",
        ] {
            assert!(
                workloads.contains(expected),
                "missing M25 workload {expected} in {workloads:?}"
            );
        }
        let host_c_prefixes = [
            "host-c-", "libpng", "libjpeg", "libwebp", "libavif", "libtiff", "giflib", "openexr",
        ];
        for row in &ctx.rows {
            assert!(
                !matches!(
                    row.workload_id.as_str(),
                    "decode"
                        | "jpeg_encode"
                        | "webp_lossy_encode"
                        | "png_encode"
                        | "exr_dwa_decode"
                        | "exr_dwa_encode"
                        | "jpeg_progressive_encode"
                        | "png_encode_fast"
                        | "exr_dwa_decode_simd"
                        | "avif_hbd_decode"
                        | "cc24_dcp"
                        | "highlight_recovery"
                ),
                "M25 row collided with historical workload {}",
                row.workload_id
            );
            assert!(
                !matches!(
                    row.engine_id.as_str(),
                    "libimg-simd" | "libimg-safe" | "libimg-wgpu-tiled" | "libimg-cpu-1t"
                ),
                "M25 row polluted classic engine ID {}",
                row.engine_id
            );
            assert!(
                !row.engine_id.ends_with("-enc-simd") && !row.engine_id.ends_with("-enc-safe"),
                "M25 row polluted M23 codecs-enc-* matchup: {}",
                row.engine_id
            );
            assert!(
                !host_c_prefixes.iter().any(|p| row.engine_id.starts_with(p)),
                "M25 row matched isHostCEngine: {}",
                row.engine_id
            );
            assert!(
                !row.engine_id.starts_with("image-rs")
                    && !row.engine_id.starts_with("rawtherapee")
                    && !row.engine_id.starts_with("darktable"),
                "M25 row matched external opponent prefix: {}",
                row.engine_id
            );
            assert!(row.output_sha256.is_some());
        }
        let fit_row = ctx
            .rows
            .iter()
            .find(|r| r.engine_id == "libimg-style-fit")
            .unwrap();
        assert!(fit_row.de00_mean.is_some_and(|v| v.is_finite() && v >= 0.0));
        assert!(fit_row.de00_max.is_some_and(|v| v.is_finite() && v >= 0.0));
        assert!(fit_row.psnr_db.is_some_and(|v| v.is_finite() && v > 20.0));
        let rt_row = ctx
            .rows
            .iter()
            .find(|r| r.input_id.starts_with("synth_geom_roundtrip_"))
            .unwrap();
        assert!(rt_row.psnr_db.is_some_and(|v| v.is_finite() && v > 25.0));
        Ok(())
    }

    #[test]
    fn sota_gpu_backend_parse_and_apple_silicon_caps_snapshot() {
        for (raw, expected) in [
            ("auto", SotaGpuBackend::Auto),
            ("PRIMARY", SotaGpuBackend::Primary),
            ("Metal", SotaGpuBackend::Metal),
            ("vulkan", SotaGpuBackend::Vulkan),
        ] {
            let parsed = SotaGpuBackend::from_id(raw).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(SotaGpuBackend::from_id(parsed.as_str()).unwrap(), expected);
        }
        assert!(SotaGpuBackend::from_id("cuda").is_err());

        let ram = 64 * 1024 * 1024 * 1024_u64;
        let gpu = GpuDeviceSpec {
            vendor: "Apple".to_string(),
            adapter: "Apple M4 Max".to_string(),
            backend: "metal".to_string(),
            driver_version: "Metal 3".to_string(),
            unified_memory: true,
        };
        let tc = TargetCapabilitiesSpec {
            simd_level: "neon".to_string(),
            vector_lanes_f32: 4,
            performance_cores: 12,
            efficiency_cores: 4,
            cacheline_bytes: 128,
            unified_memory: true,
            unified_memory_bytes: Some(ram),
            memory_architecture: Some("unified".to_string()),
            is_apple_gpu: true,
            gpu_core_count: Some(40),
            gpu_dynamic_caching: Some(true),
            gpu_mappable_primary_buffers: Some(true),
            gpu_max_buffer_bytes: Some(48 * 1024 * 1024 * 1024),
            gpu_max_workgroup_storage_bytes: Some(32_768),
            isa_flags: vec![
                "neon".to_string(),
                "fp16".to_string(),
                "dotprod".to_string(),
            ],
        };
        let env = HostEnvSpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            machine_id: "apple-m4-max-local".to_string(),
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            cpu_model: "Apple M4 Max".to_string(),
            cpu_features: vec!["neon".to_string()],
            physical_cores: 16,
            logical_cores: 16,
            l1d_bytes: 131_072,
            l2_bytes: 16 * 1024 * 1024,
            l3_bytes: 0,
            ram_bytes: ram,
            allocator: "system".to_string(),
            governor: "macos-default".to_string(),
            gpu: Some(gpu),
            wasm_host: None,
            os_kernel: None,
            numa_nodes: Some(1),
            turbo_enabled: None,
            smt_enabled: Some(false),
            stream_triad_gb_s: None,
            rapl_available: Some(false),
            target_capabilities: Some(tc),
        };
        let sha = env.canonical_sha256().unwrap();
        let snap = SotaCapabilitiesSnapshot::from_host_env(&env, &sha);
        assert_eq!(snap.schema_version, SOTA_CAPS_SCHEMA_VERSION);
        assert!(snap.unified_memory);
        assert_eq!(snap.unified_memory_bytes, Some(ram));
        assert_eq!(
            snap.target_capabilities.as_ref().unwrap().simd_level,
            "neon"
        );
        assert!(snap.target_capabilities.as_ref().unwrap().is_apple_gpu);
        let json = serde_json::to_string(&snap).unwrap();
        let back: SotaCapabilitiesSnapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(back, snap);
    }

    #[test]
    fn synth_p3_softproof_fixture_triggers_out_of_gamut_roundtrip() -> libimg::ImgResult<()> {
        let budget = libimg::ResourceBudget::default();
        let p3_buf = make_synth_p3_softproof_fixture(64);
        let mut dst = vec![[0.0f32; 4]; p3_buf.len()];
        let p3 = libimg::ops::ColorProfile::display_p3();
        let srgb = libimg::ops::ColorProfile::srgb();
        let tf = libimg::SoftProofTransform::new(
            &p3,
            &srgb,
            &p3,
            libimg::SoftProofOptions::default(),
            &budget,
        )?;
        let rep = tf.apply_rgba_f32(&p3_buf, &mut dst, false, &budget)?;
        assert!(
            rep.out_of_gamut_pct > 15.0 && rep.out_of_gamut_pct < 50.0,
            "expected ~25% OOG quadrant, got {:.2}%",
            rep.out_of_gamut_pct
        );
        assert!(
            rep.max_gamut_delta_e > 5.0,
            "expected substantial P3->sRGB dE76, got {:.2}",
            rep.max_gamut_delta_e
        );
        Ok(())
    }

    #[test]
    fn m23_encode_and_pipeline_rows_preserve_scoreboard_denominators() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let budget = ResourceBudget::default();
        let proto = SotaProtocol {
            codec_warmup: 0,
            codec_runs: 3,
            codec_min_sample_ms: 0,
            jxl_warmup: 0,
            jxl_runs: 3,
            raw_warmup: 0,
            raw_runs: 3,
            raw_min_sample_ms: 0,
            color_warmup: 0,
            color_runs: 3,
            wgpu_warmup: 0,
            wgpu_runs: 3,
            burst_warmup: 0,
            burst_runs: 3,
            mt_threads: 2,
        };
        let mut ctx = SotaCtx {
            run_id: "test-m23-w3".to_owned(),
            host_env_sha256: "0".repeat(64),
            cache_dir: tmp.path().to_path_buf(),
            assets: BTreeMap::new(),
            protocol: proto,
            skip_real_assets: true,
            allow_missing: true,
            skipped_missing_assets: 0,
            #[cfg(feature = "wgpu")]
            gpu_backend: SotaGpuBackend::Auto,
            rows: Vec::new(),
        };

        let (w, h) = (64u32, 64u32);
        let rgb: Vec<u8> = (0..(w * h * 3) as usize)
            .map(|i| ((i * 37 + 11) & 0xFF) as u8)
            .collect();
        let spec = libimg::ImageSpec::new(w, h, libimg::PixelFormat::RGB8)?;
        let img_ctx = ImgContext::new(budget.clone())?;
        let png = libimg::encode_png_with_simd(&spec, &rgb, false)?;
        let fallback = img_ctx.decode_bytes(&png)?;
        run_m23_encode_simd(&mut ctx, &fallback, &budget, 0, 3)?;
        run_m23_raw_ingest_and_pipeline(&mut ctx, &budget, 0, 3)?;

        let workloads: std::collections::BTreeSet<&str> =
            ctx.rows.iter().map(|r| r.workload_id.as_str()).collect();
        for expected in [
            "jpeg_encode",
            "webp_lossy_encode",
            "png_encode",
            "raw_multicam_ingest",
            "mudroom_pipeline_batch",
        ] {
            assert!(
                workloads.contains(expected),
                "missing M23 workload {expected} in {workloads:?}"
            );
        }

        // Verify none of the emitted rows enter the classic codecs (image-rs/Host C/
        // simd-vs-safe), RAW (37), or external color-science matchup filters in app.js.
        for row in &ctx.rows {
            if matches!(
                row.workload_id.as_str(),
                "jpeg_encode" | "webp_lossy_encode" | "png_encode"
            ) {
                assert!(
                    row.input_id.starts_with("synth_64x64_"),
                    "expected dynamic synth_64x64_ stem, got {}",
                    row.input_id
                );
            }
            assert!(
                row.is_libimg,
                "unexpected non-libimg row: {}",
                row.engine_id
            );
            assert_ne!(row.category, SotaCategory::Raw);
            assert!(
                !matches!(row.engine_id.as_str(), "libimg-simd" | "libimg-safe"),
                "row {} must not pollute classic codec/raw matchup engine IDs",
                row.workload_id
            );
            assert!(
                row.output_sha256.is_some(),
                "missing sha for {}",
                row.workload_id
            );
            assert!(
                row.median_ns.is_some_and(|ns| ns > 0),
                "missing timing for {}",
                row.workload_id
            );
        }

        // When `simd` is enabled, W1 encode SIMD rows must be bit-exact vs safe.
        #[cfg(feature = "simd")]
        for wl in ["jpeg_encode", "webp_lossy_encode", "png_encode"] {
            let safe = ctx
                .rows
                .iter()
                .find(|r| r.workload_id == wl && r.engine_id.ends_with("-safe") && r.threads == 1)
                .expect("safe row");
            let simd = ctx
                .rows
                .iter()
                .find(|r| r.workload_id == wl && r.engine_id.ends_with("-simd") && r.threads == 1)
                .expect("simd row");
            assert_eq!(
                safe.output_sha256, simd.output_sha256,
                "{wl} simd vs safe sha"
            );
            assert_eq!(simd.parity_status, SotaParityStatus::BitExact);
        }
        Ok(())
    }

    #[test]
    fn m24_codec_rows_preserve_scoreboard_denominators() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let budget = ResourceBudget::default();
        let proto = SotaProtocol {
            codec_warmup: 0,
            codec_runs: 3,
            codec_min_sample_ms: 0,
            jxl_warmup: 0,
            jxl_runs: 3,
            raw_warmup: 0,
            raw_runs: 3,
            raw_min_sample_ms: 0,
            color_warmup: 0,
            color_runs: 3,
            wgpu_warmup: 0,
            wgpu_runs: 3,
            burst_warmup: 0,
            burst_runs: 3,
            mt_threads: 1,
        };
        let mut ctx = SotaCtx {
            run_id: "test-m24-w3".to_owned(),
            host_env_sha256: "0".repeat(64),
            cache_dir: tmp.path().to_path_buf(),
            assets: BTreeMap::new(),
            protocol: proto,
            skip_real_assets: true,
            allow_missing: true,
            skipped_missing_assets: 0,
            #[cfg(feature = "wgpu")]
            gpu_backend: SotaGpuBackend::Auto,
            rows: Vec::new(),
        };

        let (fallback, fallback_hdr) = make_synth_sdr_hdr_pair(64, 64, 4.0, [1.0, 1.0, 1.0])?;
        run_m24_codec_simd(
            &mut ctx,
            &fallback,
            (&fallback_hdr, "synth_hdr_64x64", 4.0),
            &budget,
            0,
            3,
        )?;

        let workloads: std::collections::BTreeSet<&str> =
            ctx.rows.iter().map(|r| r.workload_id.as_str()).collect();
        for expected in [
            "jpeg_progressive_encode",
            "png_encode_fast",
            "exr_dwa_decode_simd",
            "avif_hbd_decode",
        ] {
            assert!(
                workloads.contains(expected),
                "missing M24 workload {expected} in {workloads:?}"
            );
        }

        let img_rs: Vec<_> = ctx
            .rows
            .iter()
            .filter(|r| r.engine_id == "image-rs-png-fast-adapt")
            .collect();
        assert_eq!(img_rs.len(), 1);
        assert_eq!(img_rs[0].workload_id, "png_encode_fast");
        assert!(!img_rs[0].is_libimg);
        assert_eq!(img_rs[0].parity_status, SotaParityStatus::BitExact);

        let host_c_prefixes = [
            "host-c-", "libpng", "libjpeg", "libwebp", "libavif", "libtiff", "giflib", "openexr",
        ];
        for row in &ctx.rows {
            assert_eq!(row.category, SotaCategory::Codecs);
            assert!(
                !matches!(
                    row.workload_id.as_str(),
                    "decode"
                        | "jpeg_encode"
                        | "webp_lossy_encode"
                        | "png_encode"
                        | "exr_dwa_decode"
                        | "exr_dwa_encode"
                ),
                "M24 row collided with historical workload {}",
                row.workload_id
            );
            assert!(
                !matches!(
                    row.engine_id.as_str(),
                    "libimg-simd" | "libimg-safe" | "libimg-wgpu-tiled" | "libimg-cpu-1t"
                ),
                "M24 row {} polluted classic engine ID {}",
                row.workload_id,
                row.engine_id
            );
            assert!(
                !row.engine_id.ends_with("-enc-simd") && !row.engine_id.ends_with("-enc-safe"),
                "M24 row {} polluted M23 codecs-enc-* matchup: {}",
                row.workload_id,
                row.engine_id
            );
            assert!(
                !host_c_prefixes.iter().any(|p| row.engine_id.starts_with(p)),
                "M24 row {} matched isHostCEngine: {}",
                row.workload_id,
                row.engine_id
            );
            if !row.is_libimg {
                assert_eq!(row.engine_id, "image-rs-png-fast-adapt");
                assert_eq!(row.workload_id, "png_encode_fast");
            }
            assert!(row.output_sha256.is_some());
            assert!(row.median_ns.is_some_and(|ns| ns > 0));
        }

        // Verify both DWAA and DWAB are present and SIMD matches safe bit-for-bit.
        for tag in ["synth_hdr_64x64_dwaa", "synth_hdr_64x64_dwab"] {
            assert!(
                ctx.rows
                    .iter()
                    .any(|r| r.workload_id == "exr_dwa_decode_simd" && r.input_id == tag),
                "missing {tag}"
            );
        }
        #[cfg(feature = "simd")]
        for wl in [
            "jpeg_progressive_encode",
            "png_encode_fast",
            "exr_dwa_decode_simd",
            "avif_hbd_decode",
        ] {
            let safe_rows: Vec<_> = ctx
                .rows
                .iter()
                .filter(|r| r.workload_id == wl && r.engine_id.ends_with("-safe"))
                .collect();
            assert!(!safe_rows.is_empty(), "missing safe rows for {wl}");
            for safe in safe_rows {
                let simd = ctx
                    .rows
                    .iter()
                    .find(|r| {
                        r.workload_id == wl
                            && r.input_id == safe.input_id
                            && r.engine_id.ends_with("-simd")
                    })
                    .expect("paired simd row");
                assert_eq!(
                    safe.output_sha256, simd.output_sha256,
                    "{wl}/{} simd vs safe sha",
                    safe.input_id
                );
                assert_eq!(simd.parity_status, SotaParityStatus::BitExact);
            }
        }
        Ok(())
    }

    #[test]
    fn wgpu_parity_tol_gates_within_tol_and_rejects_outliers_and_nan() {
        assert_eq!(
            check_wgpu_parity_tol("synth_cube_lut", "in", 1e-6, 1e-4, 0.0).expect("at limit"),
            SotaParityStatus::WithinTol
        );
        assert!(check_wgpu_parity_tol("synth_cube_lut", "in", 1.1e-6, 0.0, 0.0).is_err());
        assert!(check_wgpu_parity_tol("synth_cube_lut", "in", 0.0, 1.1e-4, 0.0).is_err());
        assert!(check_wgpu_parity_tol("synth_cube_lut", "in", f64::NAN, 0.0, 0.0).is_err());
        assert!(check_wgpu_parity_tol("synth_cube_lut", "in", 0.0, f64::NAN, 0.0).is_err());
        assert!(check_wgpu_parity_tol("synth_cube_lut", "in", 0.0, 0.0, f64::NAN).is_err());
        assert!(check_wgpu_parity_tol("synth_cube_lut", "in", 0.0, f64::INFINITY, 0.0).is_err());
    }
}
