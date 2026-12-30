//! Deterministic, opt-in (`feature = "ai"`) micro-benchmark harness for
//! `libimg::ai` covering SafeTensors (`F32`/`F16`/`BF16`), 5-point Umeyama
//! alignment (`112 × 112`), CLIP byte-level BPE tokenization, `cosine_top_k`
//! (`safe_1t` / `simd_1t` / `MT` / `wgpu`), a `320 × 320`
//! Conv+Depthwise+Linear `VisionGraph` (CPU vs `wgpu`), and end-to-end
//! CLIP-style text + image zero-shot retrieval.
//!
//! This module is strictly read-only with respect to repository telemetry: it
//! never opens or modifies `data/benchmarks.sqlite` or `README.md`.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::hint::black_box;
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use libimg::ai::{
    ARCFACE_112_TEMPLATE, AiTensor, BackendSelector, CLIP_END_OF_WORD, ClipBpeTokenizer,
    ClipTokenizerConfig, ColorEncoding, Conv2dParams, CosineMatch, CosineTopKOptions,
    CpuVisionBackend, FaceLandmarks5, GraphImageEmbedder, GraphTextEmbedder, ImageEmbedder,
    ImageInput, ImagePreprocess, MAX_AI_WORKERS, Pool2dParams, SafeTensorEntry, SafeTensorsFile,
    SimilarityAlign, TensorDType, TensorOp, TensorShape, TextEmbedder, TextEmbedderConfig,
    TextPooling, VectorNorm, VisionGraph, VisionModelBackend, WeightStore,
    cosine_top_k_with_options, f32_to_bf16_bits, f32_to_f16_bits, l2_normalize_in_place,
    serialize_safetensors, simd_compiled, wgpu_compiled,
};
use libimg::core::ResourceBudget;
use libimg::ir::ImageViewF32;
use serde::{Deserialize, Serialize};

use crate::stats::{SplitMix64, median_sorted_u64};

/// Schema identifier emitted in [`AiBenchReport::schema`].
pub const AI_BENCH_SCHEMA: &str = "libimg.ai_bench@v1";

/// Default deterministic PRNG seed for `libimg-bench ai`.
pub const DEFAULT_AI_BENCH_SEED: u64 = 0x2703_a1be_0000_0001;

/// Maximum permitted CPU-vs-GPU absolute floating-point discrepancy.
pub const AI_BENCH_GPU_PARITY_TOL: f32 = 1e-4;

/// Workload scale profile for [`run_ai_bench`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiBenchProfile {
    /// Full micro-benchmark dimensions (`100k × 512` CPU cosine, `32k × 512`
    /// `wgpu` cosine, `1k` CLIP prompts, `320 × 320` vision graph).
    #[default]
    Full,
    /// Compact dimensions exercising every workload family and parity oracle
    /// quickly in debug/CI tests.
    Smoke,
}

impl AiBenchProfile {
    /// Parse a CLI `--profile` value (`full` or `smoke`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "full" => Ok(Self::Full),
            "smoke" => Ok(Self::Smoke),
            other => bail!("unsupported ai --profile '{other}' (expected full or smoke)"),
        }
    }
}

/// Output rendering format for [`render_ai_bench`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AiBenchFormat {
    /// Human-readable Markdown summary table followed by structured JSON.
    #[default]
    Both,
    /// Pretty-printed structured JSON only.
    Json,
    /// Human-readable Markdown summary table only.
    Md,
}

impl AiBenchFormat {
    /// Parse a CLI `--format` value (`both`, `json`, or `md`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "both" => Ok(Self::Both),
            "json" => Ok(Self::Json),
            "md" | "markdown" => Ok(Self::Md),
            other => bail!("unsupported ai --format '{other}' (expected both, json, or md)"),
        }
    }
}

/// Execution options for [`run_ai_bench`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AiBenchOptions {
    /// Workload size profile.
    pub profile: AiBenchProfile,
    /// Timed iterations per steady-state row (`>= 1`).
    pub runs: usize,
    /// Warmup iterations prior to timing each steady-state row.
    pub warmup: usize,
    /// Multi-threaded CPU worker count (`1..=MAX_AI_WORKERS`).
    pub mt_threads: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Skip `wgpu` rows even when compiled with `feature = "wgpu"`.
    pub skip_wgpu: bool,
    /// Optional substring filter matched against workload names.
    pub filter: Option<String>,
}

impl Default for AiBenchOptions {
    fn default() -> Self {
        Self {
            profile: AiBenchProfile::Full,
            runs: 3,
            warmup: 1,
            mt_threads: MAX_AI_WORKERS,
            seed: DEFAULT_AI_BENCH_SEED,
            skip_wgpu: false,
            filter: None,
        }
    }
}

impl AiBenchOptions {
    /// Validate option bounds.
    pub fn validate(&self) -> Result<()> {
        if self.runs == 0 {
            bail!("ai --runs must be >= 1");
        }
        if self.mt_threads == 0 || self.mt_threads > MAX_AI_WORKERS {
            bail!(
                "ai --mt-threads must be in 1..={MAX_AI_WORKERS}, got {}",
                self.mt_threads
            );
        }
        Ok(())
    }

    fn matches_filter(&self, workload: &str) -> bool {
        match self.filter.as_deref().map(str::trim) {
            None | Some("") => true,
            Some(needle) => workload.contains(needle),
        }
    }
}

/// One measured benchmark row in [`AiBenchReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AiBenchRow {
    /// Workload identifier (e.g. `"cosine_topk_100000x512"`).
    pub workload: String,
    /// Backend/execution variant (e.g. `"cpu_simd_12t"`, `"wgpu_steady_cached"`).
    pub variant: String,
    /// Raw per-iteration elapsed durations in nanoseconds.
    pub samples_ns: Vec<u64>,
    /// Minimum sample latency in milliseconds.
    pub min_ms: f64,
    /// Median sample latency in milliseconds.
    pub median_ms: f64,
    /// Maximum sample latency in milliseconds.
    pub max_ms: f64,
    /// Throughput derived from `median_ns`.
    pub throughput: f64,
    /// Unit describing [`Self::throughput`] (e.g. `"headers/s"`,
    /// `"MiB/s (decoded f32)"`, `"prompts/s"`).
    pub throughput_unit: String,
    /// Optional peak live activation/VRAM bytes reported by the backend.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_live_bytes: Option<u64>,
    /// Optional maximum absolute difference against the CPU reference output.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs_diff: Option<f32>,
    /// Deterministic FNV-1a 64-bit checksum over the measured output.
    pub checksum_u64: u64,
}

/// Structured JSON report returned by [`run_ai_bench`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AiBenchReport {
    /// Schema tag ([`AI_BENCH_SCHEMA`]).
    pub schema: String,
    /// Executed workload profile.
    pub profile: AiBenchProfile,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Timed iterations requested per steady-state row.
    pub runs: usize,
    /// Warmup iterations requested per steady-state row.
    pub warmup: usize,
    /// Multi-threaded CPU worker count used.
    pub mt_threads: usize,
    /// Whether `libimg-ai` was compiled with `feature = "simd"`.
    pub simd_compiled: bool,
    /// Whether `libimg-ai` was compiled with `feature = "wgpu"`.
    pub wgpu_compiled: bool,
    /// Default provider picked by [`BackendSelector::probe`] for the host
    /// capability snapshot.
    pub probed_provider: String,
    /// Sanitized active GPU adapter name when `wgpu` initialized.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wgpu_adapter: Option<String>,
    /// Active `wgpu` backend API name when initialized.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wgpu_backend: Option<String>,
    /// Reason `wgpu` rows were omitted, if applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wgpu_skipped_reason: Option<String>,
    /// Ordered benchmark rows.
    pub rows: Vec<AiBenchRow>,
}

#[derive(Clone, Copy)]
struct ProfileDims {
    st_tensors: usize,
    st_edge: usize,
    align_src_w: u32,
    align_src_h: u32,
    align_crops: usize,
    bpe_prompts: usize,
    cosine_cpu_rows: usize,
    cosine_gpu_rows: usize,
    cosine_dim: usize,
    cosine_k: usize,
    graph_edge: usize,
    graph_ch: usize,
    graph_out: usize,
    clip_ctx: usize,
    clip_dim: usize,
    clip_heads: usize,
    clip_blocks: usize,
    clip_img_edge: u32,
    clip_gallery: usize,
    clip_queries: usize,
}

impl ProfileDims {
    const fn for_profile(profile: AiBenchProfile) -> Self {
        match profile {
            AiBenchProfile::Full => Self {
                st_tensors: 4,
                st_edge: 1024,
                align_src_w: 640,
                align_src_h: 480,
                align_crops: 100,
                bpe_prompts: 1_000,
                cosine_cpu_rows: 100_000,
                cosine_gpu_rows: 32_000,
                cosine_dim: 512,
                cosine_k: 10,
                graph_edge: 320,
                graph_ch: 32,
                graph_out: 512,
                clip_ctx: 77,
                clip_dim: 128,
                clip_heads: 4,
                clip_blocks: 2,
                clip_img_edge: 64,
                clip_gallery: 1_024,
                clip_queries: 8,
            },
            AiBenchProfile::Smoke => Self {
                st_tensors: 2,
                st_edge: 64,
                align_src_w: 256,
                align_src_h: 192,
                align_crops: 4,
                bpe_prompts: 32,
                cosine_cpu_rows: 1_024,
                cosine_gpu_rows: 512,
                cosine_dim: 64,
                cosine_k: 5,
                graph_edge: 32,
                graph_ch: 8,
                graph_out: 32,
                clip_ctx: 16,
                clip_dim: 32,
                clip_heads: 4,
                clip_blocks: 1,
                clip_img_edge: 16,
                clip_gallery: 64,
                clip_queries: 2,
            },
        }
    }
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
struct GpuCtx {
    raw: Arc<libimg::wgpu::WgpuBackend>,
    vision: libimg::ai::WgpuVisionBackend,
}

#[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
struct GpuCtx;

/// Execute the deterministic `libimg-ai` benchmark suite and verify all
/// CPU 0-ULP and CPU-vs-GPU (`<= 1e-4`) parity invariants.
pub fn run_ai_bench(opts: &AiBenchOptions) -> Result<AiBenchReport> {
    opts.validate()?;
    let dims = ProfileDims::for_profile(opts.profile);
    let budget = ResourceBudget::default();

    let (gpu, wgpu_adapter, wgpu_backend, wgpu_skipped_reason, caps) = init_gpu_and_caps(opts);
    let probed_provider = BackendSelector::probe(&caps).selected.to_string();

    let mut rows = Vec::new();
    bench_safetensors(opts, dims, &budget, &mut rows)?;
    bench_umeyama_align(opts, dims, &budget, &mut rows)?;
    bench_clip_bpe(opts, dims, &budget, &mut rows)?;
    bench_cosine_topk(opts, dims, &budget, gpu.as_ref(), &mut rows)?;
    bench_vision_graph(opts, dims, &budget, gpu.as_ref(), &mut rows)?;
    bench_clip_e2e(opts, dims, &budget, gpu.as_ref(), &mut rows)?;

    Ok(AiBenchReport {
        schema: String::from(AI_BENCH_SCHEMA),
        profile: opts.profile,
        seed: opts.seed,
        runs: opts.runs,
        warmup: opts.warmup,
        mt_threads: opts.mt_threads,
        simd_compiled: simd_compiled(),
        wgpu_compiled: wgpu_compiled(),
        probed_provider,
        wgpu_adapter,
        wgpu_backend,
        wgpu_skipped_reason,
        rows,
    })
}

/// Render an [`AiBenchReport`] in the requested [`AiBenchFormat`].
pub fn render_ai_bench(report: &AiBenchReport, format: AiBenchFormat) -> Result<String> {
    match format {
        AiBenchFormat::Json => Ok(serde_json::to_string_pretty(report)?),
        AiBenchFormat::Md => Ok(render_markdown(report)),
        AiBenchFormat::Both => {
            let mut out = render_markdown(report);
            out.push_str("\n\n");
            out.push_str(&serde_json::to_string_pretty(report)?);
            Ok(out)
        }
    }
}

fn render_markdown(report: &AiBenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "### libimg-ai benchmark (`profile={:?}`, `runs={}`, `warmup={}`, `mt={}`, `simd={}`, `wgpu={}`, `probed={}`)",
        report.profile,
        report.runs,
        report.warmup,
        report.mt_threads,
        report.simd_compiled,
        report.wgpu_compiled,
        report.probed_provider,
    );
    if let (Some(adapter), Some(backend)) = (&report.wgpu_adapter, &report.wgpu_backend) {
        let _ = writeln!(out, "wgpu adapter: `{adapter}` (`{backend}`)");
    } else if let Some(reason) = &report.wgpu_skipped_reason {
        let _ = writeln!(out, "wgpu skipped: {reason}");
    }
    out.push('\n');
    out.push_str(
        "| workload | variant | median ms | min ms | max ms | throughput | peak MiB | max_abs_diff | checksum |\n",
    );
    out.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |\n");
    for r in &report.rows {
        let peak = r.peak_live_bytes.map_or_else(
            || String::from("-"),
            |b| format!("{:.2}", b as f64 / (1024.0 * 1024.0)),
        );
        let diff = r
            .max_abs_diff
            .map_or_else(|| String::from("-"), |d| format!("{d:.3e}"));
        let _ = writeln!(
            out,
            "| `{}` | `{}` | {:.3} | {:.3} | {:.3} | {:.2} {} | {} | {} | `{:016x}` |",
            r.workload,
            r.variant,
            r.median_ms,
            r.min_ms,
            r.max_ms,
            r.throughput,
            r.throughput_unit,
            peak,
            diff,
            r.checksum_u64,
        );
    }
    if report
        .rows
        .iter()
        .any(|r| r.variant == "parse_header" || r.variant == "parse_decode_f32")
    {
        out.push_str(
            "\n_Note: `parse_header` measures zero-copy SafeTensors header validation only (`headers/s`, without reading tensor payload bytes); `parse_decode_f32` reports decoded output `f32` `MiB/s` (2× the packed wire size for `F16`/`BF16`)._\n",
        );
    }
    out.trim_end().to_string()
}

type GpuInit = (
    Option<GpuCtx>,
    Option<String>,
    Option<String>,
    Option<String>,
    libimg::TargetCapabilities,
);

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
fn init_gpu_and_caps(opts: &AiBenchOptions) -> GpuInit {
    let base_caps = libimg::TargetCapabilities::detect();
    if opts.skip_wgpu {
        return (
            None,
            None,
            None,
            Some(String::from("--skip-wgpu requested")),
            base_caps,
        );
    }
    match libimg::wgpu::WgpuBackend::new() {
        Ok(be) => {
            let raw = Arc::new(be);
            let info = raw.adapter_info().clone();
            let caps = base_caps.with_gpu(libimg::gpu_capabilities_from_adapter(&info));
            match libimg::ai::WgpuVisionBackend::from_backend_tuned(Arc::clone(&raw)) {
                Ok(vision) => (
                    Some(GpuCtx { raw, vision }),
                    Some(info.adapter),
                    Some(info.backend),
                    None,
                    caps,
                ),
                Err(err) => (
                    None,
                    None,
                    None,
                    Some(format!("WgpuVisionBackend init failed: {err}")),
                    caps,
                ),
            }
        }
        Err(err) => (
            None,
            None,
            None,
            Some(format!("no wgpu adapter available: {err}")),
            base_caps,
        ),
    }
}

#[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
fn init_gpu_and_caps(opts: &AiBenchOptions) -> GpuInit {
    let reason = if opts.skip_wgpu {
        "--skip-wgpu requested"
    } else {
        "feature 'wgpu' not compiled (or unsupported target)"
    };
    (
        None,
        None,
        None,
        Some(String::from(reason)),
        libimg::TargetCapabilities::detect(),
    )
}

struct RowMeta<'a> {
    workload: &'a str,
    variant: &'a str,
    units_per_iter: f64,
    unit: &'a str,
    peak_live_bytes: Option<u64>,
    max_abs_diff: Option<f32>,
    checksum_u64: u64,
}

fn make_row(meta: RowMeta<'_>, samples_ns: Vec<u64>) -> AiBenchRow {
    let mut sorted = samples_ns.clone();
    sorted.sort_unstable();
    let min_ns = sorted.first().copied().unwrap_or(0);
    let max_ns = sorted.last().copied().unwrap_or(0);
    let med_ns = median_sorted_u64(&sorted);
    let throughput = if med_ns > 0 {
        meta.units_per_iter / (med_ns as f64 * 1e-9)
    } else {
        0.0
    };
    AiBenchRow {
        workload: String::from(meta.workload),
        variant: String::from(meta.variant),
        samples_ns,
        min_ms: min_ns as f64 * 1e-6,
        median_ms: med_ns as f64 * 1e-6,
        max_ms: max_ns as f64 * 1e-6,
        throughput,
        throughput_unit: String::from(meta.unit),
        peak_live_bytes: meta.peak_live_bytes,
        max_abs_diff: meta.max_abs_diff,
        checksum_u64: meta.checksum_u64,
    }
}

fn time_runs<T, F>(warmup: usize, runs: usize, mut f: F) -> Result<(Vec<u64>, T)>
where
    F: FnMut() -> Result<T>,
{
    for _ in 0..warmup {
        let _ = black_box(f()?);
    }
    let mut samples = Vec::with_capacity(runs);
    let mut last = None;
    for _ in 0..runs {
        let t0 = Instant::now();
        let val = black_box(f()?);
        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        samples.push(ns.max(1));
        last = Some(val);
    }
    let Some(out) = last else {
        bail!("time_runs requires runs >= 1");
    };
    Ok((samples, out))
}

fn next_f32(rng: &mut SplitMix64, scale: f32) -> f32 {
    let u = (rng.next_u64() >> 40) as f32 * (1.0 / ((1u32 << 24) as f32));
    (u * 2.0 - 1.0) * scale
}

fn rand_tensor(dims: &[usize], rng: &mut SplitMix64, scale: f32) -> Result<AiTensor> {
    let shape = TensorShape::new(dims.to_vec())?;
    let data: Vec<f32> = (0..shape.numel()).map(|_| next_f32(rng, scale)).collect();
    Ok(AiTensor::from_vec(shape, data)?)
}

fn ones_tensor(len: usize) -> Result<AiTensor> {
    Ok(AiTensor::from_vec(
        TensorShape::new(vec![len])?,
        vec![1.0f32; len],
    )?)
}

fn fnv1a_init() -> u64 {
    0xcbf2_9ce4_8422_2325
}

fn fnv1a_u32(mut h: u64, v: u32) -> u64 {
    for b in v.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn fnv1a_f32_slice(slice: &[f32]) -> u64 {
    let mut h = fnv1a_init();
    for &v in slice {
        h = fnv1a_u32(h, v.to_bits());
    }
    h
}

fn fnv1a_matches(matches: &[CosineMatch]) -> u64 {
    let mut h = fnv1a_init();
    for m in matches {
        let idx = m.index as u64;
        h = fnv1a_u32(h, idx as u32);
        h = fnv1a_u32(h, (idx >> 32) as u32);
        h = fnv1a_u32(h, m.score.to_bits());
    }
    h
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        bail!("parity slice length mismatch: {} vs {}", a.len(), b.len());
    }
    let mut worst = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            bail!("non-finite parity sample at index {i}: {x} vs {y}");
        }
        worst = worst.max((x - y).abs());
    }
    Ok(worst)
}

fn bench_safetensors(
    opts: &AiBenchOptions,
    dims: ProfileDims,
    budget: &ResourceBudget,
    rows: &mut Vec<AiBenchRow>,
) -> Result<()> {
    let cases = [
        ("safetensors_f32", TensorDType::F32),
        ("safetensors_f16", TensorDType::F16),
        ("safetensors_bf16", TensorDType::BF16),
    ];
    if !cases.iter().any(|(w, _)| opts.matches_filter(w)) {
        return Ok(());
    }

    let mut rng = SplitMix64::new(opts.seed ^ 0x1111);
    let shape = TensorShape::new(vec![dims.st_edge, dims.st_edge])?;
    let elems = shape.numel();
    let src_vals: Vec<Vec<f32>> = (0..dims.st_tensors)
        .map(|_| (0..elems).map(|_| next_f32(&mut rng, 1.0)).collect())
        .collect();
    let names: Vec<String> = (0..dims.st_tensors).map(|i| format!("w{i}")).collect();

    for (workload, dtype) in cases {
        if !opts.matches_filter(workload) {
            continue;
        }
        let payloads: Vec<Vec<u8>> = src_vals
            .iter()
            .map(|vals| {
                let mut buf = Vec::with_capacity(vals.len() * dtype.byte_size());
                match dtype {
                    TensorDType::F32 => {
                        for &v in vals {
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    TensorDType::F16 => {
                        for &v in vals {
                            buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                        }
                    }
                    TensorDType::BF16 => {
                        for &v in vals {
                            buf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                        }
                    }
                    TensorDType::I8 | TensorDType::U8 => {}
                }
                buf
            })
            .collect();
        let entries: Vec<SafeTensorEntry<'_>> = names
            .iter()
            .zip(&payloads)
            .map(|(name, bytes)| SafeTensorEntry {
                name,
                dtype,
                shape: &shape,
                bytes,
            })
            .collect();
        let blob = serialize_safetensors(&entries, None, budget)?;

        let (parse_ns, parse_ck) = time_runs(opts.warmup, opts.runs, || {
            let sf = SafeTensorsFile::from_bytes(black_box(&blob), budget)?;
            Ok(fnv1a_u32(
                fnv1a_u32(fnv1a_init(), sf.len() as u32),
                sf.header_len() as u32,
            ))
        })?;
        // Zero-copy header-only parse does not scan tensor payload bytes, so
        // report `headers/s` rather than dividing the full blob size by elapsed time.
        rows.push(make_row(
            RowMeta {
                workload,
                variant: "parse_header",
                units_per_iter: 1.0,
                unit: "headers/s",
                peak_live_bytes: None,
                max_abs_diff: None,
                checksum_u64: parse_ck,
            },
            parse_ns,
        ));

        let (dec_ns, decoded) = time_runs(opts.warmup, opts.runs, || {
            let sf = SafeTensorsFile::from_bytes(black_box(&blob), budget)?;
            let mut out = Vec::with_capacity(sf.len());
            for view in sf.iter() {
                out.push(view.to_f32_tensor(budget)?);
            }
            Ok(out)
        })?;
        let mut ck = fnv1a_init();
        let mut total_f32_bytes = 0u64;
        for t in &decoded {
            total_f32_bytes = total_f32_bytes.saturating_add(t.byte_len());
            let s = t.as_slice();
            let stride = (s.len() / 256).max(1);
            for &v in s.iter().step_by(stride) {
                ck = fnv1a_u32(ck, v.to_bits());
            }
        }
        // Throughput counts decoded output `f32` bytes (2x wire size for F16/BF16).
        rows.push(make_row(
            RowMeta {
                workload,
                variant: "parse_decode_f32",
                units_per_iter: total_f32_bytes as f64 / (1024.0 * 1024.0),
                unit: "MiB/s (decoded f32)",
                peak_live_bytes: Some(total_f32_bytes),
                max_abs_diff: None,
                checksum_u64: ck,
            },
            dec_ns,
        ));
    }
    Ok(())
}

fn bench_umeyama_align(
    opts: &AiBenchOptions,
    dims: ProfileDims,
    budget: &ResourceBudget,
    rows: &mut Vec<AiBenchRow>,
) -> Result<()> {
    let workload = "umeyama_align_112x112";
    if !opts.matches_filter(workload) {
        return Ok(());
    }
    let mut rng = SplitMix64::new(opts.seed ^ 0x2222);
    let px_count = (dims.align_src_w as usize) * (dims.align_src_h as usize);
    let pixels: Vec<[f32; 4]> = (0..px_count)
        .map(|_| {
            [
                next_f32(&mut rng, 0.5) + 0.5,
                next_f32(&mut rng, 0.5) + 0.5,
                next_f32(&mut rng, 0.5) + 0.5,
                1.0,
            ]
        })
        .collect();
    let view = ImageViewF32::new(dims.align_src_w, dims.align_src_h, &pixels)?;
    let aligner = SimilarityAlign::arcface_112();
    let cx = dims.align_src_w as f32 * 0.5;
    let cy = dims.align_src_h as f32 * 0.5;
    let mut landmarks = Vec::with_capacity(dims.align_crops);
    for i in 0..dims.align_crops {
        let angle = ((i as f32) * 0.13).sin() * 0.35;
        let scale = 0.9 + ((i % 7) as f32) * 0.08;
        let (sa, ca) = angle.sin_cos();
        let mut pts = [[0.0f32; 2]; 5];
        for (p, [tx, ty]) in pts.iter_mut().zip(ARCFACE_112_TEMPLATE.as_array()) {
            let dx = (tx - 56.0) * scale;
            let dy = (ty - 56.0) * scale;
            *p = [cx + ca * dx - sa * dy, cy + sa * dx + ca * dy];
        }
        landmarks.push(FaceLandmarks5::from_array(pts));
    }

    let (samples, ck) = time_runs(opts.warmup, opts.runs, || {
        let mut h = fnv1a_init();
        for lm in &landmarks {
            let crop = aligner.warp_rgba_f32(&view, lm, budget)?;
            for px in crop.pixels.iter().step_by(257) {
                h = fnv1a_u32(h, px[0].to_bits());
                h = fnv1a_u32(h, px[1].to_bits());
                h = fnv1a_u32(h, px[2].to_bits());
            }
        }
        Ok(h)
    })?;
    rows.push(make_row(
        RowMeta {
            workload,
            variant: "cpu_1t",
            units_per_iter: dims.align_crops as f64,
            unit: "crops/s",
            peak_live_bytes: Some(112 * 112 * 16),
            max_abs_diff: None,
            checksum_u64: ck,
        },
        samples,
    ));
    Ok(())
}

fn build_synth_tokenizer(
    context_length: usize,
    budget: &ResourceBudget,
) -> Result<ClipBpeTokenizer> {
    const WORDS: [&str; 36] = [
        "the",
        "and",
        "with",
        "over",
        "under",
        "near",
        "from",
        "into",
        "photo",
        "of",
        "sunset",
        "sunrise",
        "mountain",
        "golden",
        "retriever",
        "portrait",
        "ocean",
        "forest",
        "camera",
        "street",
        "night",
        "morning",
        "light",
        "shadow",
        "bridge",
        "river",
        "autumn",
        "leaves",
        "winter",
        "snow",
        "city",
        "skyline",
        "coffee",
        "table",
        "'s",
        "'t",
    ];
    let mut seen = BTreeSet::new();
    let mut merges: Vec<(String, String)> = Vec::new();
    for word in WORDS {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() < 2 {
            continue;
        }
        let mut acc = chars[0].to_string();
        for (idx, &ch) in chars[1..].iter().enumerate() {
            let mut rhs = ch.to_string();
            if idx + 2 == chars.len() {
                rhs.push_str(CLIP_END_OF_WORD);
            }
            let pair = (acc.clone(), rhs.clone());
            if seen.insert(pair.clone()) {
                merges.push(pair);
            }
            acc.push_str(&rhs);
        }
    }
    let cfg = ClipTokenizerConfig::default().with_context_length(context_length);
    Ok(ClipBpeTokenizer::from_byte_level_merges(
        merges, cfg, budget,
    )?)
}

fn bench_clip_bpe(
    opts: &AiBenchOptions,
    dims: ProfileDims,
    budget: &ResourceBudget,
    rows: &mut Vec<AiBenchRow>,
) -> Result<()> {
    let workload = format!("clip_bpe_tokenize_{}", dims.bpe_prompts);
    if !opts.matches_filter(&workload) {
        return Ok(());
    }
    let tok = build_synth_tokenizer(77, budget)?;
    const TEMPLATES: [&str; 8] = [
        "A crisp photo of a golden retriever near the mountain river at sunset!",
        "Night street portrait with warm light and shadow, 35mm f/1.4, ISO 800.",
        "It's a quiet autumn morning; leaves drift over the old stone bridge.",
        "Winter snow on the city skyline — café table, espresso & camera 📷✨",
        "Don't miss the sunrise over the ocean and misty pine forest, 2026.",
        "   ",
        "A detailed panoramic photo of the golden mountain skyline over the river and forest with autumn leaves, winter snow, warm morning light, long shadow, street bridge, coffee table, and portrait camera repeated again and again past seventy seven tokens!",
        "Minimalist portrait of a traveler from Kyoto (京都) under soft lantern light.",
    ];
    let mut rng = SplitMix64::new(opts.seed ^ 0x3333);
    let prompts: Vec<String> = (0..dims.bpe_prompts)
        .map(|i| {
            let tpl = TEMPLATES[rng.next_usize_bound(TEMPLATES.len())];
            if tpl.trim().is_empty() {
                String::from(tpl)
            } else {
                format!("{tpl} #{i}")
            }
        })
        .collect();
    let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();

    let (samples, batch) = time_runs(opts.warmup, opts.runs, || {
        Ok(tok.encode_batch(black_box(&refs), budget)?)
    })?;
    let mut ck = fnv1a_init();
    for &id in &batch.input_ids {
        ck = fnv1a_u32(ck, id);
    }
    for &len in &batch.token_lengths {
        ck = fnv1a_u32(ck, len as u32);
    }
    rows.push(make_row(
        RowMeta {
            workload: &workload,
            variant: "cpu_1t",
            units_per_iter: dims.bpe_prompts as f64,
            unit: "prompts/s",
            peak_live_bytes: Some((batch.input_ids.len() * 4 + batch.attention_mask.len()) as u64),
            max_abs_diff: None,
            checksum_u64: ck,
        },
        samples,
    ));
    Ok(())
}

fn bench_cosine_topk(
    opts: &AiBenchOptions,
    dims: ProfileDims,
    budget: &ResourceBudget,
    gpu: Option<&GpuCtx>,
    rows: &mut Vec<AiBenchRow>,
) -> Result<()> {
    let cpu_wl = format!("cosine_topk_{}x{}", dims.cosine_cpu_rows, dims.cosine_dim);
    let gpu_wl = format!("cosine_topk_{}x{}", dims.cosine_gpu_rows, dims.cosine_dim);
    let want_cpu = opts.matches_filter(&cpu_wl);
    let want_gpu = opts.matches_filter(&gpu_wl);
    if !want_cpu && !want_gpu {
        return Ok(());
    }

    let dim = dims.cosine_dim;
    let max_rows = if want_cpu {
        dims.cosine_cpu_rows.max(dims.cosine_gpu_rows)
    } else {
        dims.cosine_gpu_rows
    };
    let mut rng = SplitMix64::new(opts.seed ^ 0x4444);
    let mut query: Vec<f32> = (0..dim).map(|_| next_f32(&mut rng, 1.0)).collect();
    l2_normalize_in_place(&mut query)?;
    let mut cands = vec![0.0f32; max_rows * dim];
    for row in cands.chunks_exact_mut(dim) {
        for v in row.iter_mut() {
            *v = next_f32(&mut rng, 1.0);
        }
        l2_normalize_in_place(row)?;
    }

    if want_cpu {
        let slice = &cands[..dims.cosine_cpu_rows * dim];
        let mut variants = vec![(String::from("cpu_safe_1t"), false, 1usize)];
        if simd_compiled() {
            variants.push((String::from("cpu_simd_1t"), true, 1));
            variants.push((
                format!("cpu_simd_{}t", opts.mt_threads),
                true,
                opts.mt_threads,
            ));
        } else {
            variants.push((
                format!("cpu_safe_{}t", opts.mt_threads),
                false,
                opts.mt_threads,
            ));
        }
        let mut ref_matches: Option<Vec<CosineMatch>> = None;
        for (label, simd, workers) in variants {
            let kopts = CosineTopKOptions {
                norm: VectorNorm::PreNormalized,
                simd,
                max_workers: Some(workers),
            };
            let (samples, got) = time_runs(opts.warmup, opts.runs, || {
                Ok(cosine_top_k_with_options(
                    black_box(&query),
                    black_box(slice),
                    dims.cosine_k,
                    kopts,
                )?)
            })?;
            let diff = match &ref_matches {
                None => {
                    ref_matches = Some(got.clone());
                    None
                }
                Some(expected) => {
                    if &got != expected {
                        bail!("{cpu_wl} {label} diverged from 0-ULP cpu_safe_1t reference");
                    }
                    Some(0.0)
                }
            };
            rows.push(make_row(
                RowMeta {
                    workload: &cpu_wl,
                    variant: &label,
                    units_per_iter: dims.cosine_cpu_rows as f64,
                    unit: "vecs/s",
                    peak_live_bytes: None,
                    max_abs_diff: diff,
                    checksum_u64: fnv1a_matches(&got),
                },
                samples,
            ));
        }
    }

    if want_gpu {
        let slice = &cands[..dims.cosine_gpu_rows * dim];
        let ref_label = if simd_compiled() {
            "cpu_simd_1t"
        } else {
            "cpu_safe_1t"
        };
        let ref_opts = CosineTopKOptions {
            norm: VectorNorm::PreNormalized,
            simd: simd_compiled(),
            max_workers: Some(1),
        };
        let (ref_ns, ref_top) = time_runs(opts.warmup, opts.runs, || {
            Ok(cosine_top_k_with_options(
                black_box(&query),
                black_box(slice),
                dims.cosine_k,
                ref_opts,
            )?)
        })?;
        rows.push(make_row(
            RowMeta {
                workload: &gpu_wl,
                variant: ref_label,
                units_per_iter: dims.cosine_gpu_rows as f64,
                unit: "vecs/s",
                peak_live_bytes: None,
                max_abs_diff: None,
                checksum_u64: fnv1a_matches(&ref_top),
            },
            ref_ns,
        ));

        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        if let Some(g) = gpu {
            run_cosine_wgpu(
                opts,
                dims,
                CosineWgpuInput {
                    workload: &gpu_wl,
                    query: &query,
                    cands: slice,
                    ref_top: &ref_top,
                },
                budget,
                g,
                rows,
            )?;
        }
        #[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
        let _ = (gpu, budget);
    }
    Ok(())
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
struct CosineWgpuInput<'a> {
    workload: &'a str,
    query: &'a [f32],
    cands: &'a [f32],
    ref_top: &'a [CosineMatch],
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
fn run_cosine_wgpu(
    opts: &AiBenchOptions,
    dims: ProfileDims,
    inp: CosineWgpuInput<'_>,
    budget: &ResourceBudget,
    gpu: &GpuCtx,
    rows: &mut Vec<AiBenchRow>,
) -> Result<()> {
    let needed_bytes = (inp.cands.len() as u64) * 4;
    let max_buf = gpu.vision.adapter_info().max_buffer_bytes;
    if max_buf > 0 && needed_bytes > max_buf {
        return Ok(());
    }

    let (e2e_ns, (e2e_top, e2e_st)) = time_runs(opts.warmup, opts.runs, || {
        Ok(gpu.vision.cosine_top_k(
            black_box(inp.query),
            black_box(inp.cands),
            dims.cosine_k,
            VectorNorm::PreNormalized,
            budget,
        )?)
    })?;
    let e2e_diff = topk_score_diff(&e2e_top, inp.ref_top)?;
    if e2e_diff > AI_BENCH_GPU_PARITY_TOL {
        bail!(
            "{} wgpu_e2e parity diff {e2e_diff:.3e} > {AI_BENCH_GPU_PARITY_TOL:.1e}",
            inp.workload
        );
    }
    rows.push(make_row(
        RowMeta {
            workload: inp.workload,
            variant: "wgpu_e2e",
            units_per_iter: dims.cosine_gpu_rows as f64,
            unit: "vecs/s",
            peak_live_bytes: Some(e2e_st.transfer.vram_peak_bytes),
            max_abs_diff: Some(e2e_diff),
            checksum_u64: fnv1a_matches(&e2e_top),
        },
        e2e_ns,
    ));

    let runner = gpu.vision.runner();
    let mat_buf = runner.upload_f32(inp.cands, budget)?;
    let reserved = mat_buf.allocated_bytes();
    let (res_ns, (res_top, res_st)) = time_runs(opts.warmup, opts.runs, || {
        let mut sess = runner.begin_session_with_reserved(budget, reserved)?;
        let q_slot = sess.upload_f32(black_box(inp.query))?;
        let out_slot = sess.dispatch(&libimg::wgpu::GpuTensorDispatch::CosineSimilarity {
            queries: q_slot.into(),
            matrix: (&mat_buf).into(),
            params: libimg::wgpu::GpuCosineParams {
                num_queries: 1,
                rows: dims.cosine_gpu_rows,
                dim: dims.cosine_dim,
                mode: libimg::wgpu::GpuCosineMode::PreNormalized,
            },
        })?;
        sess.release(q_slot)?;
        let (mut outs, st) = sess.finish_and_read(&[out_slot])?;
        let Some(scores) = outs.pop() else {
            bail!("wgpu cosine_similarity returned no output");
        };
        Ok((select_top_k(&scores, dims.cosine_k), st))
    })?;
    let res_diff = topk_score_diff(&res_top, inp.ref_top)?;
    if res_diff > AI_BENCH_GPU_PARITY_TOL {
        bail!(
            "{} wgpu_resident parity diff {res_diff:.3e} > {AI_BENCH_GPU_PARITY_TOL:.1e}",
            inp.workload
        );
    }
    rows.push(make_row(
        RowMeta {
            workload: inp.workload,
            variant: "wgpu_resident",
            units_per_iter: dims.cosine_gpu_rows as f64,
            unit: "vecs/s",
            peak_live_bytes: Some(res_st.transfer.vram_peak_bytes),
            max_abs_diff: Some(res_diff),
            checksum_u64: fnv1a_matches(&res_top),
        },
        res_ns,
    ));
    Ok(())
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
fn topk_score_diff(got: &[CosineMatch], expected: &[CosineMatch]) -> Result<f32> {
    if got.len() != expected.len() {
        bail!("top-k length mismatch: {} vs {}", got.len(), expected.len());
    }
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(expected.iter()) {
        worst = worst.max((a.score - b.score).abs());
    }
    Ok(worst)
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
fn select_top_k(scores: &[f32], k: usize) -> Vec<CosineMatch> {
    let mut best: Vec<CosineMatch> = Vec::with_capacity(k + 1);
    for (index, &score) in scores.iter().enumerate() {
        if !score.is_finite() {
            continue;
        }
        if best.len() == k
            && let Some(last) = best.last()
            && score <= last.score
        {
            continue;
        }
        let pos = best
            .iter()
            .position(|m| score > m.score || (score == m.score && index < m.index))
            .unwrap_or(best.len());
        best.insert(pos, CosineMatch { index, score });
        if best.len() > k {
            best.pop();
        }
    }
    best
}

fn bench_vision_graph(
    opts: &AiBenchOptions,
    dims: ProfileDims,
    budget: &ResourceBudget,
    gpu: Option<&GpuCtx>,
    rows: &mut Vec<AiBenchRow>,
) -> Result<()> {
    let workload = format!("graph_{}x{}_conv_dw_lin", dims.graph_edge, dims.graph_edge);
    if !opts.matches_filter(&workload) {
        return Ok(());
    }
    let ch = dims.graph_ch;
    let out_d = dims.graph_out;
    let mut rng = SplitMix64::new(opts.seed ^ 0x5555);
    let mut ws = WeightStore::new();
    ws.insert("c1_w", rand_tensor(&[ch, 3, 3, 3], &mut rng, 0.15)?)?;
    ws.insert("c1_b", rand_tensor(&[ch], &mut rng, 0.05)?)?;
    ws.insert("bn_s", rand_tensor(&[ch], &mut rng, 0.8)?)?;
    ws.insert("bn_b", rand_tensor(&[ch], &mut rng, 0.05)?)?;
    ws.insert("dw_w", rand_tensor(&[ch, 1, 3, 3], &mut rng, 0.15)?)?;
    ws.insert("pw_w", rand_tensor(&[ch, ch, 1, 1], &mut rng, 0.15)?)?;
    ws.insert("ln_w", rand_tensor(&[ch], &mut rng, 1.0)?)?;
    ws.insert("fc_w", rand_tensor(&[out_d, ch], &mut rng, 0.15)?)?;
    ws.insert("fc_b", rand_tensor(&[out_d], &mut rng, 0.05)?)?;

    let mut g = VisionGraph::new();
    let inp = g.add_input("image")?;
    let p3 = Conv2dParams {
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
    };
    let c1 = g.add_node(
        "c1",
        TensorOp::Conv2d {
            weight: String::from("c1_w"),
            bias: Some(String::from("c1_b")),
            params: p3,
        },
        vec![inp],
    )?;
    let bn = g.add_node(
        "bn",
        TensorOp::FoldedBatchNorm {
            scale: String::from("bn_s"),
            shift: String::from("bn_b"),
        },
        vec![c1],
    )?;
    let act = g.add_node("silu", TensorOp::SiLU, vec![bn])?;
    let dw = g.add_node(
        "dw",
        TensorOp::DepthwiseConv2d {
            weight: String::from("dw_w"),
            bias: None,
            params: p3,
        },
        vec![act],
    )?;
    let pw = g.add_node(
        "pw",
        TensorOp::Conv2d {
            weight: String::from("pw_w"),
            bias: None,
            params: Conv2dParams::default(),
        },
        vec![dw],
    )?;
    let res = g.add_node("add", TensorOp::Add, vec![act, pw])?;
    let pool = g.add_node(
        "pool",
        TensorOp::MaxPool2d {
            params: Pool2dParams {
                kernel: [2, 2],
                stride: [2, 2],
                padding: [0, 0],
            },
        },
        vec![res],
    )?;
    let gap = g.add_node(
        "gap",
        TensorOp::GlobalAvgPool { keepdims: false },
        vec![pool],
    )?;
    let ln = g.add_node(
        "ln",
        TensorOp::LayerNorm {
            weight: Some(String::from("ln_w")),
            bias: None,
            eps: 1e-5,
        },
        vec![gap],
    )?;
    let fc = g.add_node(
        "fc",
        TensorOp::Linear {
            weight: String::from("fc_w"),
            bias: Some(String::from("fc_b")),
        },
        vec![ln],
    )?;
    g.set_outputs(vec![fc])?;

    let x = rand_tensor(&[1, 3, dims.graph_edge, dims.graph_edge], &mut rng, 1.0)?;
    let prefix = if simd_compiled() {
        "cpu_simd"
    } else {
        "cpu_safe"
    };
    let mut cpu_ref: Vec<f32> = Vec::new();
    for workers in [1usize, opts.mt_threads] {
        let label = format!("{prefix}_{workers}t");
        let be = CpuVisionBackend::new_simd().with_max_workers(Some(workers))?;
        let (samples, (outs, st)) = time_runs(opts.warmup, opts.runs, || {
            Ok(be.execute(&g, &ws, core::slice::from_ref(black_box(&x)), budget)?)
        })?;
        let got = outs[0].as_slice();
        let diff = if cpu_ref.is_empty() {
            cpu_ref = got.to_vec();
            None
        } else {
            let d = max_abs_diff(got, &cpu_ref)?;
            if d != 0.0 {
                bail!("{workload} {label} diverged from 0-ULP 1T reference (diff={d:.3e})");
            }
            Some(0.0)
        };
        rows.push(make_row(
            RowMeta {
                workload: &workload,
                variant: &label,
                units_per_iter: 1.0,
                unit: "img/s",
                peak_live_bytes: Some(st.peak_live_bytes),
                max_abs_diff: diff,
                checksum_u64: fnv1a_f32_slice(got),
            },
            samples,
        ));
    }

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    if let Some(gctx) = gpu {
        let ws_arc = Arc::new(ws);
        let fresh = libimg::ai::WgpuVisionBackend::from_backend_tuned(Arc::clone(&gctx.raw))?;
        let t0 = Instant::now();
        let cache = fresh.upload_graph_weights(&g, Arc::clone(&ws_arc), budget)?;
        let (cold_outs, _, cold_st) =
            fresh.execute_cached(&g, &cache, core::slice::from_ref(&x), budget)?;
        let cold_ns = u64::try_from(t0.elapsed().as_nanos())
            .unwrap_or(u64::MAX)
            .max(1);
        let cold_diff = max_abs_diff(cold_outs[0].as_slice(), &cpu_ref)?;
        if cold_diff > AI_BENCH_GPU_PARITY_TOL {
            bail!(
                "{workload} wgpu_cold parity diff {cold_diff:.3e} > {AI_BENCH_GPU_PARITY_TOL:.1e}"
            );
        }
        rows.push(make_row(
            RowMeta {
                workload: &workload,
                variant: "wgpu_cold_compile_upload",
                units_per_iter: 1.0,
                unit: "img/s",
                peak_live_bytes: Some(cold_st.transfer.vram_peak_bytes),
                max_abs_diff: Some(cold_diff),
                checksum_u64: fnv1a_f32_slice(cold_outs[0].as_slice()),
            },
            vec![cold_ns],
        ));

        let (cached_ns, (c_outs, _, c_st)) = time_runs(opts.warmup, opts.runs, || {
            Ok(fresh.execute_cached(&g, &cache, core::slice::from_ref(black_box(&x)), budget)?)
        })?;
        let c_diff = max_abs_diff(c_outs[0].as_slice(), &cpu_ref)?;
        if c_diff > AI_BENCH_GPU_PARITY_TOL {
            bail!(
                "{workload} wgpu_steady_cached parity diff {c_diff:.3e} > {AI_BENCH_GPU_PARITY_TOL:.1e}"
            );
        }
        rows.push(make_row(
            RowMeta {
                workload: &workload,
                variant: "wgpu_steady_cached",
                units_per_iter: 1.0,
                unit: "img/s",
                peak_live_bytes: Some(c_st.transfer.vram_peak_bytes),
                max_abs_diff: Some(c_diff),
                checksum_u64: fnv1a_f32_slice(c_outs[0].as_slice()),
            },
            cached_ns,
        ));

        let (unc_ns, (u_outs, _, u_st)) = time_runs(opts.warmup, opts.runs, || {
            Ok(fresh.execute_with_stats(
                &g,
                &ws_arc,
                core::slice::from_ref(black_box(&x)),
                budget,
            )?)
        })?;
        let u_diff = max_abs_diff(u_outs[0].as_slice(), &cpu_ref)?;
        if u_diff > AI_BENCH_GPU_PARITY_TOL {
            bail!(
                "{workload} wgpu_steady_uncached parity diff {u_diff:.3e} > {AI_BENCH_GPU_PARITY_TOL:.1e}"
            );
        }
        rows.push(make_row(
            RowMeta {
                workload: &workload,
                variant: "wgpu_steady_uncached",
                units_per_iter: 1.0,
                unit: "img/s",
                peak_live_bytes: Some(u_st.transfer.vram_peak_bytes),
                max_abs_diff: Some(u_diff),
                checksum_u64: fnv1a_f32_slice(u_outs[0].as_slice()),
            },
            unc_ns,
        ));
    }
    #[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
    let _ = gpu;

    Ok(())
}

fn build_clip_text_graph(
    vocab_size: usize,
    dims: ProfileDims,
    rng: &mut SplitMix64,
) -> Result<(VisionGraph, WeightStore)> {
    let d = dims.clip_dim;
    let mlp = d * 2;
    let scale = 0.08f32;
    let mut ws = WeightStore::new();
    ws.insert("tok_emb", rand_tensor(&[vocab_size, d], rng, 0.2)?)?;
    ws.insert("pos_emb", rand_tensor(&[dims.clip_ctx, d], rng, 0.1)?)?;

    let mut g = VisionGraph::new();
    let ids = g.add_input("input_ids")?;
    let mut x = g.add_node(
        "embed",
        TensorOp::EmbeddingLookup {
            weight: String::from("tok_emb"),
            position_weight: Some(String::from("pos_emb")),
        },
        vec![ids],
    )?;

    for b in 0..dims.clip_blocks {
        let ln1_w = format!("b{b}.ln1.w");
        let ln1_b = format!("b{b}.ln1.b");
        let qw = format!("b{b}.q.w");
        let kw = format!("b{b}.k.w");
        let vw = format!("b{b}.v.w");
        let ow = format!("b{b}.o.w");
        let ln2_w = format!("b{b}.ln2.w");
        let fc1_w = format!("b{b}.fc1.w");
        let fc2_w = format!("b{b}.fc2.w");
        ws.insert(ln1_w.clone(), ones_tensor(d)?)?;
        ws.insert(ln1_b.clone(), rand_tensor(&[d], rng, 0.02)?)?;
        ws.insert(qw.clone(), rand_tensor(&[d, d], rng, scale)?)?;
        ws.insert(kw.clone(), rand_tensor(&[d, d], rng, scale)?)?;
        ws.insert(vw.clone(), rand_tensor(&[d, d], rng, scale)?)?;
        ws.insert(ow.clone(), rand_tensor(&[d, d], rng, scale)?)?;
        ws.insert(ln2_w.clone(), ones_tensor(d)?)?;
        ws.insert(fc1_w.clone(), rand_tensor(&[mlp, d], rng, scale)?)?;
        ws.insert(fc2_w.clone(), rand_tensor(&[d, mlp], rng, scale)?)?;

        let h1 = g.add_node(
            format!("b{b}.ln1"),
            TensorOp::LayerNorm {
                weight: Some(ln1_w),
                bias: Some(ln1_b),
                eps: 1e-5,
            },
            vec![x],
        )?;
        let q = g.add_node(
            format!("b{b}.q"),
            TensorOp::Linear {
                weight: qw,
                bias: None,
            },
            vec![h1],
        )?;
        let k = g.add_node(
            format!("b{b}.k"),
            TensorOp::Linear {
                weight: kw,
                bias: None,
            },
            vec![h1],
        )?;
        let v = g.add_node(
            format!("b{b}.v"),
            TensorOp::Linear {
                weight: vw,
                bias: None,
            },
            vec![h1],
        )?;
        let attn = g.add_node(
            format!("b{b}.sdpa"),
            TensorOp::ScaledDotProductAttention {
                num_heads: dims.clip_heads,
                causal: true,
                scale: None,
            },
            vec![q, k, v],
        )?;
        let ao = g.add_node(
            format!("b{b}.o"),
            TensorOp::Linear {
                weight: ow,
                bias: None,
            },
            vec![attn],
        )?;
        x = g.add_node(format!("b{b}.res1"), TensorOp::Add, vec![x, ao])?;

        let h2 = g.add_node(
            format!("b{b}.ln2"),
            TensorOp::LayerNorm {
                weight: Some(ln2_w),
                bias: None,
                eps: 1e-5,
            },
            vec![x],
        )?;
        let m1 = g.add_node(
            format!("b{b}.fc1"),
            TensorOp::Linear {
                weight: fc1_w,
                bias: None,
            },
            vec![h2],
        )?;
        let mg = g.add_node(format!("b{b}.gelu"), TensorOp::GELU, vec![m1])?;
        let m2 = g.add_node(
            format!("b{b}.fc2"),
            TensorOp::Linear {
                weight: fc2_w,
                bias: None,
            },
            vec![mg],
        )?;
        x = g.add_node(format!("b{b}.res2"), TensorOp::Add, vec![x, m2])?;
    }

    ws.insert("ln_f.w", ones_tensor(d)?)?;
    ws.insert("text_proj", rand_tensor(&[d, d], rng, 0.12)?)?;
    let ln_f = g.add_node(
        "ln_f",
        TensorOp::LayerNorm {
            weight: Some(String::from("ln_f.w")),
            bias: None,
            eps: 1e-5,
        },
        vec![x],
    )?;
    g.set_outputs(vec![ln_f])?;
    Ok((g, ws))
}

fn build_clip_image_graph(
    emb_dim: usize,
    rng: &mut SplitMix64,
) -> Result<(VisionGraph, WeightStore)> {
    let ch = 16usize;
    let mut ws = WeightStore::new();
    ws.insert("c.w", rand_tensor(&[ch, 3, 3, 3], rng, 0.15)?)?;
    ws.insert("ln.w", ones_tensor(ch)?)?;
    ws.insert("proj.w", rand_tensor(&[emb_dim, ch], rng, 0.15)?)?;

    let mut g = VisionGraph::new();
    let inp = g.add_input("image")?;
    let c = g.add_node(
        "conv",
        TensorOp::Conv2d {
            weight: String::from("c.w"),
            bias: None,
            params: Conv2dParams {
                stride: [2, 2],
                padding: [1, 1],
                dilation: [1, 1],
            },
        },
        vec![inp],
    )?;
    let a = g.add_node("silu", TensorOp::SiLU, vec![c])?;
    let gap = g.add_node("gap", TensorOp::GlobalAvgPool { keepdims: false }, vec![a])?;
    let ln = g.add_node(
        "ln",
        TensorOp::LayerNorm {
            weight: Some(String::from("ln.w")),
            bias: None,
            eps: 1e-5,
        },
        vec![gap],
    )?;
    let p = g.add_node(
        "proj",
        TensorOp::Linear {
            weight: String::from("proj.w"),
            bias: None,
        },
        vec![ln],
    )?;
    g.set_outputs(vec![p])?;
    Ok((g, ws))
}

struct ClipRunInputs<'a> {
    queries: &'a [&'a str],
    images: &'a [ImageInput<'a>],
    gallery: &'a [f32],
    k: usize,
    workers: usize,
}

fn run_clip_once<B: VisionModelBackend>(
    text_emb: &GraphTextEmbedder<B>,
    img_emb: &GraphImageEmbedder<B>,
    inp: &ClipRunInputs<'_>,
    budget: &ResourceBudget,
) -> Result<(Vec<f32>, u64)> {
    let t_vecs = text_emb.embed_texts(inp.queries, budget)?;
    let i_vecs = img_emb.embed_images(inp.images, budget)?;
    let kopts = CosineTopKOptions {
        norm: VectorNorm::PreNormalized,
        simd: simd_compiled(),
        max_workers: Some(inp.workers),
    };
    let mut flat = Vec::with_capacity((t_vecs.len() + i_vecs.len()) * text_emb.embedding_dim());
    let mut ck = fnv1a_init();
    for tv in &t_vecs {
        let hits = cosine_top_k_with_options(tv, inp.gallery, inp.k, kopts)?;
        for h in &hits {
            ck = fnv1a_u32(ck, h.index as u32);
            ck = fnv1a_u32(ck, h.score.to_bits());
        }
        flat.extend_from_slice(tv);
    }
    for iv in &i_vecs {
        flat.extend_from_slice(iv);
    }
    for &v in &flat {
        ck = fnv1a_u32(ck, v.to_bits());
    }
    Ok((flat, ck))
}

fn bench_clip_e2e(
    opts: &AiBenchOptions,
    dims: ProfileDims,
    budget: &ResourceBudget,
    gpu: Option<&GpuCtx>,
    rows: &mut Vec<AiBenchRow>,
) -> Result<()> {
    let workload = format!("clip_text_image_e2e_l{}_d{}", dims.clip_ctx, dims.clip_dim);
    if !opts.matches_filter(&workload) {
        return Ok(());
    }
    let mut rng = SplitMix64::new(opts.seed ^ 0x6666);
    let tok = build_synth_tokenizer(dims.clip_ctx, budget)?;
    let (tg, tws) = build_clip_text_graph(tok.vocab_size(), dims, &mut rng)?;
    let (ig, iws) = build_clip_image_graph(dims.clip_dim, &mut rng)?;
    let tcfg = TextEmbedderConfig {
        embedding_dim: dims.clip_dim,
        pooling: TextPooling::Eos,
        projection_weight: Some(String::from("text_proj")),
    };
    let pp = ImagePreprocess::center_crop(dims.clip_img_edge, dims.clip_img_edge);

    const ALL_QUERIES: [&str; 8] = [
        "a photo of a golden retriever at sunset",
        "snowy mountain skyline in winter morning light",
        "night street portrait with camera and shadow",
        "ocean sunrise over the old bridge",
        "autumn leaves in a quiet pine forest",
        "coffee table near the river café",
        "it's a bright city portrait 2026",
        "minimalist forest and mountain 📷",
    ];
    let queries = &ALL_QUERIES[..dims.clip_queries.min(ALL_QUERIES.len())];
    let img_px = (dims.clip_img_edge as usize) * (dims.clip_img_edge as usize);
    let img_bufs: Vec<Vec<[f32; 4]>> = (0..queries.len())
        .map(|_| {
            (0..img_px)
                .map(|_| {
                    [
                        next_f32(&mut rng, 0.5) + 0.5,
                        next_f32(&mut rng, 0.5) + 0.5,
                        next_f32(&mut rng, 0.5) + 0.5,
                        1.0,
                    ]
                })
                .collect()
        })
        .collect();
    let images: Vec<ImageInput<'_>> = img_bufs
        .iter()
        .map(|px| {
            Ok(ImageInput::from_rgba_f32(
                dims.clip_img_edge,
                dims.clip_img_edge,
                px,
                ColorEncoding::SrgbRgb,
            )?)
        })
        .collect::<Result<_>>()?;

    let mut gallery = vec![0.0f32; dims.clip_gallery * dims.clip_dim];
    for row in gallery.chunks_exact_mut(dims.clip_dim) {
        for v in row.iter_mut() {
            *v = next_f32(&mut rng, 1.0);
        }
        l2_normalize_in_place(row)?;
    }

    let prefix = if simd_compiled() {
        "cpu_simd"
    } else {
        "cpu_safe"
    };
    let mut cpu_ref: Vec<f32> = Vec::new();
    for workers in [1usize, opts.mt_threads] {
        let label = format!("{prefix}_{workers}t");
        let be = CpuVisionBackend::new_simd().with_max_workers(Some(workers))?;
        let te =
            GraphTextEmbedder::new(be, tg.clone(), tws.clone(), tok.clone(), tcfg.clone(), None)?;
        let ie = GraphImageEmbedder::new(be, ig.clone(), iws.clone(), pp, dims.clip_dim, None)?;
        let inp = ClipRunInputs {
            queries,
            images: &images,
            gallery: &gallery,
            k: 5,
            workers,
        };
        let (samples, (flat, ck)) = time_runs(opts.warmup, opts.runs, || {
            run_clip_once(&te, &ie, &inp, budget)
        })?;
        let diff = if cpu_ref.is_empty() {
            cpu_ref = flat;
            None
        } else {
            let d = max_abs_diff(&flat, &cpu_ref)?;
            if d != 0.0 {
                bail!("{workload} {label} diverged from 0-ULP 1T reference (diff={d:.3e})");
            }
            Some(0.0)
        };
        rows.push(make_row(
            RowMeta {
                workload: &workload,
                variant: &label,
                units_per_iter: queries.len() as f64,
                unit: "queries/s",
                peak_live_bytes: None,
                max_abs_diff: diff,
                checksum_u64: ck,
            },
            samples,
        ));
    }

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    if let Some(gctx) = gpu {
        let te = GraphTextEmbedder::new(gctx.vision.clone(), tg, tws, tok, tcfg, None)?;
        let ie = GraphImageEmbedder::new(gctx.vision.clone(), ig, iws, pp, dims.clip_dim, None)?;
        let inp = ClipRunInputs {
            queries,
            images: &images,
            gallery: &gallery,
            k: 5,
            workers: 1,
        };
        let (samples, (flat, ck)) = time_runs(opts.warmup, opts.runs, || {
            run_clip_once(&te, &ie, &inp, budget)
        })?;
        let diff = max_abs_diff(&flat, &cpu_ref)?;
        if diff > AI_BENCH_GPU_PARITY_TOL {
            bail!("{workload} wgpu parity diff {diff:.3e} > {AI_BENCH_GPU_PARITY_TOL:.1e}");
        }
        rows.push(make_row(
            RowMeta {
                workload: &workload,
                variant: "wgpu",
                units_per_iter: queries.len() as f64,
                unit: "queries/s",
                peak_live_bytes: None,
                max_abs_diff: Some(diff),
                checksum_u64: ck,
            },
            samples,
        ));
    }
    #[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
    let _ = gpu;

    Ok(())
}
