use super::WorkloadOutcome;
#[cfg(feature = "wgpu")]
use super::libimg_exec::build_bench_opchain;
#[cfg(feature = "wgpu")]
use super::to_libimg_budget;
#[cfg(feature = "wgpu")]
use crate::memory::{TrackedBuf, TrackedVec};
#[cfg(feature = "wgpu")]
use crate::oracles::OracleImage;
#[cfg(feature = "wgpu")]
use anyhow::Context;
use anyhow::{Result, bail};
#[cfg(feature = "wgpu")]
use libimg_bench_schema::GpuTimingMetrics;
use libimg_bench_schema::{BinarySpec, InputSpec, TestSpec};
#[cfg(feature = "wgpu")]
use std::hint::black_box;
#[cfg(feature = "wgpu")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "wgpu")]
use std::time::Instant;

#[cfg(feature = "wgpu")]
fn parse_wgpu_config(binary: &BinarySpec) -> Result<libimg::WgpuConfig> {
    let backends = match binary
        .runtime_tuning
        .get("wgpu_backend")
        .and_then(|v| v.as_str())
    {
        None | Some("auto" | "primary") => libimg::GpuBackendSelection::Primary,
        Some("vulkan") => libimg::GpuBackendSelection::Vulkan,
        Some("metal") => libimg::GpuBackendSelection::Metal,
        Some("dx12") => libimg::GpuBackendSelection::Dx12,
        Some("webgpu") => libimg::GpuBackendSelection::BrowserWebGpu,
        Some("none") => libimg::GpuBackendSelection::None,
        Some(other) => bail!(
            "unsupported runtime_tuning.wgpu_backend '{other}' (expected auto|primary|vulkan|metal|dx12|webgpu|none)"
        ),
    };
    let allow_fallback_adapter = binary
        .runtime_tuning
        .get("allow_fallback_adapter")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let enable_timestamp_query = binary
        .runtime_tuning
        .get("enable_timestamp_query")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let enable_mappable_primary_buffers = binary
        .runtime_tuning
        .get("enable_mappable_primary_buffers")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    Ok(libimg::WgpuConfig {
        backends,
        allow_fallback_adapter,
        enable_timestamp_query,
        enable_mappable_primary_buffers,
    })
}

#[cfg(feature = "wgpu")]
fn cached_wgpu_backend(
    config: libimg::WgpuConfig,
    apply_hal_tuning: bool,
) -> Result<Arc<libimg::WgpuBackend>> {
    use std::sync::OnceLock;
    type CachedWgpuSlot = Option<(libimg::WgpuConfig, bool, Arc<libimg::WgpuBackend>)>;
    static CACHE: OnceLock<Mutex<CachedWgpuSlot>> = OnceLock::new();
    let slot = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = slot.lock()
        && let Some((cached_cfg, cached_tuned, ref backend)) = *guard
        && cached_cfg == config
        && cached_tuned == apply_hal_tuning
    {
        return Ok(Arc::clone(backend));
    }
    // Fail loudly if no compatible WebGPU/Vulkan/Metal/DX12 adapter exists — never synthesize timings.
    let mut backend = libimg::WgpuBackend::with_config(config)
        .context("initializing wgpu compute backend (no synthetic fallback)")?;
    if apply_hal_tuning {
        let gpu_caps = libimg::gpu_capabilities_from_adapter(backend.adapter_info());
        let target = libimg::TargetCapabilities::detect().with_gpu(gpu_caps);
        let profile = libimg::TuningProfile::for_capabilities(&target);
        let tuning = libimg::gpu_tuning_from_profile(&profile, Some(&gpu_caps));
        backend = backend
            .with_gpu_tuning(tuning)
            .context("applying HAL TuningProfile to wgpu backend")?;
    }
    let fresh = Arc::new(backend);
    if let Ok(mut guard) = slot.lock() {
        *guard = Some((config, apply_hal_tuning, Arc::clone(&fresh)));
    }
    Ok(fresh)
}

#[cfg(feature = "wgpu")]
fn execute_libimg_wgpu_smartraw(
    wgpu_cfg: libimg::WgpuConfig,
    input_bytes: &[u8],
    input: &InputSpec,
    test: &TestSpec,
    lib_budget: &libimg::ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    for node in &test.operation.nodes {
        match node.op.as_str() {
            "decode" | "smartraw" | "sink_memory" => {}
            other => {
                bail!(
                    "libimg-wgpu smartraw does not support DAG node op '{other}' without CPU fallback"
                )
            }
        }
    }
    let asset = input
        .assets
        .first()
        .context("libimg-wgpu smartraw requires a primary input asset")?;
    if !super::raw::is_camera_raw_family(&asset.format_family) {
        bail!(
            "libimg-wgpu smartraw requires a camera RAW asset, got '{}'",
            asset.format_family
        );
    }
    let (mosaic, params) = super::raw::decode_raw_and_develop_params(
        input_bytes,
        &asset.format_family,
        test,
        None,
        cfg!(feature = "simd"),
        lib_budget,
    )
    .context("libimg-wgpu smartraw RAW decode failed")?;

    // Note: like `execute_libimg_wgpu` (`measure_three_number_timing`), outer wall-clock
    // `timing.median_ns` covers host RAW decode + normalization + both the pageable and
    // persistent `PinnedStagingRing` GPU runs; authoritative per-regime GPU latencies are
    // recorded in `timing.gpu`.
    let gpu = cached_wgpu_backend(wgpu_cfg, true)?;
    let pattern = mosaic.pattern()?;
    let xtrans = mosaic.xtrans_pattern();
    let graph = libimg::build_smartraw_gpu_graph(pattern, xtrans.as_ref(), &params)
        .context("building GPU-resident libimg-wgpu SmartRAW graph")?;
    let in_w = mosaic.width();
    let in_h = mosaic.height();
    let plan = gpu
        .plan_graph(
            in_w,
            in_h,
            libimg::GpuImageFormat::BayerF32,
            &graph,
            lib_budget,
        )
        .context("planning GPU-resident libimg-wgpu SmartRAW graph")?;
    let eff_budget = gpu.effective_budget(lib_budget);
    let norm = libimg::raw::normalize_mosaic_f32(&mosaic, &params, &eff_budget)
        .context("normalizing RAW mosaic for libimg-wgpu SmartRAW")?;
    drop(mosaic);

    let t_page = Instant::now();
    let page_out = gpu
        .run_graph_bayer_f32(in_w, in_h, &norm, &graph, &eff_budget)
        .context("executing pageable GPU-resident libimg-wgpu SmartRAW graph")?;
    black_box(page_out.pixels.as_slice());
    let pageable_ns = u64::try_from(t_page.elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .max(1);
    let page_tel = page_out.telemetry;
    drop(page_out.pixels);

    let up_bytes = u64::try_from(norm.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(core::mem::size_of::<f32>() as u64);
    let mut ring = libimg::PinnedStagingRing::for_tuning(
        &gpu,
        gpu.tuning(),
        up_bytes,
        plan.output_bytes,
        &eff_budget,
    )
    .context("allocating PinnedStagingRing for libimg-wgpu SmartRAW")?;
    let t_pin = Instant::now();
    let out = gpu
        .run_graph_bayer_f32_pinned(&mut ring, in_w, in_h, &norm, &graph, &eff_budget)
        .context("executing pinned GPU-resident libimg-wgpu SmartRAW graph")?;
    black_box(out.pixels.as_slice());
    let pinned_ns = u64::try_from(t_pin.elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .max(1);
    ring.destroy();
    drop(norm);

    let w = out.width;
    let h = out.height;
    let px = u64::from(w).saturating_mul(u64::from(h));
    let tel = out.telemetry;
    let tracked = TrackedVec::from_vec(out.pixels);
    black_box(tracked.as_slice());
    let dst_bytes = tracked.byte_len();
    let output_image = if produce_oracle_output {
        Some(OracleImage::from_f32(
            w,
            h,
            4,
            tracked.as_slice().as_flattened(),
        )?)
    } else {
        None
    };
    drop(tracked);

    let src_bytes = if input_bytes.is_empty() {
        asset.byte_len
    } else {
        u64::try_from(input_bytes.len()).unwrap_or(u64::MAX)
    };
    let kernel_ns = tel.t_gpu_ns.unwrap_or(tel.t_shader_ns).max(1);
    let gpu_timing = GpuTimingMetrics {
        t_cold_init_ns: gpu.cold_init_ns().max(1),
        t_kernel_pipelined_ns: kernel_ns,
        t_e2e_host_pageable_ns: pageable_ns,
        t_e2e_host_pinned_ns: pinned_ns,
        t_e2e_unified_shared_ns: page_tel.used_zero_copy.then_some(pageable_ns),
        t_chain_k_ns: Some(tel.t_shader_ns.max(1)),
    };
    let vram_peak_bytes = page_tel
        .transfer
        .vram_peak_bytes
        .max(tel.transfer.vram_peak_bytes);
    let gpu_leaked_bytes = page_tel
        .transfer
        .vram_live_bytes
        .saturating_add(tel.transfer.vram_live_bytes);

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: Some(gpu_timing),
        vram_peak_bytes: Some(vram_peak_bytes),
        h2d_bytes: Some(tel.transfer.h2d_bytes),
        d2h_bytes: Some(tel.transfer.d2h_bytes),
        gpu_leaked_bytes: Some(gpu_leaked_bytes),
        header_ingest_bytes: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

#[cfg(feature = "wgpu")]
pub(super) fn execute_libimg_wgpu(
    binary: &BinarySpec,
    input_bytes: &[u8],
    input: &InputSpec,
    test: &TestSpec,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let lib_budget = to_libimg_budget(&test.budget);
    let wgpu_cfg = parse_wgpu_config(binary)?;
    if super::raw::has_smartraw_op(test) {
        return execute_libimg_wgpu_smartraw(
            wgpu_cfg,
            input_bytes,
            input,
            test,
            &lib_budget,
            produce_oracle_output,
        );
    }
    let frame_lag = binary
        .runtime_tuning
        .get("frame_lag")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(libimg::DEFAULT_GPU_FRAME_LAG)
        .clamp(1, 64);

    let ctx = libimg::ImgContext::new(lib_budget.clone())?;
    let decoded = ctx
        .decode_bytes(input_bytes)
        .context("libimg-wgpu source decode failed")?;
    let w = decoded.spec.width;
    let h = decoded.spec.height;
    let channels: u32 = if !decoded.spec.format.is_planar && decoded.spec.frame_count == 1 {
        match (decoded.spec.format.sample_type, decoded.spec.format.layout) {
            (libimg::SampleType::U8, libimg::ChannelLayout::Rgb) => 3,
            (libimg::SampleType::U8, libimg::ChannelLayout::Rgba) => 4,
            (st, layout) => bail!(
                "libimg-wgpu benchmark requires packed U8 Rgb/Rgba input, got {st:?}/{layout:?}"
            ),
        }
    } else {
        bail!("libimg-wgpu benchmark requires single-frame interleaved U8 Rgb/Rgba input");
    };

    let mut kernel_stages = Vec::<libimg::GpuStage>::new();
    let mut chain_stages = Vec::<libimg::GpuStage>::new();
    for node in &test.operation.nodes {
        match node.op.as_str() {
            "decode" | "sink_memory" | "convert_f32" => {}
            "opchain" | "stream_opchain" => {
                let chain = build_bench_opchain();
                let compiled = chain.compile_with_budget(&lib_budget)?;
                kernel_stages.extend(libimg::lower_compiled_opchain(&compiled)?);
                chain_stages.extend(libimg::lower_opchain_unfused(&chain)?);
            }
            "blur" => {
                let sigma = node
                    .params
                    .get("sigma")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32;
                let blur = libimg::GpuStage::separable_gaussian(
                    sigma,
                    libimg::ops::spatial::BorderMode::Clamp,
                )?;
                kernel_stages.push(blur.clone());
                chain_stages.push(blur);
            }
            other => {
                bail!("libimg-wgpu does not support DAG node op '{other}' without CPU fallback")
            }
        }
    }
    if kernel_stages.is_empty() {
        bail!(
            "libimg-wgpu workload '{}' contains no GPU compute stage (expected opchain or blur)",
            test.test_id
        );
    }

    // Note: outer wall-clock `timing.median_ns` covers host decode + all sub-passes of
    // `measure_three_number_timing` (pipelined kernel, pageable E2E, pinned E2E, optional UMA,
    // and K-op chain); authoritative per-regime GPU latencies are recorded in `timing.gpu`.
    let gpu = cached_wgpu_backend(wgpu_cfg, false)?;
    let report = gpu
        .measure_three_number_timing(&libimg::GpuBenchmarkRequest {
            width: w,
            height: h,
            channels,
            src_u8: &decoded.data,
            kernel_stages: &kernel_stages,
            chain_stages: &chain_stages,
            frame_lag,
            budget: &lib_budget,
        })
        .context("executing libimg-wgpu 3-number timing & resident chain")?;
    drop(decoded);

    let tracked = TrackedBuf::from_vec(report.output_u8);
    black_box(tracked.as_slice());
    let px = u64::from(w).saturating_mul(u64::from(h));
    let src_bytes = if input_bytes.is_empty() {
        input.assets.first().map_or(0, |a| a.byte_len)
    } else {
        u64::try_from(input_bytes.len()).unwrap_or(u64::MAX)
    };
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        Some(OracleImage::from_u8(
            w,
            h,
            channels,
            tracked.as_slice().to_vec(),
        )?)
    } else {
        None
    };
    drop(tracked);

    let gpu_timing = GpuTimingMetrics {
        t_cold_init_ns: report.timing.t_cold_init_ns,
        t_kernel_pipelined_ns: report.timing.t_kernel_pipelined_ns,
        t_e2e_host_pageable_ns: report.timing.t_e2e_host_pageable_ns,
        t_e2e_host_pinned_ns: report.timing.t_e2e_host_pinned_ns,
        t_e2e_unified_shared_ns: report.timing.t_e2e_unified_shared_ns,
        t_chain_k_ns: report.timing.t_chain_k_ns,
    };

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: Some(gpu_timing),
        vram_peak_bytes: Some(report.transfer.vram_peak_bytes),
        h2d_bytes: Some(report.transfer.h2d_bytes),
        d2h_bytes: Some(report.transfer.d2h_bytes),
        gpu_leaked_bytes: Some(report.transfer.vram_live_bytes),
        header_ingest_bytes: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

#[cfg(not(feature = "wgpu"))]
pub(super) fn execute_libimg_wgpu(
    binary: &BinarySpec,
    _input_bytes: &[u8],
    _input: &InputSpec,
    _test: &TestSpec,
    _produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    bail!(
        "binary '{}' requires libimg-bench built with the 'wgpu' feature",
        binary.binary_id
    )
}
