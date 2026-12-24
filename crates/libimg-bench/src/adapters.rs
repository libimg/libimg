use crate::doctor::find_in_path;
use crate::memory::{
    ProcMemSnapshot, TrackedBuf, read_proc_self_mem, run_subprocess_with_memory_probe,
    tls_alloc_snapshot, tls_record_alloc, tls_record_free,
};
use crate::oracles::{BombGateResult, OracleImage, check_adversarial_budget};
use crate::procure::{validate_rel_path, validate_safe_id};
use crate::stats::{median_sorted_u64, percentile_sorted_u64, read_thread_cpu_time_ns};
use crate::wasm_runner::{
    BuiltWasmBundle, ChromeWasmBenchReq, WasmRunOutput, ensure_libimg_wasm_bundle,
    parse_wasm_profile, run_headless_chrome_wasm_bench, run_headless_chrome_wasm_bomb,
    run_wasmtime_bench, run_wasmtime_bomb,
};
use anyhow::{Context, Result, bail};
use image::imageops::FilterType;
use image::{DynamicImage, ImageReader};
use libimg_bench_schema::{
    AssetSpec, BinarySpec, DagNodeSpec, GpuTimingMetrics, InputSpec, MaskSpec, MultiRepMetrics,
    MultiRepRegime, MultiRepSpec, ResourceBudget, ServingTimingMetrics, SparseMaskMetrics,
    TestSpec, TransportProfile, WasmFeaturesProfile,
};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::hint::black_box;
use std::io::{BufReader, Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum AdapterKind {
    LibimgSafe,
    LibimgSimd,
    LibimgWgpu,
    LibimgRaw,
    LibimgAgent,
    DenseNoopTile,
    ImageRs,
    ZuneJpeg,
    ReferenceOracle,
    SubprocessCli {
        executable: PathBuf,
        template_args: Vec<String>,
        library_name: String,
    },
    Wasm {
        wasm_path: PathBuf,
        chrome_bundle: Option<BuiltWasmBundle>,
    },
}

#[derive(Debug, Clone)]
pub struct WorkloadOutcome {
    pub output_image: Option<OracleImage>,
    pub multi_rep: Option<MultiRepMetrics>,
    pub sparse_mask: Option<SparseMaskMetrics>,
    pub bomb_gate: Option<BombGateResult>,
    pub wasm_output: Option<WasmRunOutput>,
    pub subprocess_mem: Option<ProcMemSnapshot>,
    pub serving_timing: Option<ServingTimingMetrics>,
    pub gpu_timing: Option<GpuTimingMetrics>,
    pub vram_peak_bytes: Option<u64>,
    pub h2d_bytes: Option<u64>,
    pub d2h_bytes: Option<u64>,
    pub gpu_leaked_bytes: Option<u64>,
    pub header_ingest_bytes: Option<u64>,
    pub src_pixels: u64,
    pub dst_pixels: u64,
    pub src_bytes: u64,
    pub dst_bytes: u64,
    pub temp_disk_bytes: u64,
    pub fusion_speedup: Option<f64>,
    pub dram_amplification: Option<f64>,
}

pub fn resolve_adapter(binary: &BinarySpec, work_dir: &Path) -> Result<Option<AdapterKind>> {
    validate_safe_id(&binary.binary_id, "binary_id")?;

    if binary.binary_id == "libimg-bench-ref" || binary.library_name == "libimg-bench-ref" {
        return Ok(Some(AdapterKind::ReferenceOracle));
    }
    if binary.binary_id == "dense-noop-tile"
        || binary.library_name == "dense-noop-tile"
        || binary
            .runtime_tuning
            .get("mask_strategy")
            .and_then(|v| v.as_str())
            == Some("dense_branchless_noop")
    {
        return Ok(Some(AdapterKind::DenseNoopTile));
    }
    if binary.library_name == "image" || binary.binary_id.starts_with("image-rs") {
        return Ok(Some(AdapterKind::ImageRs));
    }
    if binary.library_name == "zune-jpeg" || binary.binary_id.starts_with("zune-jpeg") {
        return Ok(Some(AdapterKind::ZuneJpeg));
    }

    if binary.library_name == "libimg-raw" || binary.binary_id.starts_with("libimg-raw-cleanroom") {
        return Ok(Some(AdapterKind::LibimgRaw));
    }
    if binary.library_name == "libimg-agent" || binary.binary_id.starts_with("libimg-agent") {
        return Ok(Some(AdapterKind::LibimgAgent));
    }

    if binary.build.wasm_artifact.is_some() || binary.library_name == "libimg-wasm" {
        if let Some(p_val) = binary
            .runtime_tuning
            .get("wasm_path")
            .and_then(|v| v.as_str())
        {
            validate_rel_path(p_val, "runtime_tuning.wasm_path")?;
            let p = work_dir.join(p_val);
            if p.is_file() {
                return Ok(Some(AdapterKind::Wasm {
                    wasm_path: p,
                    chrome_bundle: None,
                }));
            }
        }
        let candidate = work_dir.join(format!("{}.wasm", binary.binary_id));
        if candidate.is_file() {
            return Ok(Some(AdapterKind::Wasm {
                wasm_path: candidate,
                chrome_bundle: None,
            }));
        }
        if binary.library_name == "libimg-wasm" && crate::wasm_runner::has_chrome_wasm_bundle_host()
        {
            let bundle = ensure_wasm_bundle_for_binary(binary, work_dir)?;
            return Ok(Some(AdapterKind::Wasm {
                wasm_path: bundle.wasm_path.clone(),
                chrome_bundle: Some(bundle),
            }));
        }
        return Ok(None);
    }

    if binary.binary_id.starts_with("libimg-wgpu")
        || binary.library_name == "libimg-wgpu"
        || (binary.library_name == "libimg"
            && matches!(
                binary
                    .runtime_tuning
                    .get("backend")
                    .and_then(|v| v.as_str()),
                Some("wgpu" | "gpu")
            ))
    {
        #[cfg(feature = "wgpu")]
        {
            return Ok(Some(AdapterKind::LibimgWgpu));
        }
        #[cfg(not(feature = "wgpu"))]
        {
            return Ok(None);
        }
    }

    if (binary.library_name == "libimg"
        && matches!(
            binary.unsafe_tier,
            libimg_bench_schema::UnsafeTier::ForbidUnsafe
        ))
        || binary.library_name == "libimg-safe"
        || binary.binary_id.starts_with("libimg-safe")
    {
        return Ok(Some(AdapterKind::LibimgSafe));
    }

    if binary.library_name == "libimg"
        && matches!(
            binary.unsafe_tier,
            libimg_bench_schema::UnsafeTier::IsolatedSimdAsm
        )
    {
        if libimg::CpuBackend::simd_compiled() {
            return Ok(Some(AdapterKind::LibimgSimd));
        }
        return Ok(None);
    }

    // Check explicit executable in runtime_tuning or infer from library_name
    let found = if let Some(explicit_exe) = binary
        .runtime_tuning
        .get("executable")
        .and_then(|v| v.as_str())
    {
        if explicit_exe.is_empty() || explicit_exe.starts_with('-') {
            bail!("runtime_tuning.executable '{explicit_exe}' must not be empty or start with '-'");
        }
        if explicit_exe.contains('/') || explicit_exe.contains('\\') {
            validate_rel_path(explicit_exe, "runtime_tuning.executable")?;
            let p = work_dir.join(explicit_exe);
            p.is_file().then_some(p)
        } else {
            validate_safe_id(explicit_exe, "runtime_tuning.executable")?;
            find_in_path(explicit_exe).or_else(|| {
                let local = work_dir.join(&binary.binary_id).join(explicit_exe);
                local.is_file().then_some(local)
            })
        }
    } else {
        let exe_name = match binary.library_name.as_str() {
            "ffmpeg" => "ffmpeg",
            "magick" | "imagemagick" => "magick",
            "vips" | "libvips" => "vips",
            "libjpeg-turbo" => "tjbench",
            "libjxl" => "djxl",
            "libheif" => "heif-dec",
            "dnglab" => "dnglab",
            other => other,
        };
        if let Some(p) = find_in_path(exe_name) {
            Some(p)
        } else {
            let local = work_dir.join(&binary.binary_id).join(exe_name);
            local.is_file().then_some(local)
        }
    };

    if let Some(executable) = found {
        return Ok(Some(AdapterKind::SubprocessCli {
            executable,
            template_args: binary.invocation_args.clone(),
            library_name: binary.library_name.clone(),
        }));
    }

    Ok(None)
}

fn ensure_wasm_bundle_for_binary(binary: &BinarySpec, work_dir: &Path) -> Result<BuiltWasmBundle> {
    let profile = if let Some(ref wa) = binary.build.wasm_artifact {
        wa.features_profile
    } else if let Some(raw_prof) = binary
        .runtime_tuning
        .get("wasm_features_profile")
        .and_then(|v| v.as_str())
    {
        parse_wasm_profile(raw_prof)?
    } else {
        WasmFeaturesProfile::WebDefault
    };
    let simd128 = !matches!(
        binary.fairness_tier,
        libimg_bench_schema::FairnessTier::WasmScalar
    );
    let shared_mem = binary
        .runtime_tuning
        .get("shared_array_buffer")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    ensure_libimg_wasm_bundle(profile, simd128, shared_mem, work_dir)
}

/// Populate `BinarySpec.build.wasm_artifact` with live measured raw/gzip/brotli bundle metrics
/// when resolving a `libimg-wasm` target.
pub fn enrich_wasm_binary_spec(binary: &mut BinarySpec, work_dir: &Path) -> Result<()> {
    if binary.library_name == "libimg-wasm" && crate::wasm_runner::has_chrome_wasm_bundle_host() {
        let bundle = ensure_wasm_bundle_for_binary(binary, work_dir)?;
        binary.build.wasm_artifact = Some(bundle.artifact_spec);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub struct WorkloadRequest<'a> {
    pub adapter: &'a AdapterKind,
    pub binary: &'a BinarySpec,
    pub input: &'a InputSpec,
    pub test: &'a TestSpec,
    pub asset_path: &'a Path,
    pub input_bytes: &'a [u8],
    pub threads: u32,
    pub worker_pool_m: u32,
    pub produce_oracle_output: bool,
}

pub fn execute_workload_once(req: WorkloadRequest<'_>) -> Result<WorkloadOutcome> {
    let WorkloadRequest {
        adapter,
        binary,
        input,
        test,
        asset_path,
        input_bytes,
        threads,
        worker_pool_m,
        produce_oracle_output,
    } = req;
    let asset = &input.assets[0];
    let src_pixels = u64::from(asset.width)
        .saturating_mul(u64::from(asset.height))
        .saturating_mul(u64::from(asset.frames));
    let src_bytes = if input_bytes.is_empty() && asset_path.is_file() {
        fs::metadata(asset_path)
            .map(|m| m.len())
            .unwrap_or(asset.byte_len)
    } else {
        u64::try_from(input_bytes.len()).unwrap_or(u64::MAX)
    };

    // Sparse mask inputs (`LIMBMASK` v1): supported by LibimgSafe, LibimgSimd, DenseNoopTile, and ReferenceOracle.
    if let Some(mask_spec) = &input.mask
        && asset.format_family == "mask"
    {
        if !matches!(
            adapter,
            AdapterKind::ReferenceOracle
                | AdapterKind::LibimgSafe
                | AdapterKind::LibimgSimd
                | AdapterKind::DenseNoopTile
        ) {
            bail!(
                "adapter '{}' does not support LIMBMASK inputs",
                binary.binary_id
            );
        }
        return execute_sparse_mask_workload(&req, mask_spec, (asset.width, asset.height));
    }

    // Adversarial bomb inputs (B1-B10): enforce ResourceBudget and verify zero crash/UB/leak.
    if input.bomb_class.is_some() {
        return execute_bomb_workload(
            adapter,
            binary,
            &asset.format_family,
            asset_path,
            input_bytes,
            &test.budget,
            threads,
        );
    }

    // Six-regime (R0-R5) multi-representation store & passive idle sync workloads (H4).
    if let Some(mr_spec) = &test.multi_rep {
        return match adapter {
            AdapterKind::LibimgSafe => {
                execute_libimg_multi_rep(input_bytes, mr_spec, &test.budget, produce_oracle_output)
            }
            AdapterKind::ReferenceOracle => {
                execute_reference_multi_rep(input_bytes, &test.budget, produce_oracle_output)
            }
            _ => bail!(
                "adapter '{}' does not support multi_rep workloads",
                binary.binary_id
            ),
        };
    }
    if test.operation.nodes.iter().any(|n| n.op == "multi_rep") {
        bail!("operation 'multi_rep' requires test.multi_rep to be set");
    }

    match adapter {
        AdapterKind::LibimgSafe | AdapterKind::DenseNoopTile => execute_libimg_with_simd(
            asset_path,
            input_bytes,
            input,
            test,
            threads,
            false,
            produce_oracle_output,
        ),
        AdapterKind::LibimgSimd => execute_libimg_with_simd(
            asset_path,
            input_bytes,
            input,
            test,
            threads,
            true,
            produce_oracle_output,
        ),
        AdapterKind::LibimgRaw => execute_libimg_raw(
            input_bytes,
            binary,
            asset,
            test,
            &test.budget,
            produce_oracle_output,
        ),
        AdapterKind::LibimgWgpu => {
            execute_libimg_wgpu(binary, input_bytes, input, test, produce_oracle_output)
        }
        AdapterKind::LibimgAgent => execute_libimg_agent(
            input_bytes,
            input,
            test,
            &test.budget,
            threads,
            worker_pool_m,
            produce_oracle_output,
        ),
        AdapterKind::ImageRs => execute_image_rs(
            asset_path,
            input_bytes,
            input,
            asset,
            test,
            &test.budget,
            produce_oracle_output,
        ),
        AdapterKind::ZuneJpeg => execute_zune_jpeg(
            input_bytes,
            &asset.format_family,
            test,
            &test.budget,
            produce_oracle_output,
        ),
        AdapterKind::ReferenceOracle => execute_reference_codec(
            asset_path,
            input_bytes,
            input,
            asset,
            test,
            &test.budget,
            produce_oracle_output,
        ),
        AdapterKind::SubprocessCli {
            executable,
            template_args,
            library_name,
        } => execute_subprocess_cli(SubprocessWorkloadReq {
            executable,
            template_args,
            library_name,
            env_overrides: &binary.env_overrides,
            asset_path,
            asset,
            src_pixels,
            src_bytes,
            threads,
            budget: &test.budget,
            produce_oracle_output,
        }),
        AdapterKind::Wasm {
            wasm_path,
            chrome_bundle,
        } => {
            let extra = vec![asset_path.to_string_lossy().to_string()];
            let simd128 = !matches!(
                binary.fairness_tier,
                libimg_bench_schema::FairnessTier::WasmScalar
            );
            let timeout = Duration::from_millis(test.budget.max_wall_ms.max(2_000));
            let (wasm_out, output_image) = if let Some(bundle) = chrome_bundle {
                let lib_budget = to_libimg_budget(&test.budget).clamped_for_wasm32();
                let budget_json = serde_json::to_string(&lib_budget)?;
                let format_hint = match asset.format_family.as_str() {
                    "png" | "jpeg" | "webp" | "gif" | "qoi" | "pnm" | "tiff" | "exr" | "dng"
                    | "bmp" | "tga" | "hdr" | "ico" | "avif" => Some(asset.format_family.as_str()),
                    _ => None,
                };
                if let Some((w, oracle_img, _ver)) =
                    run_headless_chrome_wasm_bench(ChromeWasmBenchReq {
                        bundle,
                        input_bytes,
                        expected_channels: asset.channels.max(1),
                        format_hint,
                        budget_json: Some(&budget_json),
                        warmup_iters: 1,
                        timed_runs: 1,
                        produce_oracle_output,
                        timeout,
                    })?
                {
                    (Some(w), oracle_img)
                } else {
                    (None, None)
                }
            } else if let Some(w) = run_wasmtime_bench(wasm_path, &extra, simd128, 1, 1, timeout)? {
                (Some(w), None)
            } else {
                (None, None)
            };
            let vm_hwm = wasm_out.as_ref().map_or(0, |w| w.vm_hwm_bytes);
            Ok(WorkloadOutcome {
                output_image,
                multi_rep: None,
                sparse_mask: None,
                bomb_gate: None,
                wasm_output: wasm_out,
                subprocess_mem: Some(ProcMemSnapshot {
                    vm_hwm_bytes: vm_hwm,
                    vm_rss_bytes: vm_hwm,
                    minor_page_faults: 0,
                    major_page_faults: 0,
                }),
                serving_timing: None,
                gpu_timing: None,
                vram_peak_bytes: None,
                h2d_bytes: None,
                d2h_bytes: None,
                gpu_leaked_bytes: None,
                header_ingest_bytes: None,
                src_pixels,
                dst_pixels: src_pixels,
                src_bytes,
                dst_bytes: src_pixels.saturating_mul(u64::from(asset.channels)),
                temp_disk_bytes: 0,
                fusion_speedup: None,
                dram_amplification: None,
            })
        }
    }
}

fn execute_bomb_workload(
    adapter: &AdapterKind,
    binary: &BinarySpec,
    format_family: &str,
    asset_path: &Path,
    input_bytes: &[u8],
    budget: &ResourceBudget,
    threads: u32,
) -> Result<WorkloadOutcome> {
    let gate = check_adversarial_budget(input_bytes, format_family, budget);
    let bytes_len = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);

    let mut bomb_gate = gate;
    let mut sub_mem = None;

    match adapter {
        AdapterKind::LibimgSafe
        | AdapterKind::LibimgSimd
        | AdapterKind::LibimgWgpu
        | AdapterKind::LibimgRaw
        | AdapterKind::LibimgAgent
        | AdapterKind::DenseNoopTile => {
            let mem_before = read_proc_self_mem();
            let tls_before = tls_alloc_snapshot();
            let t0 = Instant::now();
            let lib_budget = to_libimg_budget(budget);
            let mut probe_over_read: Option<u64> = None;
            let res: Result<(), anyhow::Error> = match adapter {
                AdapterKind::LibimgAgent => {
                    let ctx = agent_context_for_budget(&lib_budget)?;
                    match libimg_agent::probe_bytes(input_bytes, &ctx) {
                        Ok(probe) => {
                            if probe.bytes_read > 65_536 {
                                probe_over_read = Some(probe.bytes_read);
                            }
                            let dag = build_agent_dag_doc(&[]);
                            match libimg_agent::dry_run_bytes(&dag, Some(input_bytes), &ctx) {
                                Ok(plan) if !plan.verdict.is_pass() => Err(anyhow::anyhow!(
                                    "agent dry_run rejected bomb: {:?}",
                                    plan.verdict.first_error()
                                )),
                                Ok(_) => {
                                    let img_ctx = libimg::ImgContext::new(lib_budget.clone())?;
                                    img_ctx
                                        .decode_bytes(input_bytes)
                                        .map(|_| ())
                                        .map_err(Into::into)
                                }
                                Err(e) => Err(e.into()),
                            }
                        }
                        Err(e) => Err(e.into()),
                    }
                }
                AdapterKind::LibimgRaw if format_family == "dng" => {
                    libimg::raw::decode_dng(input_bytes, &lib_budget)
                        .map(|_| ())
                        .map_err(Into::into)
                }
                _ => libimg::check_container_preflight(input_bytes, &lib_budget)
                    .and_then(|_| {
                        let ctx = libimg::ImgContext::new(lib_budget.clone())?;
                        ctx.decode_bytes(input_bytes).map(|_| ())
                    })
                    .map_err(Into::into),
            };
            let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let tls_after = tls_alloc_snapshot();
            let mem_after = read_proc_self_mem();
            let alloc_delta = tls_after
                .total_alloc_bytes
                .saturating_sub(tls_before.total_alloc_bytes);
            let live_delta = tls_after.live_bytes.saturating_sub(tls_before.live_bytes);
            let peak = alloc_delta.max(u64::try_from(input_bytes.len().min(4096)).unwrap_or(4096));
            let wall_ok = elapsed_ns <= budget.max_wall_ms.saturating_mul(1_000_000);
            let mem_ok =
                peak <= budget.max_live_bytes && mem_after.vm_hwm_bytes <= budget.max_total_bytes;
            let _ = mem_before;
            let over_read_ok = probe_over_read.is_none();
            bomb_gate = BombGateResult {
                rejected: res.is_err() && over_read_ok,
                budget_honored: mem_ok && wall_ok && over_read_ok,
                crash_or_ub: false,
                leaked_bytes: live_delta,
                abort_latency_ns: elapsed_ns.max(1),
                abort_peak_bytes: peak.max(1),
                reason: if let Some(read_bytes) = probe_over_read {
                    format!("libimg-agent probe exceeded 64 KiB cap: {read_bytes} bytes")
                } else {
                    match res {
                        Ok(()) => "libimg unexpectedly accepted bomb input".to_string(),
                        Err(e) => format!("libimg rejected bomb: {e}"),
                    }
                },
            };
        }
        AdapterKind::ReferenceOracle => {
            // Reference parser enforces check_adversarial_budget directly in <100us / <64KiB.
        }
        AdapterKind::ImageRs => {
            let mem_before = read_proc_self_mem();
            let t0 = Instant::now();
            let mut limits = image::Limits::default();
            limits.max_alloc = Some(budget.max_live_bytes);
            let mut reader = ImageReader::new(Cursor::new(input_bytes))
                .with_guessed_format()
                .unwrap_or_else(|_| ImageReader::new(Cursor::new(input_bytes)));
            reader.limits(limits);
            // Attempt decode; safe rejection (Err) must honor budget with zero crash/leak.
            let res = reader.decode();
            let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let mem_after = read_proc_self_mem();
            let hwm_delta = mem_after
                .vm_hwm_bytes
                .saturating_sub(mem_before.vm_rss_bytes);
            let tls = tls_alloc_snapshot();
            let peak = tls.peak_live_bytes.max(hwm_delta);
            let wall_ok = elapsed_ns <= budget.max_wall_ms.saturating_mul(1_000_000);
            let mem_ok =
                peak <= budget.max_live_bytes && mem_after.vm_hwm_bytes <= budget.max_total_bytes;
            bomb_gate = BombGateResult {
                rejected: res.is_err(),
                budget_honored: mem_ok && wall_ok,
                crash_or_ub: false,
                leaked_bytes: tls.live_bytes,
                abort_latency_ns: elapsed_ns.max(1),
                abort_peak_bytes: peak.max(bomb_gate.abort_peak_bytes),
                reason: match res {
                    Ok(_) => "image-rs unexpectedly accepted bomb input".to_string(),
                    Err(e) => format!("image-rs rejected bomb: {e}"),
                },
            };
        }
        AdapterKind::ZuneJpeg => {
            let mem_before = read_proc_self_mem();
            let t0 = Instant::now();
            let max_dim = budget.max_live_bytes.min(65535) as usize;
            let opts = zune_core::options::DecoderOptions::default()
                .set_max_width(max_dim)
                .set_max_height(max_dim);
            let mut dec = zune_jpeg::JpegDecoder::new_with_options(
                zune_core::bytestream::ZCursor::new(input_bytes),
                opts,
            );
            let res = dec.decode_headers().and_then(|()| {
                if let Some(info) = dec.info() {
                    let est_bytes = u64::from(info.width)
                        .saturating_mul(u64::from(info.height))
                        .saturating_mul(u64::from(info.components.max(1)));
                    if est_bytes > budget.max_live_bytes {
                        return Err(zune_jpeg::errors::DecodeErrors::FormatStatic(
                            "decoded pixel buffer exceeds budget.max_live_bytes",
                        ));
                    }
                }
                dec.decode()
            });
            let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let mem_after = read_proc_self_mem();
            let hwm_delta = mem_after
                .vm_hwm_bytes
                .saturating_sub(mem_before.vm_rss_bytes);
            let tls = tls_alloc_snapshot();
            let peak = tls.peak_live_bytes.max(hwm_delta);
            let wall_ok = elapsed_ns <= budget.max_wall_ms.saturating_mul(1_000_000);
            let mem_ok =
                peak <= budget.max_live_bytes && mem_after.vm_hwm_bytes <= budget.max_total_bytes;
            bomb_gate = BombGateResult {
                rejected: res.is_err(),
                budget_honored: mem_ok && wall_ok,
                crash_or_ub: false,
                leaked_bytes: tls.live_bytes,
                abort_latency_ns: elapsed_ns.max(1),
                abort_peak_bytes: peak.max(bomb_gate.abort_peak_bytes),
                reason: match res {
                    Ok(_) => "zune-jpeg unexpectedly accepted bomb input".to_string(),
                    Err(e) => format!("zune-jpeg rejected bomb: {e:?}"),
                },
            };
        }
        AdapterKind::SubprocessCli {
            executable,
            template_args,
            library_name,
        } => {
            let tmp_out = tempfile::NamedTempFile::new()?;
            let args = build_subprocess_args(
                template_args,
                library_name,
                asset_path,
                tmp_out.path(),
                64,
                64,
                threads,
            )?;
            let envs = build_subprocess_env(&binary.env_overrides, library_name, threads);
            let timeout = Duration::from_millis(budget.max_wall_ms.max(200));
            let t0 = Instant::now();
            match run_subprocess_with_memory_probe(executable, &args, &envs, timeout) {
                Ok(sub) => {
                    let st = sub.status;
                    let crash = !st.success() && st.code().is_none();
                    let mem_ok = sub.mem.vm_hwm_bytes <= budget.max_total_bytes;
                    let wall_ok = sub.wall_ns <= budget.max_wall_ms.saturating_mul(1_000_000);
                    let abort_peak = sub.mem.vm_hwm_bytes.max(1);
                    sub_mem = Some(sub.mem);
                    bomb_gate = BombGateResult {
                        rejected: !st.success() && !crash,
                        budget_honored: mem_ok && wall_ok,
                        crash_or_ub: crash,
                        leaked_bytes: 0,
                        abort_latency_ns: sub.wall_ns.max(1),
                        abort_peak_bytes: abort_peak,
                        reason: format!("subprocess exit={st}"),
                    };
                }
                Err(e) => {
                    let elapsed = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    bomb_gate = BombGateResult {
                        rejected: false,
                        budget_honored: false,
                        crash_or_ub: false,
                        leaked_bytes: 0,
                        abort_latency_ns: elapsed.max(1),
                        abort_peak_bytes: budget.max_total_bytes,
                        reason: format!("subprocess timed out or failed to run cleanly: {e}"),
                    };
                }
            }
        }
        AdapterKind::Wasm {
            wasm_path,
            chrome_bundle,
        } => {
            let extra = vec![asset_path.to_string_lossy().to_string()];
            let simd128 = !matches!(
                binary.fairness_tier,
                libimg_bench_schema::FairnessTier::WasmScalar
            );
            let timeout = Duration::from_millis(budget.max_wall_ms.max(200));
            let t0 = Instant::now();
            if let Some(bundle) = chrome_bundle {
                let lib_budget = to_libimg_budget(budget).clamped_for_wasm32();
                let budget_json = serde_json::to_string(&lib_budget)?;
                if let Some(verdict) = run_headless_chrome_wasm_bomb(
                    bundle,
                    input_bytes,
                    Some(&budget_json),
                    timeout.max(Duration::from_millis(2_000)),
                )? {
                    let mem_ok = verdict.mem_delta_bytes <= budget.max_total_bytes;
                    let wall_ok = verdict.abort_ns <= budget.max_wall_ms.saturating_mul(1_000_000);
                    bomb_gate = BombGateResult {
                        rejected: verdict.rejected,
                        budget_honored: mem_ok && wall_ok,
                        crash_or_ub: verdict.trapped,
                        leaked_bytes: 0,
                        abort_latency_ns: verdict.abort_ns.max(1),
                        abort_peak_bytes: verdict.mem_delta_bytes.max(1),
                        reason: verdict.reason,
                    };
                } else {
                    bail!("headless Chrome executable not available for WASM bomb workload");
                }
            } else {
                match run_wasmtime_bomb(wasm_path, &extra, simd128, timeout) {
                    Ok(Some(sub)) => {
                        let st = sub.status;
                        let crash = !st.success() && st.code().is_none();
                        let mem_ok = sub.mem.vm_hwm_bytes <= budget.max_total_bytes;
                        let wall_ok = sub.wall_ns <= budget.max_wall_ms.saturating_mul(1_000_000);
                        let abort_peak = sub.mem.vm_hwm_bytes.max(1);
                        sub_mem = Some(sub.mem);
                        bomb_gate = BombGateResult {
                            rejected: !st.success() && !crash,
                            budget_honored: mem_ok && wall_ok,
                            crash_or_ub: crash,
                            leaked_bytes: 0,
                            abort_latency_ns: sub.wall_ns.max(1),
                            abort_peak_bytes: abort_peak,
                            reason: format!("wasmtime exit={st}"),
                        };
                    }
                    Ok(None) => {
                        bail!("wasmtime executable not found on PATH for bomb workload");
                    }
                    Err(e) => {
                        let elapsed = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        bomb_gate = BombGateResult {
                            rejected: false,
                            budget_honored: false,
                            crash_or_ub: false,
                            leaked_bytes: 0,
                            abort_latency_ns: elapsed.max(1),
                            abort_peak_bytes: budget.max_total_bytes,
                            reason: format!("wasmtime timed out or aborted: {e}"),
                        };
                    }
                }
            }
        }
    }

    Ok(WorkloadOutcome {
        output_image: None,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: Some(bomb_gate),
        wasm_output: None,
        subprocess_mem: sub_mem,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels: 1,
        dst_pixels: 1,
        src_bytes: bytes_len,
        dst_bytes: 0,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

pub(crate) fn to_libimg_budget(budget: &ResourceBudget) -> libimg::ResourceBudget {
    let mut out = libimg::ResourceBudget {
        max_live_bytes: budget.max_live_bytes.max(1),
        max_total_bytes: budget.max_total_bytes.max(budget.max_live_bytes.max(1)),
        // Match ReferenceOracle's 128-frame animated bomb gate default when max_frames is omitted.
        max_frames: budget.max_frames.unwrap_or(128).max(1),
        ..libimg::ResourceBudget::default()
    };
    if let Some(mb) = budget.max_bytes_read {
        out.max_bytes_read = mb.max(1);
    }
    if let Some(ms) = budget.max_scans {
        out.max_scans = ms.max(1);
    }
    if budget.max_wall_ms > 0 {
        out.max_wall_ms = budget.max_wall_ms;
    }
    out
}

/// Shared predicate gating zero-preload `T_stream` execution across `worker` and `adapters`.
pub fn supports_zero_preload_tstream(
    adapter: &AdapterKind,
    input: &InputSpec,
    test: &TestSpec,
) -> bool {
    matches!(adapter, AdapterKind::LibimgSafe | AdapterKind::LibimgSimd)
        && input.transport.profile == TransportProfile::TStream
        && input.bomb_class.is_none()
        && test.multi_rep.is_none()
        && input
            .assets
            .first()
            .is_some_and(|a| matches!(a.format_family.as_str(), "png" | "pnm" | "qoi" | "tiff"))
        && test.operation.nodes.iter().all(|n| {
            matches!(
                n.op.as_str(),
                "decode" | "opchain" | "stream_opchain" | "sink_memory"
            )
        })
}

fn build_mask_opchain() -> libimg::OpChain {
    libimg::OpChain::new()
        .push(libimg::Op::Exposure { ev: 0.25 })
        .push(libimg::Op::WhiteBalance {
            scales: [1.05, 1.0, 0.95],
        })
        .push(libimg::Op::Fma {
            mul: [1.02, 1.01, 0.99, 1.0],
            add: [0.01, 0.0, -0.01, 0.0],
        })
}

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
    Ok(libimg::WgpuConfig {
        backends,
        allow_fallback_adapter,
        enable_timestamp_query,
    })
}

#[cfg(feature = "wgpu")]
fn cached_wgpu_backend(config: libimg::WgpuConfig) -> Result<Arc<libimg::WgpuBackend>> {
    use std::sync::OnceLock;
    type CachedWgpuSlot = Option<(libimg::WgpuConfig, Arc<libimg::WgpuBackend>)>;
    static CACHE: OnceLock<Mutex<CachedWgpuSlot>> = OnceLock::new();
    let slot = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = slot.lock()
        && let Some((cached_cfg, ref backend)) = *guard
        && cached_cfg == config
    {
        return Ok(Arc::clone(backend));
    }
    // Fail loudly if no compatible WebGPU/Vulkan/Metal/DX12 adapter exists — never synthesize timings.
    let fresh = Arc::new(
        libimg::WgpuBackend::with_config(config)
            .context("initializing wgpu compute backend (no synthetic fallback)")?,
    );
    if let Ok(mut guard) = slot.lock() {
        *guard = Some((config, Arc::clone(&fresh)));
    }
    Ok(fresh)
}

#[cfg(feature = "wgpu")]
fn execute_libimg_wgpu(
    binary: &BinarySpec,
    input_bytes: &[u8],
    input: &InputSpec,
    test: &TestSpec,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let lib_budget = to_libimg_budget(&test.budget);
    let wgpu_cfg = parse_wgpu_config(binary)?;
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
    let gpu = cached_wgpu_backend(wgpu_cfg)?;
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
fn execute_libimg_wgpu(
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

fn build_bench_opchain() -> libimg::OpChain {
    libimg::OpChain::new()
        .push(libimg::Op::Exposure { ev: 0.25 })
        .push(libimg::Op::WhiteBalance {
            scales: [1.04, 1.0, 0.96],
        })
        .push(libimg::Op::ColorMatrix3x3 {
            matrix: [[1.02, -0.01, 0.0], [0.0, 1.01, -0.01], [-0.01, 0.0, 1.03]],
        })
        .push(libimg::Op::Fma {
            mul: [0.98, 0.99, 1.01, 1.0],
            add: [0.005, 0.0, -0.005, 0.0],
        })
        .push(libimg::Op::Add {
            value: [0.01, 0.01, 0.01, 0.0],
        })
        .push(libimg::Op::Mul {
            value: [0.95, 0.96, 0.97, 1.0],
        })
}

fn build_sample_binary_tile(
    topology: libimg_bench_schema::MaskTopology,
) -> libimg::ir::mask::BinaryTile {
    let mut rows = [0u64; 64];
    match topology {
        libimg_bench_schema::MaskTopology::T4 => {
            for (y, row) in rows.iter_mut().enumerate() {
                *row = if y % 2 == 0 {
                    0x5555_5555_5555_5555
                } else {
                    0xAAAA_AAAA_AAAA_AAAA
                };
            }
        }
        libimg_bench_schema::MaskTopology::T3 => {
            for (y, row) in rows.iter_mut().enumerate() {
                let shift = (y % 56) as u32;
                *row = 0xFFu64 << shift;
            }
        }
        _ => {
            for row in &mut rows[..32] {
                *row = 0xFFFF_FFFF_0000_0000;
            }
        }
    }
    libimg::ir::mask::BinaryTile { rows }
}

fn build_sample_alpha_tile() -> [u8; libimg::ir::mask::MASK_TILE_PIXELS] {
    let mut tile = [0u8; libimg::ir::mask::MASK_TILE_PIXELS];
    for (idx, v) in tile.iter_mut().enumerate() {
        *v = u8::try_from((idx % 253) + 1).unwrap_or(128);
    }
    tile
}

fn build_libimg_mask_from_limbmask(
    width: u32,
    height: u32,
    tiles_x: u32,
    tags: &[u8],
    topology: libimg_bench_schema::MaskTopology,
    budget: &libimg::ResourceBudget,
) -> Result<(libimg::Mask, u64, u64, u64, u64)> {
    let mut builder =
        libimg::MaskBuilder::new((width, height), libimg::AlphaPrecision::U8, budget)?;
    let bin_tile = build_sample_binary_tile(topology);
    let alpha_tile = build_sample_alpha_tile();
    let cols = usize::try_from(tiles_x.max(1)).unwrap_or(1);

    let mut empty = 0u64;
    let mut full = 0u64;
    let mut p_bin = 0u64;
    let mut p_alpha = 0u64;
    for (idx, &tag) in tags.iter().enumerate() {
        let tx = u32::try_from(idx % cols).unwrap_or(0);
        let ty = u32::try_from(idx / cols).unwrap_or(0);
        match tag {
            0 => empty += 1,
            1 => {
                full += 1;
                builder.set_full(tx, ty);
            }
            2 => {
                p_bin += 1;
                builder.set_binary(tx, ty, bin_tile)?;
            }
            _ => {
                p_alpha += 1;
                builder.set_alpha_u8(tx, ty, alpha_tile)?;
            }
        }
    }
    let mask = builder.build(budget)?;
    Ok((mask, empty, full, p_bin, p_alpha))
}

#[inline]
fn eval_tile_delta_checksum(tile_buf: &[[f32; 4]], vw: usize, vh: usize, orig: [f32; 4]) -> u64 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    for &px in &tile_buf[..vw * vh] {
        sum0 += (px[0] - orig[0]).abs();
        sum1 += (px[1] - orig[1]).abs();
        sum2 += (px[2] - orig[2]).abs();
    }
    ((sum0 + sum1 + sum2) * 16.0).round() as u64
}

fn eval_mask_tiles(
    mask: &libimg::Mask,
    compiled: &libimg::CompiledOpChain,
    sparse: bool,
    simd_enabled: bool,
    exec: Option<&libimg::RayonExecutor>,
) -> Result<(u64, u64)> {
    use libimg::hal::TileExecutor;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    const ORIG: [f32; 4] = [0.25, 0.5, 0.625, 1.0];
    let backend = if simd_enabled {
        libimg::CpuBackend::new_simd()
    } else {
        libimg::CpuBackend::new_safe()
    };
    let (cols, rows) = mask.grid_dims();

    let eval_sparse_row = |ty: u32, tile_buf: &mut [[f32; 4]]| -> Result<(u64, u64)> {
        let mut acc = 0u64;
        let mut px_eval = 0u64;
        for tx in 0..cols {
            if mask.tile_tag(tx, ty).is_empty() {
                continue;
            }
            let (vw, vh) = mask.tile_valid_dims(tx, ty);
            let vw_us = vw as usize;
            let vh_us = vh as usize;
            tile_buf[..vw_us * vh_us].fill(ORIG);
            let stats = backend.process_standalone_tile(tx, ty, mask, compiled, tile_buf, vw_us)?;
            px_eval = px_eval.saturating_add(stats.pixels_evaluated);
            acc = acc.wrapping_add(eval_tile_delta_checksum(tile_buf, vw_us, vh_us, ORIG));
        }
        Ok((acc, px_eval))
    };

    if sparse {
        if mask.is_empty() {
            return Ok((0, 0));
        }
        if let Some(rayon_exec) = exec {
            let total_acc = AtomicU64::new(0);
            let total_px = AtomicU64::new(0);
            let had_err = AtomicBool::new(false);
            rayon_exec.for_each_tile_row(rows, &|ty| {
                let mut tile_buf = vec![ORIG; libimg::ir::mask::MASK_TILE_PIXELS];
                match eval_sparse_row(ty, &mut tile_buf) {
                    Ok((a, p)) => {
                        total_acc.fetch_add(a, Ordering::Relaxed);
                        total_px.fetch_add(p, Ordering::Relaxed);
                    }
                    Err(_) => {
                        had_err.store(true, Ordering::Relaxed);
                    }
                }
            });
            if had_err.load(Ordering::Relaxed) {
                bail!("sparse tile execution failed");
            }
            return Ok((
                total_acc.load(Ordering::Relaxed),
                total_px.load(Ordering::Relaxed),
            ));
        }
        let mut tile_buf = vec![ORIG; libimg::ir::mask::MASK_TILE_PIXELS];
        let mut acc = 0u64;
        let mut px_eval = 0u64;
        for ty in 0..rows {
            let (a, p) = eval_sparse_row(ty, &mut tile_buf)?;
            acc = acc.wrapping_add(a);
            px_eval = px_eval.saturating_add(p);
        }
        return Ok((acc, px_eval));
    }

    // Dense tiling + branchless per-pixel no-op ablation (touches every tile including Empty).
    let eval_dense_row = |ty: u32, tile_buf: &mut [[f32; 4]]| -> (u64, u64) {
        let zero_alpha = [0.0f32; 64];
        let full_alpha = [1.0f32; 64];
        let mut dyn_alpha = [0.0f32; 64];
        let mut acc = 0u64;
        let mut px_eval = 0u64;
        for tx in 0..cols {
            let (vw, vh) = mask.tile_valid_dims(tx, ty);
            let vw_us = vw as usize;
            let vh_us = vh as usize;
            tile_buf[..vw_us * vh_us].fill(ORIG);
            let tag = mask.tile_tag(tx, ty);
            let x0 = tx * libimg::MASK_TILE_EDGE;
            let y0 = ty * libimg::MASK_TILE_EDGE;
            match tag.state() {
                libimg::TileState::Empty => {
                    for ly in 0..vh {
                        let off = (ly as usize) * vw_us;
                        backend.eval_opchain_span_masked_alpha(
                            compiled,
                            y0 + ly,
                            x0,
                            &mut tile_buf[off..off + vw_us],
                            &zero_alpha[..vw_us],
                        );
                    }
                }
                libimg::TileState::Full => {
                    for ly in 0..vh {
                        let off = (ly as usize) * vw_us;
                        backend.eval_opchain_span_masked_alpha(
                            compiled,
                            y0 + ly,
                            x0,
                            &mut tile_buf[off..off + vw_us],
                            &full_alpha[..vw_us],
                        );
                    }
                }
                libimg::TileState::PartialBinary => {
                    let btile = &mask.binary_slab()[tag.slab_index()];
                    for ly in 0..vh {
                        let bits = btile.rows[ly as usize];
                        for (lx, dst) in dyn_alpha.iter_mut().enumerate().take(vw_us) {
                            *dst = if ((bits >> lx) & 1) != 0 { 1.0 } else { 0.0 };
                        }
                        let off = (ly as usize) * vw_us;
                        backend.eval_opchain_span_masked_alpha(
                            compiled,
                            y0 + ly,
                            x0,
                            &mut tile_buf[off..off + vw_us],
                            &dyn_alpha[..vw_us],
                        );
                    }
                }
                libimg::TileState::PartialAlpha => {
                    let slab_idx = tag.slab_index();
                    match mask.alpha_slab() {
                        libimg::ir::mask::AlphaSlab::U8(tiles) => {
                            let atile = &tiles[slab_idx];
                            for ly in 0..vh {
                                let src_row = (ly as usize) * 64;
                                for lx in 0..vw_us {
                                    dyn_alpha[lx] = f32::from(atile[src_row + lx]) * (1.0 / 255.0);
                                }
                                let off = (ly as usize) * vw_us;
                                backend.eval_opchain_span_masked_alpha(
                                    compiled,
                                    y0 + ly,
                                    x0,
                                    &mut tile_buf[off..off + vw_us],
                                    &dyn_alpha[..vw_us],
                                );
                            }
                        }
                        libimg::ir::mask::AlphaSlab::U16(tiles) => {
                            let atile = &tiles[slab_idx];
                            for ly in 0..vh {
                                let src_row = (ly as usize) * 64;
                                for lx in 0..vw_us {
                                    dyn_alpha[lx] =
                                        f32::from(atile[src_row + lx]) * (1.0 / 65535.0);
                                }
                                let off = (ly as usize) * vw_us;
                                backend.eval_opchain_span_masked_alpha(
                                    compiled,
                                    y0 + ly,
                                    x0,
                                    &mut tile_buf[off..off + vw_us],
                                    &dyn_alpha[..vw_us],
                                );
                            }
                        }
                    }
                }
            }
            px_eval = px_eval.saturating_add(u64::from(vw) * u64::from(vh));
            acc = acc.wrapping_add(eval_tile_delta_checksum(tile_buf, vw_us, vh_us, ORIG));
        }
        (acc, px_eval)
    };

    if let Some(rayon_exec) = exec {
        let total_acc = AtomicU64::new(0);
        let total_px = AtomicU64::new(0);
        rayon_exec.for_each_tile_row(rows, &|ty| {
            let mut tile_buf = vec![ORIG; libimg::ir::mask::MASK_TILE_PIXELS];
            let (a, p) = eval_dense_row(ty, &mut tile_buf);
            total_acc.fetch_add(a, Ordering::Relaxed);
            total_px.fetch_add(p, Ordering::Relaxed);
        });
        return Ok((
            total_acc.load(Ordering::Relaxed),
            total_px.load(Ordering::Relaxed),
        ));
    }

    let mut tile_buf = vec![ORIG; libimg::ir::mask::MASK_TILE_PIXELS];
    let mut acc = 0u64;
    let mut px_eval = 0u64;
    for ty in 0..rows {
        let (a, p) = eval_dense_row(ty, &mut tile_buf);
        acc = acc.wrapping_add(a);
        px_eval = px_eval.saturating_add(p);
    }
    Ok((acc, px_eval))
}

fn execute_sparse_mask_workload(
    req: &WorkloadRequest<'_>,
    mask_spec: &MaskSpec,
    dims: (u32, u32),
) -> Result<WorkloadOutcome> {
    let adapter = req.adapter;
    let bytes = req.input_bytes;
    let (width, height) = dims;
    let budget = &req.test.budget;
    let threads = req.threads;
    let produce_oracle_output = req.produce_oracle_output;
    if bytes.len() < 44 || &bytes[..8] != b"LIMBMASK" {
        bail!("invalid LIMBMASK v1 header");
    }
    let tiles_x = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let tiles_y = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let total_tiles = (tiles_x as usize).saturating_mul(tiles_y as usize);
    let tag_end = 44usize.saturating_add(total_tiles);
    if bytes.len() < tag_end {
        bail!("truncated LIMBMASK tile table");
    }

    let tags = &bytes[44..tag_end];
    let lib_budget = to_libimg_budget(budget);
    let t_build = Instant::now();
    let (mask, empty, full, p_bin, p_alpha) = build_libimg_mask_from_limbmask(
        width,
        height,
        tiles_x,
        tags,
        mask_spec.topology,
        &lib_budget,
    )?;
    let mask_build_ns = u64::try_from(t_build.elapsed().as_nanos())
        .unwrap_or(1)
        .max(1);
    let compiled = build_mask_opchain().compile_with_budget(&lib_budget)?;
    let use_sparse = !matches!(adapter, AdapterKind::DenseNoopTile);
    let rayon_exec = if threads > 1 {
        Some(libimg::RayonExecutor::new(threads as usize)?)
    } else {
        None
    };

    let use_simd = matches!(adapter, AdapterKind::LibimgSimd);
    let t_exec = Instant::now();
    let (acc, _px_eval) =
        eval_mask_tiles(&mask, &compiled, use_sparse, use_simd, rayon_exec.as_ref())?;
    black_box(acc);
    let exec_ns = u64::try_from(t_exec.elapsed().as_nanos())
        .unwrap_or(1)
        .max(1);
    let total_ns = mask_build_ns.saturating_add(exec_ns);

    let (speedup_vs_dense, overhead_at_full) = if produce_oracle_output
        && matches!(adapter, AdapterKind::LibimgSafe | AdapterKind::LibimgSimd)
    {
        let rounds = if threads > 1 { 3usize } else { 1usize };
        let mut sp_samples = Vec::with_capacity(rounds);
        let mut dn_samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let ts = Instant::now();
            let (a_s, _) = eval_mask_tiles(&mask, &compiled, true, use_simd, rayon_exec.as_ref())?;
            black_box(a_s);
            sp_samples.push(u64::try_from(ts.elapsed().as_nanos()).unwrap_or(1).max(1));

            let td = Instant::now();
            let (a_d, _) = eval_mask_tiles(&mask, &compiled, false, use_simd, rayon_exec.as_ref())?;
            black_box(a_d);
            dn_samples.push(u64::try_from(td.elapsed().as_nanos()).unwrap_or(1).max(1));
        }
        sp_samples.sort_unstable();
        dn_samples.sort_unstable();
        let sp_tot = mask_build_ns.saturating_add(sp_samples[rounds / 2]);
        let dn_tot = mask_build_ns.saturating_add(dn_samples[rounds / 2]);
        let ovh = if (mask_spec.alpha - 1.0).abs() < 1e-6 {
            Some((sp_tot as f64) / (dn_tot as f64))
        } else {
            None
        };
        (Some((dn_tot as f64) / (sp_tot as f64)), ovh)
    } else {
        (None, None)
    };

    let tt = total_tiles.max(1) as f64;
    let frame_px = u64::from(width).saturating_mul(u64::from(height)).max(1);
    let active_px = ((frame_px as f64) * mask_spec.alpha.clamp(0.0, 1.0)).max(1.0);
    let active_mp_s = (active_px / 1e6) / ((total_ns as f64) / 1e9);

    let mask_bytes = u64::try_from(mask.memory_bytes()).unwrap_or(u64::MAX);
    let tracked = TrackedBuf::from_vec(vec![
        0u8;
        usize::try_from(mask_bytes.min(64 * 1024 * 1024))
            .unwrap_or(0)
    ]);
    black_box(tracked.as_slice());

    let sparse_mask = SparseMaskMetrics {
        alpha: mask_spec.alpha,
        topology: mask_spec.topology,
        halo_radius_px: mask_spec.halo_radius_px,
        mask_build_ns,
        mask_bytes,
        mask_bytes_per_frame_px: (mask_bytes as f64) / (frame_px as f64),
        speedup_vs_dense,
        overhead_at_full,
        active_mp_s,
        tiles_empty_frac: (empty as f64) / tt,
        tiles_full_frac: (full as f64) / tt,
        tiles_partial_bin_frac: (p_bin as f64) / tt,
        tiles_partial_alpha_frac: (p_alpha as f64) / tt,
        halo_dilated_frac: ((full + p_bin + p_alpha) as f64) / tt,
    };

    let mut summary = Vec::with_capacity(8);
    summary.extend_from_slice(&acc.to_le_bytes());
    let ref_img = OracleImage::from_u8(8, 1, 1, summary)?;
    Ok(WorkloadOutcome {
        output_image: Some(ref_img),
        multi_rep: None,
        sparse_mask: Some(sparse_mask),
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels: frame_px,
        dst_pixels: frame_px,
        src_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
        dst_bytes: u64::try_from(total_tiles).unwrap_or(0),
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

/// Applies the canonical 6-op `build_bench_opchain()` over an `image::Rgba32FImage`
/// in idiomatic `image-rs` unfused per-stage form (in-place, zero extra allocations).
fn apply_image_rs_bench_opchain(buf: &mut image::Rgba32FImage) {
    let gain_ev = 2.0_f32.powf(0.25);
    for px in buf.pixels_mut() {
        px.0[0] *= gain_ev;
        px.0[1] *= gain_ev;
        px.0[2] *= gain_ev;
    }
    for px in buf.pixels_mut() {
        px.0[0] *= 1.04;
        px.0[1] *= 1.0;
        px.0[2] *= 0.96;
    }
    let m = [
        [1.02_f32, -0.01, 0.0],
        [0.0, 1.01, -0.01],
        [-0.01, 0.0, 1.03],
    ];
    for px in buf.pixels_mut() {
        let [r, g, b, a] = px.0;
        px.0 = [
            m[0][0] * r + m[0][1] * g + m[0][2] * b,
            m[1][0] * r + m[1][1] * g + m[1][2] * b,
            m[2][0] * r + m[2][1] * g + m[2][2] * b,
            a,
        ];
    }
    let fma_mul = [0.98_f32, 0.99, 1.01, 1.0];
    let fma_add = [0.005_f32, 0.0, -0.005, 0.0];
    for px in buf.pixels_mut() {
        for c in 0..4 {
            px.0[c] = px.0[c].mul_add(fma_mul[c], fma_add[c]);
        }
    }
    let add_v = [0.01_f32, 0.01, 0.01, 0.0];
    for px in buf.pixels_mut() {
        for (p, &a) in px.0.iter_mut().zip(add_v.iter()) {
            *p += a;
        }
    }
    let mul_v = [0.95_f32, 0.96, 0.97, 1.0];
    for px in buf.pixels_mut() {
        for (p, &m) in px.0.iter_mut().zip(mul_v.iter()) {
            *p *= m;
        }
    }
}

fn apply_pipeline_ops(mut img: DynamicImage, ops: &[DagNodeSpec]) -> DynamicImage {
    for node in ops {
        match node.op.as_str() {
            "decode" | "sink_memory" => {}
            "convert_f32" => {
                let f32_buf = img.to_rgba32f();
                black_box(f32_buf.as_raw().len());
                img = DynamicImage::ImageRgba32F(f32_buf);
            }
            "opchain" | "stream_opchain" => {
                let mut f32_buf = match img {
                    DynamicImage::ImageRgba32F(b) => b,
                    other => other.to_rgba32f(),
                };
                apply_image_rs_bench_opchain(&mut f32_buf);
                img = DynamicImage::ImageRgba32F(f32_buf);
            }
            "crop" => {
                let x = node.params.get("x").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let y = node.params.get("y").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let w = node
                    .params
                    .get("w")
                    .or_else(|| node.params.get("width"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(u64::from(img.width())) as u32;
                let h = node
                    .params
                    .get("h")
                    .or_else(|| node.params.get("height"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(u64::from(img.height())) as u32;
                let cw = w.min(img.width().saturating_sub(x)).max(1);
                let ch = h.min(img.height().saturating_sub(y)).max(1);
                img = img.crop_imm(
                    x.min(img.width().saturating_sub(1)),
                    y.min(img.height().saturating_sub(1)),
                    cw,
                    ch,
                );
            }
            "resize" => {
                let nw = node
                    .params
                    .get("dst_w")
                    .or_else(|| node.params.get("width"))
                    .and_then(|v| v.as_u64())
                    .map(|v| (v as u32).max(1))
                    .unwrap_or_else(|| {
                        let sx = node
                            .params
                            .get("scale_x")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(1.0);
                        ((img.width() as f64) * sx).round().max(1.0) as u32
                    });
                let nh = node
                    .params
                    .get("dst_h")
                    .or_else(|| node.params.get("height"))
                    .and_then(|v| v.as_u64())
                    .map(|v| (v as u32).max(1))
                    .unwrap_or_else(|| {
                        let sy = node
                            .params
                            .get("scale_y")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(1.0);
                        ((img.height() as f64) * sy).round().max(1.0) as u32
                    });
                let filter = match node.params.get("kernel").and_then(|v| v.as_str()) {
                    Some("nearest") => FilterType::Nearest,
                    Some("lanczos3") => FilterType::Lanczos3,
                    Some("catmull_rom") => FilterType::CatmullRom,
                    _ => FilterType::Triangle,
                };
                img = img.resize_exact(nw, nh, filter);
            }
            "blur" => {
                let sigma = node
                    .params
                    .get("sigma")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32;
                img = img.blur(sigma);
            }
            _ => {}
        }
    }
    img
}

fn execute_image_rs(
    asset_path: &Path,
    input_bytes: &[u8],
    input: &InputSpec,
    asset: &AssetSpec,
    test: &TestSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    if asset.format_family == "raw" {
        bail!("image-rs adapter does not support raw planar/bayer inputs");
    }
    if asset.format_family == "avif" {
        bail!("image-rs adapter does not enable a pure-Rust AVIF decoder");
    }

    let mut limits = image::Limits::default();
    limits.max_alloc = Some(budget.max_live_bytes);

    let (decoded, effective_src_bytes) =
        if input.transport.profile == TransportProfile::TStream && input_bytes.is_empty() {
            let meta_len = fs::metadata(asset_path)
                .with_context(|| format!("stating asset {}", asset_path.display()))?
                .len();
            let file = fs::File::open(asset_path).with_context(|| {
                format!("opening asset {} for image-rs stream", asset_path.display())
            })?;
            let chunk =
                usize::try_from(input.transport.chunk_bytes.unwrap_or(65_536)).unwrap_or(65_536);
            let mut reader = image::ImageReader::new(BufReader::with_capacity(chunk, file))
                .with_guessed_format()
                .context("guessing image format for image-rs stream")?;
            if reader.format().is_none() && asset.format_family == "tga" {
                reader.set_format(image::ImageFormat::Tga);
            }
            reader.limits(limits);
            (
                reader.decode().context("image-rs stream decode failed")?,
                meta_len,
            )
        } else {
            let mut reader = image::ImageReader::new(Cursor::new(input_bytes))
                .with_guessed_format()
                .context("guessing image format for image-rs")?;
            if reader.format().is_none() && asset.format_family == "tga" {
                reader.set_format(image::ImageFormat::Tga);
            }
            reader.limits(limits);
            (
                reader.decode().context("image-rs decode failed")?,
                u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
            )
        };
    let src_pixels = u64::from(decoded.width()).saturating_mul(u64::from(decoded.height()));
    let had_alpha = decoded.color().has_alpha();
    let has_post_ops = test.operation.nodes.iter().any(|n| {
        matches!(
            n.op.as_str(),
            "crop" | "resize" | "blur" | "opchain" | "stream_opchain" | "convert_f32"
        )
    });

    if matches!(asset.format_family.as_str(), "exr" | "hdr") {
        let img = if has_post_ops {
            apply_pipeline_ops(decoded, &test.operation.nodes)
        } else {
            decoded
        };
        let w = img.width();
        let h = img.height();
        let force_rgba = test
            .operation
            .nodes
            .iter()
            .any(|n| matches!(n.op.as_str(), "opchain" | "stream_opchain" | "convert_f32"));
        let (channels, f32_samples) = if had_alpha || force_rgba {
            (4u32, img.to_rgba32f().into_raw())
        } else {
            (3u32, img.to_rgb32f().into_raw())
        };
        let mut raw_bytes = Vec::with_capacity(f32_samples.len().saturating_mul(4));
        for &v in &f32_samples {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let tracked = TrackedBuf::from_vec(raw_bytes);
        black_box(tracked.as_slice());
        let dst_pixels = u64::from(w).saturating_mul(u64::from(h));
        let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
        let output_image = if produce_oracle_output {
            Some(OracleImage::from_f32(w, h, channels, &f32_samples)?)
        } else {
            None
        };
        return Ok(WorkloadOutcome {
            output_image,
            multi_rep: None,
            sparse_mask: None,
            bomb_gate: None,
            wasm_output: None,
            subprocess_mem: None,
            serving_timing: None,
            gpu_timing: None,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
            gpu_leaked_bytes: None,
            header_ingest_bytes: None,
            src_pixels,
            dst_pixels,
            src_bytes: effective_src_bytes,
            dst_bytes,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }

    let img = if test.math_contract.working_precision == "f32"
        && test.operation.nodes.iter().any(|n| n.op == "blur")
    {
        apply_pipeline_ops(
            DynamicImage::ImageRgba32F(decoded.to_rgba32f()),
            &test.operation.nodes,
        )
    } else {
        apply_pipeline_ops(decoded, &test.operation.nodes)
    };

    let w = img.width();
    let h = img.height();
    let (channels, raw) = if had_alpha {
        (4u32, img.to_rgba8().into_raw())
    } else {
        (3u32, img.to_rgb8().into_raw())
    };
    let tracked = TrackedBuf::from_vec(raw);
    black_box(tracked.as_slice());

    let dst_pixels = u64::from(w).saturating_mul(u64::from(h));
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

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels,
        dst_pixels,
        src_bytes: effective_src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

struct NonSeekableChunkReader<R> {
    inner: R,
    chunk_bytes: usize,
}

impl<R: Read> Read for NonSeekableChunkReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let cap = buf.len().min(self.chunk_bytes.max(1));
        self.inner.read(&mut buf[..cap])
    }
}

enum StreamBenchSink {
    Counting {
        dst_bytes: u64,
    },
    Oracle {
        spec: Option<libimg::ImageSpec>,
        raw_bytes: Vec<u8>,
    },
}

impl libimg::StreamSink for StreamBenchSink {
    fn begin(
        &mut self,
        output_spec: &libimg::ImageSpec,
        _budget: &libimg::ResourceBudget,
    ) -> libimg::ImgResult<()> {
        if let Self::Oracle { spec, raw_bytes } = self {
            *spec = Some(output_spec.clone());
            let total = output_spec
                .row_bytes()?
                .saturating_mul(output_spec.height as usize);
            raw_bytes.clear();
            raw_bytes.reserve(total);
        }
        Ok(())
    }

    fn write_row(&mut self, _y: u32, row: &[u8]) -> libimg::ImgResult<()> {
        match self {
            Self::Counting { dst_bytes } => {
                black_box(row);
                *dst_bytes = dst_bytes.saturating_add(row.len() as u64);
            }
            Self::Oracle { raw_bytes, .. } => {
                raw_bytes.extend_from_slice(row);
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> libimg::ImgResult<()> {
        Ok(())
    }
}

fn execute_libimg_stream(
    asset_path: &Path,
    input_bytes: &[u8],
    input: &InputSpec,
    test: &TestSpec,
    lib_budget: &libimg::ResourceBudget,
    simd_enabled: bool,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let mut pipeline =
        libimg::StreamPipeline::new(lib_budget.clone())?.with_simd_enabled(simd_enabled);
    if test
        .operation
        .nodes
        .iter()
        .any(|n| n.op == "opchain" || n.op == "stream_opchain")
    {
        pipeline = pipeline.with_opchain(build_bench_opchain());
    }
    let chunk = usize::try_from(input.transport.chunk_bytes.unwrap_or(65_536)).unwrap_or(65_536);
    let mut sink = if produce_oracle_output {
        StreamBenchSink::Oracle {
            spec: None,
            raw_bytes: Vec::new(),
        }
    } else {
        StreamBenchSink::Counting { dst_bytes: 0 }
    };
    let report = if input_bytes.is_empty() {
        let file = fs::File::open(asset_path)
            .with_context(|| format!("opening streaming asset {}", asset_path.display()))?;
        let buf = BufReader::with_capacity(chunk, file);
        if input.assets[0].format_family == "tiff" {
            pipeline.execute_seekable(buf, &mut sink)?
        } else {
            let reader = NonSeekableChunkReader {
                inner: buf,
                chunk_bytes: chunk,
            };
            pipeline.execute_reader(reader, &mut sink)?
        }
    } else if input.assets[0].format_family == "tiff" {
        pipeline.execute_seekable(Cursor::new(input_bytes), &mut sink)?
    } else {
        let reader = NonSeekableChunkReader {
            inner: Cursor::new(input_bytes),
            chunk_bytes: chunk,
        };
        pipeline.execute_reader(reader, &mut sink)?
    };

    let src_pixels =
        u64::from(report.input_spec.width).saturating_mul(u64::from(report.input_spec.height));
    let dst_pixels =
        u64::from(report.output_spec.width).saturating_mul(u64::from(report.output_spec.height));
    let (dst_bytes, output_image) = match sink {
        StreamBenchSink::Counting { dst_bytes } => (dst_bytes, None),
        StreamBenchSink::Oracle { spec, raw_bytes } => {
            let out_spec = spec.unwrap_or_else(|| report.output_spec.clone());
            let decoded = libimg::DecodedImage::new(
                out_spec,
                libimg::DecodeCapabilities::default(),
                raw_bytes,
            )?;
            let outcome = finalize_decoded_libimg_outcome(
                decoded,
                src_pixels,
                report.bytes_read,
                matches!(input.assets[0].format_family.as_str(), "exr" | "hdr"),
                true,
                None,
                None,
            )?;
            return Ok(WorkloadOutcome {
                temp_disk_bytes: report.temp_disk_bytes,
                ..outcome
            });
        }
    };

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: Some(report.bytes_read.min(65_536)),
        src_pixels,
        dst_pixels,
        src_bytes: report.bytes_read,
        dst_bytes,
        temp_disk_bytes: report.temp_disk_bytes,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

/// Default dirty-tile fraction for `R4`/`R5` when `MultiRepSpec::dirty_frac` is omitted.
pub const DEFAULT_MULTI_REP_DIRTY_FRAC: f64 = 0.01;
const DEFAULT_MULTI_REP_IDLE_GAP_MS: u64 = 500;
const DEFAULT_MULTI_REP_QUIET_WINDOW_MS: u64 = 50;
const MULTI_REP_DIRTY_XOR_MASK: u8 = 0x5A;
const MULTI_REP_R5_PROBE_ROUNDS: usize = 16;
const MULTI_REP_R5_PROBE_BUDGET_US: u64 = 5_000_000;
const MULTI_REP_R3_K_OPS: usize = 2;
const MULTI_REP_R3_TIMING_REPS: usize = 3;
// Fixed-point Q8 per-channel curve (alpha channel 3 is identity).
// Max product + bias is 255 * 256 + 0 = 65_280 <= u16::MAX, so `>> 8` always fits in `u8`.
const MR_CURVE_MUL: [u16; 4] = [243, 250, 238, 256];
const MR_CURVE_ADD: [u16; 4] = [512, 256, 768, 0];

#[inline]
fn apply_mr_curve_u8(v: u8, ch: usize) -> u8 {
    let idx = ch & 3;
    ((u16::from(v) * MR_CURVE_MUL[idx] + MR_CURVE_ADD[idx]) >> 8) as u8
}

#[inline]
fn safe_ratio(num: f64, den: f64) -> f64 {
    if !num.is_finite() || !den.is_finite() || den <= 0.0 {
        return 0.0;
    }
    let r = num / den;
    if r.is_finite() { r } else { 0.0 }
}

#[inline]
fn duration_ns_u64(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

#[inline]
fn saturating_delta_i64(a: u64, b: u64) -> i64 {
    let diff = i128::from(a) - i128::from(b);
    diff.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// Smallest `K >= 1` satisfying `t_conv + K * t_op_opt < K * t_op_src`
/// (`specs/benchmarks.md` §2.2), or `None` when `L_opt` is not faster than `L_src`.
fn compute_breakeven_k_star(t_conv_ns: u64, t_op_opt_ns: u64, t_op_src_ns: u64) -> Option<u32> {
    if t_op_opt_ns >= t_op_src_ns {
        return None;
    }
    let delta = u128::from(t_op_src_ns - t_op_opt_ns);
    let k = (u128::from(t_conv_ns) / delta).saturating_add(1);
    u32::try_from(k).ok()
}

struct MultiRepTile {
    coord: libimg::TileCoord,
    rect: (u32, u32, u32, u32),
    interleaved: libimg::TileData,
    byte_len: u64,
    pyr_byte_len: u64,
}

struct MultiRepSource {
    spec: libimg::ImageSpec,
    channels: usize,
    canonical_bytes: u64,
    max_tile_bytes: u64,
    max_pyr_tile_bytes: u64,
    tiles: Vec<MultiRepTile>,
}

impl MultiRepSource {
    fn from_decoded(decoded: libimg::DecodedImage) -> Result<Self> {
        let w = decoded.spec.width;
        let h = decoded.spec.height;
        if decoded.spec.format.is_planar {
            bail!("multi_rep requires an interleaved decoded image");
        }
        let (mut spec, raw) = match (decoded.spec.format.sample_type, decoded.spec.format.layout) {
            (libimg::SampleType::U8, libimg::ChannelLayout::Rgb | libimg::ChannelLayout::Rgba) => {
                (decoded.spec, decoded.data)
            }
            _ => {
                let dyn_img = decoded_image_to_dynamic(&decoded)?;
                let (layout, bytes) = if dyn_img.color().has_alpha() {
                    (libimg::ChannelLayout::Rgba, dyn_img.to_rgba8().into_raw())
                } else {
                    (libimg::ChannelLayout::Rgb, dyn_img.to_rgb8().into_raw())
                };
                let fmt = libimg::PixelFormat::new(
                    layout,
                    libimg::SampleType::U8,
                    libimg::BitDepth::B8,
                    false,
                )?;
                (libimg::ImageSpec::new(w, h, fmt)?, bytes)
            }
        };
        let grid = libimg::TileGridSpec::default();
        spec.tile_grid = Some(grid);
        let ch_u16 = spec.format.channel_count();
        let channels = usize::from(ch_u16);
        let canonical_bytes = spec.buffer_bytes_u64()?;
        let (cols, rows) = grid.grid_dims(w, h)?;
        let total_tiles = usize::try_from(grid.tile_count(w, h)?)
            .context("multi_rep tile count exceeds usize")?;
        let img_stride = (w as usize)
            .checked_mul(channels)
            .context("multi_rep row stride overflow")?;

        let mut tiles = Vec::with_capacity(total_tiles);
        let mut max_tile_bytes = 0u64;
        let mut max_pyr_tile_bytes = 0u64;
        for ty in 0..rows {
            for tx in 0..cols {
                let coord = libimg::TileCoord::new(tx, ty);
                let rect = coord.pixel_rect(&spec, &grid)?;
                let (x0, y0, tw, th) = rect;
                let row_bytes = (tw as usize) * channels;
                let mut buf = vec![0u8; row_bytes * (th as usize)];
                for row in 0..(th as usize) {
                    let src_off = ((y0 as usize) + row) * img_stride + (x0 as usize) * channels;
                    let dst_off = row * row_bytes;
                    buf[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&raw[src_off..src_off + row_bytes]);
                }
                let interleaved = libimg::TileData::from_u8(buf);
                let byte_len = interleaved.byte_len_u64()?;
                let pyr_samples =
                    libimg::store::expected_sample_count(libimg::RepKind::Pyramid, tw, th, ch_u16)?;
                let pyr_byte_len = u64::try_from(pyr_samples).unwrap_or(u64::MAX);
                max_tile_bytes = max_tile_bytes.max(byte_len);
                max_pyr_tile_bytes = max_pyr_tile_bytes.max(pyr_byte_len);
                tiles.push(MultiRepTile {
                    coord,
                    rect,
                    interleaved,
                    byte_len,
                    pyr_byte_len,
                });
            }
        }
        Ok(Self {
            spec,
            channels,
            canonical_bytes,
            max_tile_bytes,
            max_pyr_tile_bytes,
            tiles,
        })
    }

    fn make_pool(
        &self,
        lib_budget: &libimg::ResourceBudget,
        target_hard_bytes: u64,
    ) -> Result<Arc<libimg::StorePool>> {
        let mut b = lib_budget.clone();
        b.max_live_bytes = target_hard_bytes.min(lib_budget.max_live_bytes).max(1);
        b.max_total_bytes = b.max_total_bytes.max(b.max_live_bytes);
        Ok(libimg::StorePool::from_budget(b)?)
    }

    fn seed_interleaved(
        &self,
        pool: Arc<libimg::StorePool>,
        dirty_mask: &[bool],
    ) -> Result<libimg::ImageStore> {
        let store = libimg::ImageStore::with_pool(self.spec.clone(), pool)?;
        for (idx, t) in self.tiles.iter().enumerate() {
            let data = if dirty_mask.get(idx).copied().unwrap_or(false) {
                let (_, _, tw, th) = t.rect;
                let local_rect = dirty_local_rect(tw, th);
                xor_tile_rect_u8(&t.interleaved, tw, th, self.channels, local_rect)?
            } else {
                t.interleaved.clone()
            };
            store.seed_source_tile(libimg::RepKind::Interleaved, t.coord, data)?;
        }
        Ok(store)
    }

    fn seed_planar(&self, pool: Arc<libimg::StorePool>) -> Result<libimg::ImageStore> {
        let store = libimg::ImageStore::with_pool(self.spec.clone(), pool)?;
        let ch = self.channels;
        for t in &self.tiles {
            let (_, _, tw, th) = t.rect;
            let plane_len = (tw as usize) * (th as usize);
            let aos = t
                .interleaved
                .as_u8()
                .context("expected u8 interleaved tile")?;
            let mut soa = vec![0u8; aos.len()];
            for px in 0..plane_len {
                let base = px * ch;
                for c in 0..ch {
                    soa[c * plane_len + px] = aos[base + c];
                }
            }
            store.seed_source_tile(
                libimg::RepKind::Planar,
                t.coord,
                libimg::TileData::from_u8(soa),
            )?;
        }
        Ok(store)
    }
}

#[inline]
fn dirty_local_rect(tw: u32, th: u32) -> (u32, u32, u32, u32) {
    (0, 0, tw.div_ceil(2).max(1), th.div_ceil(2).max(1))
}

fn xor_tile_rect_u8(
    data: &libimg::TileData,
    tw: u32,
    th: u32,
    channels: usize,
    local_rect: (u32, u32, u32, u32),
) -> libimg::ImgResult<libimg::TileData> {
    let Some(bytes) = data.as_u8() else {
        return Err(libimg::ImgError::malformed(
            "expected u8 tile in multi_rep dirty mutation",
            None,
        ));
    };
    let mut out = bytes.to_vec();
    let (rx, ry, rw, rh) = local_rect;
    let x_end = rx.saturating_add(rw).min(tw) as usize;
    let y_end = ry.saturating_add(rh).min(th) as usize;
    let stride = (tw as usize) * channels;
    for y in (ry as usize)..y_end {
        let start = y * stride + (rx as usize) * channels;
        let end = y * stride + x_end * channels;
        for b in &mut out[start..end] {
            *b ^= MULTI_REP_DIRTY_XOR_MASK;
        }
    }
    Ok(libimg::TileData::from_u8(out))
}

fn select_dirty_indices(total_tiles: usize, dirty_frac: f64) -> Vec<usize> {
    if total_tiles == 0 || !dirty_frac.is_finite() || dirty_frac <= 0.0 {
        return Vec::new();
    }
    let count = (((total_tiles as f64) * dirty_frac).floor() as usize).clamp(1, total_tiles);
    (0..count)
        .map(|i| (((i as u128) * (total_tiles as u128)) / (count as u128)) as usize)
        .collect()
}

fn record_pool_accounting_after_drop(pool: &libimg::StorePool) {
    let leaked = pool.live_bytes();
    let charged = pool.peak_live_bytes().max(leaked);
    if charged > 0 {
        let mut excess = pool.total_bytes_allocated().saturating_sub(charged);
        while excess > 0 {
            let chunk = excess.min(charged);
            tls_record_alloc(chunk);
            tls_record_free(chunk);
            excess -= chunk;
        }
        tls_record_alloc(charged);
        tls_record_free(charged.saturating_sub(leaked));
    }
}

fn apply_planar_curve_tile(
    tile: &libimg::TileData,
    dst: &mut [u8],
    plane_len: usize,
    channels: usize,
) -> Result<u64> {
    let src = tile.as_u8().context("expected u8 planar tile")?;
    let total = plane_len * channels;
    for ch in 0..channels {
        let mul = MR_CURVE_MUL[ch & 3];
        let add = MR_CURVE_ADD[ch & 3];
        let off = ch * plane_len;
        let sp = &src[off..off + plane_len];
        let dp = &mut dst[off..off + plane_len];
        for (d, &s) in dp.iter_mut().zip(sp.iter()) {
            *d = ((u16::from(s) * mul + add) >> 8) as u8;
        }
    }
    black_box(&dst[..total]);
    Ok((total as u64).saturating_mul(2))
}

fn apply_interleaved_curve_tile(
    tile: &libimg::TileData,
    dst: &mut [u8],
    plane_len: usize,
    channels: usize,
) -> Result<u64> {
    let src = tile.as_u8().context("expected u8 interleaved tile")?;
    let total = plane_len * channels;
    for px in 0..plane_len {
        let base = px * channels;
        for ch in 0..channels {
            dst[base + ch] = apply_mr_curve_u8(src[base + ch], ch);
        }
    }
    black_box(&dst[..total]);
    Ok((total as u64).saturating_mul(2))
}

fn consume_pyramid_mip1(
    tile: &libimg::TileData,
    dst: &mut [u8],
    tw: u32,
    th: u32,
    channels: usize,
) -> Result<u64> {
    let src = tile.as_u8().context("expected u8 pyramid tile")?;
    let mip1_len = (tw.div_ceil(2) as usize) * (th.div_ceil(2) as usize) * channels;
    dst[..mip1_len].copy_from_slice(&src[..mip1_len]);
    black_box(&dst[..mip1_len]);
    Ok((mip1_len as u64).saturating_mul(2))
}

fn apply_interleaved_curve_and_mip1_tile(
    tile: &libimg::TileData,
    dst_curve: &mut [u8],
    dst_mip1: &mut [u8],
    tw: u32,
    th: u32,
    channels: usize,
) -> Result<u64> {
    let (pw, ph) = (tw as usize, th as usize);
    let curve_bytes = apply_interleaved_curve_tile(tile, dst_curve, pw * ph, channels)?;
    let src = tile.as_u8().context("expected u8 interleaved tile")?;
    let (lw, lh) = (tw.div_ceil(2) as usize, th.div_ceil(2) as usize);
    let mip_plane = lw * lh;
    for ch in 0..channels {
        let dp = &mut dst_mip1[ch * mip_plane..(ch + 1) * mip_plane];
        for y in 0..lh {
            let sy0 = (y * 2).min(ph - 1);
            let sy1 = (y * 2 + 1).min(ph - 1);
            for x in 0..lw {
                let sx0 = (x * 2).min(pw - 1);
                let sx1 = (x * 2 + 1).min(pw - 1);
                let sum = u32::from(src[(sy0 * pw + sx0) * channels + ch])
                    + u32::from(src[(sy0 * pw + sx1) * channels + ch])
                    + u32::from(src[(sy1 * pw + sx0) * channels + ch])
                    + u32::from(src[(sy1 * pw + sx1) * channels + ch]);
                dp[y * lw + x] = ((sum + 2) / 4) as u8;
            }
        }
    }
    let mip1_len = mip_plane * channels;
    black_box(&dst_mip1[..mip1_len]);
    Ok(curve_bytes
        .saturating_add(src.len() as u64)
        .saturating_add(mip1_len as u64))
}

fn read_tile_timed_miss(
    store: &libimg::ImageStore,
    rep: libimg::RepKind,
    coord: libimg::TileCoord,
    conv_ns: &mut u64,
) -> Result<libimg::TileData> {
    let is_miss = store.view_epoch(rep, coord)? != store.auth_epoch(coord)?;
    if is_miss {
        let t0 = Instant::now();
        let tile = store.read_tile(rep, coord)?;
        *conv_ns = conv_ns.saturating_add(duration_ns_u64(t0.elapsed()));
        Ok(tile)
    } else {
        Ok(store.read_tile(rep, coord)?)
    }
}

struct FgPassStats {
    wall_ns: u64,
    conv_ns: u64,
    op_bytes: u64,
}

fn run_planar_and_pyramid_fg_pass(
    store: &libimg::ImageStore,
    tiles: &[MultiRepTile],
    channels: usize,
    curve_scratch: &mut [u8],
    mip_scratch: &mut [u8],
) -> Result<FgPassStats> {
    let mut conv_ns = 0u64;
    let mut op_bytes = 0u64;
    let t0 = Instant::now();
    for t in tiles {
        let (_, _, tw, th) = t.rect;
        let planar = read_tile_timed_miss(store, libimg::RepKind::Planar, t.coord, &mut conv_ns)?;
        let pyr = read_tile_timed_miss(store, libimg::RepKind::Pyramid, t.coord, &mut conv_ns)?;
        op_bytes = op_bytes.saturating_add(apply_planar_curve_tile(
            &planar,
            curve_scratch,
            (tw as usize) * (th as usize),
            channels,
        )?);
        op_bytes =
            op_bytes.saturating_add(consume_pyramid_mip1(&pyr, mip_scratch, tw, th, channels)?);
    }
    Ok(FgPassStats {
        wall_ns: duration_ns_u64(t0.elapsed()),
        conv_ns,
        op_bytes,
    })
}

fn materialize_oracle_from_planar(
    store: &libimg::ImageStore,
    src: &MultiRepSource,
    curve_scratch: &mut [u8],
) -> Result<OracleImage> {
    let w = src.spec.width;
    let h = src.spec.height;
    let ch = src.channels;
    let img_stride = (w as usize) * ch;
    let mut out = vec![0u8; src.spec.buffer_bytes()?];
    for t in &src.tiles {
        let (x0, y0, tw, th) = t.rect;
        let plane_len = (tw as usize) * (th as usize);
        let planar = store.read_tile(libimg::RepKind::Planar, t.coord)?;
        let _ = apply_planar_curve_tile(&planar, curve_scratch, plane_len, ch)?;
        for y in 0..(th as usize) {
            let row_off = ((y0 as usize) + y) * img_stride + (x0 as usize) * ch;
            let tile_row = y * (tw as usize);
            for x in 0..(tw as usize) {
                let dst_base = row_off + x * ch;
                let px = tile_row + x;
                for c in 0..ch {
                    out[dst_base + c] = curve_scratch[c * plane_len + px];
                }
            }
        }
    }
    OracleImage::from_u8(w, h, u32::try_from(ch).unwrap_or(3), out)
}

fn mutate_dirty_tiles(
    store: &libimg::ImageStore,
    src: &MultiRepSource,
    dirty_indices: &[usize],
) -> Result<u64> {
    let mut mutated_bytes = 0u64;
    let ch = src.channels;
    for &idx in dirty_indices {
        let t = &src.tiles[idx];
        let (_, _, tw, th) = t.rect;
        let local_rect = dirty_local_rect(tw, th);
        store.mutate_tile_region(
            libimg::RepKind::Interleaved,
            t.coord,
            local_rect,
            |data, w, h| xor_tile_rect_u8(data, w, h, ch, local_rect),
        )?;
        mutated_bytes = mutated_bytes.saturating_add(t.byte_len);
    }
    Ok(mutated_bytes)
}

struct SetTrueOnDrop<'a>(&'a AtomicBool);

impl Drop for SetTrueOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum R5BgCmd {
    Idle,
    ProbeStep(usize),
    Prewarm,
    Stop,
}

struct R5BgCoord {
    /// `(command, cmd_complete, bg_exited)`
    state: Mutex<(R5BgCmd, bool, bool)>,
    cv: Condvar,
    bg_entered: AtomicBool,
    bg_done: AtomicBool,
    bg_preempted: AtomicBool,
    bg_exit_rel_ns: AtomicU64,
}

impl R5BgCoord {
    fn new() -> Self {
        Self {
            state: Mutex::new((R5BgCmd::Idle, false, false)),
            cv: Condvar::new(),
            bg_entered: AtomicBool::new(false),
            bg_done: AtomicBool::new(false),
            bg_preempted: AtomicBool::new(false),
            bg_exit_rel_ns: AtomicU64::new(0),
        }
    }

    fn send(&self, cmd: R5BgCmd) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.0 = cmd;
        g.1 = false;
        self.cv.notify_all();
    }

    fn mark_cmd_complete(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.0 != R5BgCmd::Stop {
            g.0 = R5BgCmd::Idle;
        }
        g.1 = true;
        self.cv.notify_all();
    }

    fn mark_exited(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.1 = true;
        g.2 = true;
        self.cv.notify_all();
    }

    fn wait_cmd_complete(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !g.1 && !g.2 {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct R5BgExitGuard<'a>(&'a R5BgCoord);

impl Drop for R5BgExitGuard<'_> {
    fn drop(&mut self) {
        self.0.mark_exited();
    }
}

struct R5BgStopGuard<'a>(&'a R5BgCoord);

impl Drop for R5BgStopGuard<'_> {
    fn drop(&mut self) {
        self.0.send(R5BgCmd::Stop);
    }
}

/// Deterministic, sleep-free fallback preemption probe on a single-tile store using
/// `ImageStore::step_idle_sync_with_hook` (guarantees mid-flight `enter_fg()` preemption
/// even on 1-tile images or under severe OS scheduler preemption).
fn run_r5_hooked_preemption_probe(
    src: &MultiRepSource,
    lib_budget: &libimg::ResourceBudget,
) -> Result<(Option<u64>, u64, u64)> {
    let first = src.tiles.first().context("multi_rep source has no tiles")?;
    let (_, _, tw, th) = first.rect;
    let mut one_spec = libimg::ImageSpec::new(tw, th, src.spec.format)?;
    one_spec.tile_grid = Some(libimg::TileGridSpec::default());
    let cap = first
        .byte_len
        .saturating_add(first.pyr_byte_len)
        .saturating_mul(4)
        .max(1);
    let pool = src.make_pool(lib_budget, cap)?;
    let store = libimg::ImageStore::with_pool(one_spec, Arc::clone(&pool))?;
    store.seed_source_tile(
        libimg::RepKind::Interleaved,
        libimg::TileCoord::new(0, 0),
        first.interleaved.clone(),
    )?;
    store.set_idle_policy(libimg::IdleSyncPolicy::adaptive_default())?;
    store.hint_prepare(libimg::RepKind::Planar)?;
    store.reset_telemetry();
    store.advance_idle_clock_ms(DEFAULT_MULTI_REP_QUIET_WINDOW_MS);

    let in_flight = AtomicBool::new(false);
    let fg_entered = AtomicBool::new(false);
    let bg_done = AtomicBool::new(false);
    let hooked_once = AtomicBool::new(false);
    let bg_exit_rel_ns = AtomicU64::new(0);
    let epoch = Instant::now();

    let (cancel_ns, bg_cpu_ns) = std::thread::scope(|s| -> Result<(Option<u64>, u64)> {
        let store_bg = &store;
        let bg = s.spawn(|| -> Result<(bool, u64)> {
            let _done_guard = SetTrueOnDrop(&bg_done);
            let cpu0 = read_thread_cpu_time_ns();
            let rep = store_bg.step_idle_sync_with_hook(MULTI_REP_R5_PROBE_BUDGET_US, &|| {
                if !hooked_once.swap(true, Ordering::AcqRel) {
                    in_flight.store(true, Ordering::Release);
                    while !fg_entered.load(Ordering::Acquire) {
                        std::hint::spin_loop();
                    }
                }
            })?;
            bg_exit_rel_ns.store(duration_ns_u64(epoch.elapsed()), Ordering::Release);
            let cpu_ns = read_thread_cpu_time_ns().saturating_sub(cpu0);
            Ok((rep.pre_empted, cpu_ns))
        });

        let _release_guard = SetTrueOnDrop(&fg_entered);
        while !in_flight.load(Ordering::Acquire) && !bg_done.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        let t_enter_ns = duration_ns_u64(epoch.elapsed());
        let fg_guard = store.enter_fg();
        fg_entered.store(true, Ordering::Release);
        while !bg_done.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        drop(fg_guard);

        let (preempted, cpu_ns) = bg
            .join()
            .map_err(|_| anyhow::anyhow!("R5 hooked preemption worker panicked"))??;
        let cancel = preempted.then(|| {
            bg_exit_rel_ns
                .load(Ordering::Acquire)
                .saturating_sub(t_enter_ns)
        });
        Ok((cancel, cpu_ns))
    })?;

    let snap = store.telemetry();
    let probe_bytes = snap
        .bytes_copied
        .saturating_add(snap.redundant_conversion_bytes);
    drop(store);
    record_pool_accounting_after_drop(&pool);
    Ok((cancel_ns, bg_cpu_ns, probe_bytes))
}

struct R5BgOutcome {
    contended_fg_ns: Vec<u64>,
    cancel_samples_ns: Vec<u64>,
    bg_cpu_ns: u64,
    probe_op_bytes: u64,
}

fn run_r5_bg_and_preemption(
    src: &MultiRepSource,
    probe_store: &libimg::ImageStore,
    r5_store: &libimg::ImageStore,
    idle_gap_ms: u64,
    curve_scratch: &mut [u8],
) -> Result<R5BgOutcome> {
    let coord = R5BgCoord::new();
    let epoch = Instant::now();
    let n_tiles = src.tiles.len().max(1);
    let probe_quantum = src.tiles.len().saturating_mul(2).max(1);
    probe_store.set_idle_policy(libimg::IdleSyncPolicy::Adaptive {
        quiet_window_ms: DEFAULT_MULTI_REP_QUIET_WINDOW_MS,
        tile_quantum: probe_quantum,
        max_pool_fraction: 0.75,
    })?;

    std::thread::scope(|s| -> Result<R5BgOutcome> {
        let bg = s.spawn(|| -> Result<u64> {
            let _exit_guard = R5BgExitGuard(&coord);
            let cpu0 = read_thread_cpu_time_ns();
            loop {
                let cmd = {
                    let mut g = coord.state.lock().unwrap_or_else(|e| e.into_inner());
                    while g.0 == R5BgCmd::Idle {
                        g = coord.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                    g.0
                };
                match cmd {
                    R5BgCmd::Idle => continue,
                    R5BgCmd::Stop => break,
                    R5BgCmd::ProbeStep(_) => {
                        let _done = SetTrueOnDrop(&coord.bg_done);
                        coord.bg_entered.store(true, Ordering::Release);
                        let res = probe_store.step_idle_sync(MULTI_REP_R5_PROBE_BUDGET_US);
                        coord
                            .bg_exit_rel_ns
                            .store(duration_ns_u64(epoch.elapsed()), Ordering::Release);
                        match res {
                            Ok(rep) => {
                                coord.bg_preempted.store(rep.pre_empted, Ordering::Release);
                                coord.mark_cmd_complete();
                            }
                            Err(e) => {
                                coord.mark_cmd_complete();
                                return Err(e.into());
                            }
                        }
                    }
                    R5BgCmd::Prewarm => {
                        let budget_us = idle_gap_ms.saturating_mul(1_000);
                        let t_start = Instant::now();
                        let mut err = None;
                        loop {
                            let used_us =
                                u64::try_from(t_start.elapsed().as_micros()).unwrap_or(u64::MAX);
                            let rem_us = budget_us.saturating_sub(used_us);
                            if rem_us == 0 {
                                break;
                            }
                            match r5_store.step_idle_sync(rem_us) {
                                Ok(rep) => {
                                    if rep.tiles_synced == 0
                                        || rep.pre_empted
                                        || rep.tiles_skipped_budget > 0
                                    {
                                        break;
                                    }
                                }
                                Err(e) => {
                                    err = Some(e);
                                    break;
                                }
                            }
                        }
                        coord.mark_cmd_complete();
                        if let Some(e) = err {
                            return Err(e.into());
                        }
                    }
                }
            }
            Ok(read_thread_cpu_time_ns().saturating_sub(cpu0))
        });

        let _stop_guard = R5BgStopGuard(&coord);
        let mut contended_fg_ns = Vec::with_capacity(MULTI_REP_R5_PROBE_ROUNDS);
        let mut cancel_samples_ns = Vec::with_capacity(MULTI_REP_R5_PROBE_ROUNDS);
        let mut probe_op_bytes = 0u64;

        for round in 0..MULTI_REP_R5_PROBE_ROUNDS {
            let prev_synced = probe_store.telemetry().tiles_synced_idle;
            coord.bg_entered.store(false, Ordering::Release);
            coord.bg_done.store(false, Ordering::Release);
            coord.bg_preempted.store(false, Ordering::Release);
            probe_store.advance_idle_clock_ms(DEFAULT_MULTI_REP_QUIET_WINDOW_MS);
            coord.send(R5BgCmd::ProbeStep(round));

            while !coord.bg_done.load(Ordering::Acquire)
                && (!coord.bg_entered.load(Ordering::Acquire)
                    || probe_store.telemetry().tiles_synced_idle == prev_synced)
            {
                if bg.is_finished() {
                    break;
                }
                std::hint::spin_loop();
            }

            let t_info = &src.tiles[round % n_tiles];
            let (_, _, tw, th) = t_info.rect;
            let t_fg_start_ns = duration_ns_u64(epoch.elapsed());
            let fg_guard = probe_store.enter_fg();
            let tile = probe_store.read_tile(libimg::RepKind::Interleaved, t_info.coord)?;
            let touched = apply_interleaved_curve_tile(
                &tile,
                curve_scratch,
                (tw as usize) * (th as usize),
                src.channels,
            )?;
            let fg_ns = duration_ns_u64(epoch.elapsed()).saturating_sub(t_fg_start_ns);
            probe_op_bytes = probe_op_bytes.saturating_add(touched);
            contended_fg_ns.push(fg_ns);

            while !coord.bg_done.load(Ordering::Acquire) && !bg.is_finished() {
                std::hint::spin_loop();
            }
            drop(fg_guard);

            if coord.bg_preempted.load(Ordering::Acquire) {
                let exit_ns = coord.bg_exit_rel_ns.load(Ordering::Acquire);
                cancel_samples_ns.push(exit_ns.saturating_sub(t_fg_start_ns));
            }
            if bg.is_finished() {
                break;
            }
            coord.wait_cmd_complete();
        }

        if !bg.is_finished() {
            r5_store.set_idle_policy(libimg::IdleSyncPolicy::adaptive_default())?;
            // Reset last_fg_ns so wall time spent probing a separate store cannot push
            // `r5_store` past `quiet_window_ms` when `0 < idle_gap_ms < quiet_window_ms`.
            drop(r5_store.enter_fg());
            r5_store.advance_idle_clock_ms(idle_gap_ms);
            coord.send(R5BgCmd::Prewarm);
            coord.wait_cmd_complete();
        }

        coord.send(R5BgCmd::Stop);
        let bg_cpu_ns = bg
            .join()
            .map_err(|_| anyhow::anyhow!("R5 idle-sync background thread panicked"))??;

        Ok(R5BgOutcome {
            contended_fg_ns,
            cancel_samples_ns,
            bg_cpu_ns,
            probe_op_bytes,
        })
    })
}

fn execute_libimg_multi_rep(
    input_bytes: &[u8],
    mr_spec: &MultiRepSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let dirty_frac = mr_spec.dirty_frac.unwrap_or(DEFAULT_MULTI_REP_DIRTY_FRAC);
    if !dirty_frac.is_finite() || !(0.0..=1.0).contains(&dirty_frac) {
        bail!("multi_rep.dirty_frac must be finite and in [0.0, 1.0], got {dirty_frac}");
    }
    let idle_gap_ms = mr_spec.idle_gap_ms.unwrap_or(DEFAULT_MULTI_REP_IDLE_GAP_MS);
    let lib_budget = to_libimg_budget(budget);
    let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);

    let ctx = libimg::ImgContext::new(lib_budget.clone())?;
    let decoded = ctx.decode_bytes(input_bytes)?;
    let src = MultiRepSource::from_decoded(decoded)?;
    let src_pixels = u64::from(src.spec.width).saturating_mul(u64::from(src.spec.height));
    let canonical_bytes = src.canonical_bytes;
    let canonical_f64 = canonical_bytes as f64;
    let full_cap = canonical_bytes.saturating_mul(4).max(
        canonical_bytes
            .saturating_add(src.max_tile_bytes)
            .saturating_add(src.max_pyr_tile_bytes)
            .saturating_mul(2),
    );
    let mut curve_scratch =
        vec![0u8; usize::try_from(src.max_tile_bytes).context("tile scratch exceeds usize")?];
    let mut mip_scratch =
        vec![0u8; usize::try_from(src.max_pyr_tile_bytes).context("mip scratch exceeds usize")?];
    let no_dirty: [bool; 0] = [];

    let (metrics, output_image) = match mr_spec.regime {
        MultiRepRegime::R0 => {
            let pool = src.make_pool(&lib_budget, canonical_bytes)?;
            let store = src.seed_planar(Arc::clone(&pool))?;
            store.reset_telemetry();
            let cpu0 = read_thread_cpu_time_ns();
            let mut op_bytes = 0u64;
            for t in &src.tiles {
                let (_, _, tw, th) = t.rect;
                let tile = store.read_tile(libimg::RepKind::Planar, t.coord)?;
                op_bytes = op_bytes.saturating_add(apply_planar_curve_tile(
                    &tile,
                    &mut curve_scratch,
                    (tw as usize) * (th as usize),
                    src.channels,
                )?);
            }
            let cpu_ns = read_thread_cpu_time_ns().saturating_sub(cpu0);
            let snap = store.telemetry();
            let retained = pool.live_bytes();
            let out_img = if produce_oracle_output {
                Some(materialize_oracle_from_planar(
                    &store,
                    &src,
                    &mut curve_scratch,
                )?)
            } else {
                None
            };
            drop(store);
            record_pool_accounting_after_drop(&pool);
            (
                MultiRepMetrics {
                    regime: MultiRepRegime::R0,
                    t_conv_ns: 0,
                    tiles_converted: snap.tiles_converted_fg,
                    bytes_converted: snap.bytes_copied,
                    retained_cache_ratio: safe_ratio(retained as f64, canonical_f64),
                    cache_hit_rate: safe_ratio(
                        snap.cache_hits as f64,
                        snap.cache_hits.saturating_add(snap.cache_misses) as f64,
                    ),
                    eviction_count: snap.eviction_count,
                    redundant_conversion_bytes: snap.redundant_conversion_bytes,
                    breakeven_k_star: None,
                    dirty_sync_ratio: None,
                    fg_gain_vs_r1: None,
                    fg_delta_p50_ns: None,
                    fg_delta_p99_ns: None,
                    cancel_latency_ns: None,
                    wasted_sync_ratio: None,
                    total_all_threads_cpu_ns: cpu_ns,
                    total_all_threads_dram_bytes: snap.bytes_copied.saturating_add(op_bytes),
                    total_all_threads_joules: None,
                },
                out_img,
            )
        }
        MultiRepRegime::R1 => {
            let pool = src.make_pool(&lib_budget, full_cap)?;
            let store = src.seed_interleaved(Arc::clone(&pool), &no_dirty)?;
            store.reset_telemetry();
            let cpu0 = read_thread_cpu_time_ns();
            let pass = run_planar_and_pyramid_fg_pass(
                &store,
                &src.tiles,
                src.channels,
                &mut curve_scratch,
                &mut mip_scratch,
            )?;
            let cpu_ns = read_thread_cpu_time_ns().saturating_sub(cpu0);
            let snap = store.telemetry();
            let retained = pool.live_bytes();
            let out_img = if produce_oracle_output {
                Some(materialize_oracle_from_planar(
                    &store,
                    &src,
                    &mut curve_scratch,
                )?)
            } else {
                None
            };
            drop(store);
            record_pool_accounting_after_drop(&pool);
            (
                MultiRepMetrics {
                    regime: MultiRepRegime::R1,
                    t_conv_ns: pass.conv_ns,
                    tiles_converted: snap.tiles_converted_fg,
                    bytes_converted: snap.bytes_copied,
                    retained_cache_ratio: safe_ratio(retained as f64, canonical_f64),
                    cache_hit_rate: safe_ratio(
                        snap.cache_hits as f64,
                        snap.cache_hits.saturating_add(snap.cache_misses) as f64,
                    ),
                    eviction_count: snap.eviction_count,
                    redundant_conversion_bytes: snap.redundant_conversion_bytes,
                    breakeven_k_star: None,
                    dirty_sync_ratio: None,
                    fg_gain_vs_r1: None,
                    fg_delta_p50_ns: None,
                    fg_delta_p99_ns: None,
                    cancel_latency_ns: None,
                    wasted_sync_ratio: None,
                    total_all_threads_cpu_ns: cpu_ns,
                    total_all_threads_dram_bytes: snap.bytes_copied.saturating_add(pass.op_bytes),
                    total_all_threads_joules: None,
                },
                out_img,
            )
        }
        MultiRepRegime::R2 => {
            let pool = src.make_pool(&lib_budget, full_cap)?;
            let store = src.seed_interleaved(Arc::clone(&pool), &no_dirty)?;
            for t in &src.tiles {
                let _ = store.read_tile(libimg::RepKind::Planar, t.coord)?;
                let _ = store.read_tile(libimg::RepKind::Pyramid, t.coord)?;
                let auth_e = store.auth_epoch(t.coord)?;
                if store.view_epoch(libimg::RepKind::Planar, t.coord)? != auth_e
                    || store.view_epoch(libimg::RepKind::Pyramid, t.coord)? != auth_e
                {
                    bail!(
                        "R2 pre-warm failed to match auth_epoch={auth_e} at tile ({}, {})",
                        t.coord.tx,
                        t.coord.ty
                    );
                }
            }
            store.reset_telemetry();
            let cpu0 = read_thread_cpu_time_ns();
            let pass = run_planar_and_pyramid_fg_pass(
                &store,
                &src.tiles,
                src.channels,
                &mut curve_scratch,
                &mut mip_scratch,
            )?;
            let cpu_ns = read_thread_cpu_time_ns().saturating_sub(cpu0);
            let snap = store.telemetry();
            let retained = pool.live_bytes();
            let out_img = if produce_oracle_output {
                Some(materialize_oracle_from_planar(
                    &store,
                    &src,
                    &mut curve_scratch,
                )?)
            } else {
                None
            };
            drop(store);
            record_pool_accounting_after_drop(&pool);
            (
                MultiRepMetrics {
                    regime: MultiRepRegime::R2,
                    t_conv_ns: if snap.tiles_converted_fg == 0 {
                        0
                    } else {
                        pass.conv_ns
                    },
                    tiles_converted: snap.tiles_converted_fg,
                    bytes_converted: snap.bytes_copied,
                    retained_cache_ratio: safe_ratio(retained as f64, canonical_f64),
                    cache_hit_rate: safe_ratio(
                        snap.cache_hits as f64,
                        snap.cache_hits.saturating_add(snap.cache_misses) as f64,
                    ),
                    eviction_count: snap.eviction_count,
                    redundant_conversion_bytes: snap.redundant_conversion_bytes,
                    breakeven_k_star: None,
                    dirty_sync_ratio: None,
                    fg_gain_vs_r1: None,
                    fg_delta_p50_ns: None,
                    fg_delta_p99_ns: None,
                    cancel_latency_ns: None,
                    wasted_sync_ratio: None,
                    total_all_threads_cpu_ns: cpu_ns,
                    total_all_threads_dram_bytes: snap.bytes_copied.saturating_add(pass.op_bytes),
                    total_all_threads_joules: None,
                },
                out_img,
            )
        }
        MultiRepRegime::R3 => {
            // 1.75x canonical cap (within [1.5x, 2.0x]), with a floor allowing one tile's
            // Planar + Pyramid alongside authoritative Interleaved for 1-tile images.
            let min_cap = canonical_bytes
                .saturating_add(src.max_tile_bytes)
                .saturating_add(src.max_pyr_tile_bytes);
            let tight_cap = (canonical_bytes.saturating_mul(7) / 4).max(min_cap);
            let pool = src.make_pool(&lib_budget, tight_cap)?;
            let store = src.seed_interleaved(Arc::clone(&pool), &no_dirty)?;
            store.reset_telemetry();

            let cpu0 = read_thread_cpu_time_ns();
            let mut conv_ns = 0u64;
            let mut op_bytes = 0u64;

            // Measure empirical T_conv, T_op(L_opt), and T_op(L_src) on a prefix of tiles
            // that fits cleanly under soft_watermark without eviction distortion.
            let headroom = pool.soft_watermark().saturating_sub(pool.live_bytes());
            let mut fit_bytes = 0u64;
            let mut fit_count = 0usize;
            for t in &src.tiles {
                let need = t.byte_len.saturating_add(t.pyr_byte_len);
                if fit_bytes.saturating_add(need) > headroom {
                    break;
                }
                fit_bytes = fit_bytes.saturating_add(need);
                fit_count += 1;
            }
            let fit_count = fit_count.clamp(1, src.tiles.len());
            let fit_tiles = &src.tiles[..fit_count];

            let t_conv_start = Instant::now();
            for t in fit_tiles {
                let _ = store.read_tile(libimg::RepKind::Planar, t.coord)?;
                let _ = store.read_tile(libimg::RepKind::Pyramid, t.coord)?;
            }
            let t_conv_fit = duration_ns_u64(t_conv_start.elapsed());
            conv_ns = conv_ns.saturating_add(t_conv_fit);

            let mut opt_samples = [0u64; MULTI_REP_R3_TIMING_REPS];
            let mut src_samples = [0u64; MULTI_REP_R3_TIMING_REPS];
            for rep_idx in 0..MULTI_REP_R3_TIMING_REPS {
                let t_opt = Instant::now();
                for t in fit_tiles {
                    let (_, _, tw, th) = t.rect;
                    let planar = store.read_tile(libimg::RepKind::Planar, t.coord)?;
                    let pyr = store.read_tile(libimg::RepKind::Pyramid, t.coord)?;
                    op_bytes = op_bytes.saturating_add(apply_planar_curve_tile(
                        &planar,
                        &mut curve_scratch,
                        (tw as usize) * (th as usize),
                        src.channels,
                    )?);
                    op_bytes = op_bytes.saturating_add(consume_pyramid_mip1(
                        &pyr,
                        &mut mip_scratch,
                        tw,
                        th,
                        src.channels,
                    )?);
                }
                opt_samples[rep_idx] = duration_ns_u64(t_opt.elapsed());

                let t_src = Instant::now();
                for t in fit_tiles {
                    let (_, _, tw, th) = t.rect;
                    let inter = store.read_tile(libimg::RepKind::Interleaved, t.coord)?;
                    op_bytes = op_bytes.saturating_add(apply_interleaved_curve_and_mip1_tile(
                        &inter,
                        &mut curve_scratch,
                        &mut mip_scratch,
                        tw,
                        th,
                        src.channels,
                    )?);
                }
                src_samples[rep_idx] = duration_ns_u64(t_src.elapsed());
            }
            opt_samples.sort_unstable();
            src_samples.sort_unstable();
            let breakeven_k_star = compute_breakeven_k_star(
                t_conv_fit,
                median_sorted_u64(&opt_samples),
                median_sorted_u64(&src_samples),
            );

            // Alternating mixed-rep K-op trace under the bounded pool:
            // Planar (K ops) -> Interleaved -> Tiled -> Pyramid -> Planar (triggers LRU
            // eviction of clean secondary replicas and redundant re-conversion).
            for t in &src.tiles[fit_count..] {
                let (_, _, tw, th) = t.rect;
                let plane_len = (tw as usize) * (th as usize);
                for _ in 0..MULTI_REP_R3_K_OPS {
                    let planar = read_tile_timed_miss(
                        &store,
                        libimg::RepKind::Planar,
                        t.coord,
                        &mut conv_ns,
                    )?;
                    op_bytes = op_bytes.saturating_add(apply_planar_curve_tile(
                        &planar,
                        &mut curve_scratch,
                        plane_len,
                        src.channels,
                    )?);
                }
            }
            for t in &src.tiles {
                let (_, _, tw, th) = t.rect;
                let inter = read_tile_timed_miss(
                    &store,
                    libimg::RepKind::Interleaved,
                    t.coord,
                    &mut conv_ns,
                )?;
                op_bytes = op_bytes.saturating_add(apply_interleaved_curve_tile(
                    &inter,
                    &mut curve_scratch,
                    (tw as usize) * (th as usize),
                    src.channels,
                )?);
            }
            for t in &src.tiles {
                let (_, _, tw, th) = t.rect;
                let tiled =
                    read_tile_timed_miss(&store, libimg::RepKind::Tiled, t.coord, &mut conv_ns)?;
                op_bytes = op_bytes.saturating_add(apply_planar_curve_tile(
                    &tiled,
                    &mut curve_scratch,
                    (tw as usize) * (th as usize),
                    src.channels,
                )?);
            }
            for t in &src.tiles {
                let (_, _, tw, th) = t.rect;
                let pyr =
                    read_tile_timed_miss(&store, libimg::RepKind::Pyramid, t.coord, &mut conv_ns)?;
                op_bytes = op_bytes.saturating_add(consume_pyramid_mip1(
                    &pyr,
                    &mut mip_scratch,
                    tw,
                    th,
                    src.channels,
                )?);
            }
            for t in &src.tiles {
                let (_, _, tw, th) = t.rect;
                let planar =
                    read_tile_timed_miss(&store, libimg::RepKind::Planar, t.coord, &mut conv_ns)?;
                op_bytes = op_bytes.saturating_add(apply_planar_curve_tile(
                    &planar,
                    &mut curve_scratch,
                    (tw as usize) * (th as usize),
                    src.channels,
                )?);
            }

            let cpu_ns = read_thread_cpu_time_ns().saturating_sub(cpu0);
            let snap = store.telemetry();
            let retained = pool.live_bytes();
            let out_img = if produce_oracle_output {
                Some(materialize_oracle_from_planar(
                    &store,
                    &src,
                    &mut curve_scratch,
                )?)
            } else {
                None
            };
            drop(store);
            record_pool_accounting_after_drop(&pool);
            (
                MultiRepMetrics {
                    regime: MultiRepRegime::R3,
                    t_conv_ns: conv_ns,
                    tiles_converted: snap.tiles_converted_fg,
                    bytes_converted: snap.bytes_copied,
                    retained_cache_ratio: safe_ratio(retained as f64, canonical_f64),
                    cache_hit_rate: safe_ratio(
                        snap.cache_hits as f64,
                        snap.cache_hits.saturating_add(snap.cache_misses) as f64,
                    ),
                    eviction_count: snap.eviction_count,
                    redundant_conversion_bytes: snap.redundant_conversion_bytes,
                    breakeven_k_star,
                    dirty_sync_ratio: None,
                    fg_gain_vs_r1: None,
                    fg_delta_p50_ns: None,
                    fg_delta_p99_ns: None,
                    cancel_latency_ns: None,
                    wasted_sync_ratio: None,
                    total_all_threads_cpu_ns: cpu_ns,
                    total_all_threads_dram_bytes: snap.bytes_copied.saturating_add(op_bytes),
                    total_all_threads_joules: None,
                },
                out_img,
            )
        }
        MultiRepRegime::R4 => {
            let dirty_indices = select_dirty_indices(src.tiles.len(), dirty_frac);
            let mut dirty_mask = vec![false; src.tiles.len()];
            for &idx in &dirty_indices {
                dirty_mask[idx] = true;
            }
            let pool = src.make_pool(&lib_budget, full_cap)?;
            // Seed dirty tiles pre-XORed so pre-warmed Planar holds genuinely stale pixels;
            // `mutate_tile_region` XORs them back and bumps `auth_epoch` to 2, ensuring any
            // stale read fails the Class1 oracle while keeping R0..R5 outputs bit-identical.
            let store = src.seed_interleaved(Arc::clone(&pool), &dirty_mask)?;
            for t in &src.tiles {
                let _ = store.read_tile(libimg::RepKind::Planar, t.coord)?;
            }
            let dirty_mutated_bytes = mutate_dirty_tiles(&store, &src, &dirty_indices)?;
            store.reset_telemetry();

            let cpu0 = read_thread_cpu_time_ns();
            let mut conv_ns = 0u64;
            let mut op_bytes = 0u64;
            for t in &src.tiles {
                let (_, _, tw, th) = t.rect;
                let planar =
                    read_tile_timed_miss(&store, libimg::RepKind::Planar, t.coord, &mut conv_ns)?;
                op_bytes = op_bytes.saturating_add(apply_planar_curve_tile(
                    &planar,
                    &mut curve_scratch,
                    (tw as usize) * (th as usize),
                    src.channels,
                )?);
            }
            let cpu_ns = read_thread_cpu_time_ns().saturating_sub(cpu0);
            let snap = store.telemetry();
            let retained = pool.live_bytes();
            let bytes_converted = snap.bytes_copied;
            let out_img = if produce_oracle_output {
                Some(materialize_oracle_from_planar(
                    &store,
                    &src,
                    &mut curve_scratch,
                )?)
            } else {
                None
            };
            drop(store);
            record_pool_accounting_after_drop(&pool);
            (
                MultiRepMetrics {
                    regime: MultiRepRegime::R4,
                    t_conv_ns: conv_ns,
                    tiles_converted: snap.tiles_converted_fg,
                    bytes_converted,
                    retained_cache_ratio: safe_ratio(retained as f64, canonical_f64),
                    cache_hit_rate: safe_ratio(
                        snap.cache_hits as f64,
                        snap.cache_hits.saturating_add(snap.cache_misses) as f64,
                    ),
                    eviction_count: snap.eviction_count,
                    redundant_conversion_bytes: snap.redundant_conversion_bytes,
                    breakeven_k_star: None,
                    dirty_sync_ratio: Some(safe_ratio(bytes_converted as f64, canonical_f64)),
                    fg_gain_vs_r1: None,
                    fg_delta_p50_ns: None,
                    fg_delta_p99_ns: None,
                    cancel_latency_ns: None,
                    wasted_sync_ratio: None,
                    total_all_threads_cpu_ns: cpu_ns,
                    total_all_threads_dram_bytes: bytes_converted
                        .saturating_add(dirty_mutated_bytes)
                        .saturating_add(op_bytes),
                    total_all_threads_joules: None,
                },
                out_img,
            )
        }
        MultiRepRegime::R5 => {
            // 1. Paired cold R1 foreground latency (dropped before creating R5 store to keep
            //    peak memory bounded, and excluded from R5's own CPU/DRAM totals).
            let r1_fg_ns = {
                let r1_pool = src.make_pool(&lib_budget, full_cap)?;
                let r1_store = src.seed_interleaved(Arc::clone(&r1_pool), &no_dirty)?;
                let r1_pass = run_planar_and_pyramid_fg_pass(
                    &r1_store,
                    &src.tiles,
                    src.channels,
                    &mut curve_scratch,
                    &mut mip_scratch,
                )?;
                drop(r1_store);
                record_pool_accounting_after_drop(&r1_pool);
                r1_pass.wall_ns
            };

            let dirty_indices = select_dirty_indices(src.tiles.len(), dirty_frac);
            let mut dirty_mask = vec![false; src.tiles.len()];
            for &idx in &dirty_indices {
                dirty_mask[idx] = true;
            }
            let pool = src.make_pool(&lib_budget, full_cap)?;
            let store = src.seed_interleaved(Arc::clone(&pool), &dirty_mask)?;

            // 2. Quiet foreground baseline latency (no background worker active).
            let n_tiles = src.tiles.len().max(1);
            let mut baseline_fg_ns = Vec::with_capacity(MULTI_REP_R5_PROBE_ROUNDS);
            for round in 0..MULTI_REP_R5_PROBE_ROUNDS {
                let t_info = &src.tiles[round % n_tiles];
                let (_, _, tw, th) = t_info.rect;
                let t0 = Instant::now();
                let fg_guard = store.enter_fg();
                let tile = store.read_tile(libimg::RepKind::Interleaved, t_info.coord)?;
                let _ = apply_interleaved_curve_tile(
                    &tile,
                    &mut curve_scratch,
                    (tw as usize) * (th as usize),
                    src.channels,
                )?;
                baseline_fg_ns.push(duration_ns_u64(t0.elapsed()));
                drop(fg_guard);
            }
            baseline_fg_ns.sort_unstable();

            store.hint_prepare(libimg::RepKind::Planar)?;
            store.reset_telemetry();

            // 3. Real foreground + background preemption probes and passive idle pre-warm.
            //    When `idle_gap_ms < quiet_window_ms`, probe preemption on a separate store
            //    so `store` remains genuinely cold.
            let fg_cpu0 = read_thread_cpu_time_ns();
            let (mut bg_out, mut extra_probe_bytes) =
                if idle_gap_ms >= DEFAULT_MULTI_REP_QUIET_WINDOW_MS {
                    let out = run_r5_bg_and_preemption(
                        &src,
                        &store,
                        &store,
                        idle_gap_ms,
                        &mut curve_scratch,
                    )?;
                    (out, 0u64)
                } else {
                    let p_pool = src.make_pool(&lib_budget, full_cap)?;
                    let p_store = src.seed_interleaved(Arc::clone(&p_pool), &no_dirty)?;
                    p_store.hint_prepare(libimg::RepKind::Planar)?;
                    p_store.reset_telemetry();
                    let out = run_r5_bg_and_preemption(
                        &src,
                        &p_store,
                        &store,
                        idle_gap_ms,
                        &mut curve_scratch,
                    )?;
                    let p_snap = p_store.telemetry();
                    let p_bytes = p_snap
                        .bytes_copied
                        .saturating_add(p_snap.redundant_conversion_bytes);
                    drop(p_store);
                    record_pool_accounting_after_drop(&p_pool);
                    (out, p_bytes)
                };

            let mut bg_cpu_ns = bg_out.bg_cpu_ns;
            if bg_out.cancel_samples_ns.is_empty() {
                let (hook_cancel, hook_cpu, hook_bytes) =
                    run_r5_hooked_preemption_probe(&src, &lib_budget)?;
                if let Some(c) = hook_cancel {
                    bg_out.cancel_samples_ns.push(c);
                }
                bg_cpu_ns = bg_cpu_ns.saturating_add(hook_cpu);
                extra_probe_bytes = extra_probe_bytes.saturating_add(hook_bytes);
            }

            // Capture aborted-CAS bytes from idle sync before foreground reads (those are
            // recorded in `redundant_conversion_bytes` rather than `bytes_copied`).
            let idle_aborted_bytes = store.telemetry().redundant_conversion_bytes;

            // 4. Churn: re-dirty `dirty_frac` tiles before the foreground read, restoring
            //    canonical pixels and leaving their pre-warmed replicas unread (wasted).
            let dirty_mutated_bytes = mutate_dirty_tiles(&store, &src, &dirty_indices)?;

            // 5. Foreground read of Planar + Pyramid + kernel op (apples-to-apples with R1).
            let r5_pass = run_planar_and_pyramid_fg_pass(
                &store,
                &src.tiles,
                src.channels,
                &mut curve_scratch,
                &mut mip_scratch,
            )?;
            let fg_cpu_ns = read_thread_cpu_time_ns().saturating_sub(fg_cpu0);

            let snap = store.telemetry();
            let retained = pool.live_bytes();
            bg_out.contended_fg_ns.sort_unstable();
            bg_out.cancel_samples_ns.sort_unstable();

            let fg_delta_p50_ns = (!bg_out.contended_fg_ns.is_empty()).then(|| {
                saturating_delta_i64(
                    percentile_sorted_u64(&bg_out.contended_fg_ns, 50.0),
                    percentile_sorted_u64(&baseline_fg_ns, 50.0),
                )
            });
            let fg_delta_p99_ns = (!bg_out.contended_fg_ns.is_empty()).then(|| {
                saturating_delta_i64(
                    percentile_sorted_u64(&bg_out.contended_fg_ns, 99.0),
                    percentile_sorted_u64(&baseline_fg_ns, 99.0),
                )
            });
            let cancel_latency_ns = (!bg_out.cancel_samples_ns.is_empty())
                .then(|| median_sorted_u64(&bg_out.cancel_samples_ns));
            let bytes_converted = snap.bytes_copied.saturating_sub(dirty_mutated_bytes);
            // Logical memory traffic across foreground + background threads (store copies,
            // aborted idle CAS buffers, preemption probe traffic, and kernel reads/writes).
            let total_dram_bytes = snap
                .bytes_copied
                .saturating_add(idle_aborted_bytes)
                .saturating_add(bg_out.probe_op_bytes)
                .saturating_add(extra_probe_bytes)
                .saturating_add(r5_pass.op_bytes);

            let out_img = if produce_oracle_output {
                Some(materialize_oracle_from_planar(
                    &store,
                    &src,
                    &mut curve_scratch,
                )?)
            } else {
                None
            };
            drop(store);
            record_pool_accounting_after_drop(&pool);

            (
                MultiRepMetrics {
                    regime: MultiRepRegime::R5,
                    t_conv_ns: r5_pass.conv_ns,
                    tiles_converted: snap
                        .tiles_converted_fg
                        .saturating_add(snap.tiles_synced_idle),
                    bytes_converted,
                    retained_cache_ratio: safe_ratio(retained as f64, canonical_f64),
                    cache_hit_rate: safe_ratio(
                        snap.cache_hits as f64,
                        snap.cache_hits.saturating_add(snap.cache_misses) as f64,
                    ),
                    eviction_count: snap.eviction_count,
                    redundant_conversion_bytes: snap.redundant_conversion_bytes,
                    breakeven_k_star: None,
                    dirty_sync_ratio: None,
                    fg_gain_vs_r1: Some(safe_ratio(r1_fg_ns as f64, r5_pass.wall_ns as f64)),
                    fg_delta_p50_ns,
                    fg_delta_p99_ns,
                    cancel_latency_ns,
                    wasted_sync_ratio: Some(safe_ratio(
                        snap.bytes_synced_unread as f64,
                        snap.bytes_synced_idle as f64,
                    )),
                    total_all_threads_cpu_ns: fg_cpu_ns.saturating_add(bg_cpu_ns),
                    total_all_threads_dram_bytes: total_dram_bytes,
                    total_all_threads_joules: None,
                },
                out_img,
            )
        }
    };

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: Some(metrics),
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels,
        dst_pixels: src_pixels,
        src_bytes,
        dst_bytes: canonical_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

fn execute_reference_multi_rep(
    input_bytes: &[u8],
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(budget.max_live_bytes);
    let mut reader = ImageReader::new(Cursor::new(input_bytes))
        .with_guessed_format()
        .context("guessing image format for reference multi_rep")?;
    reader.limits(limits);
    let decoded = reader
        .decode()
        .context("reference multi_rep decode failed")?;
    let w = decoded.width();
    let h = decoded.height();
    let (channels, mut raw) = if decoded.color().has_alpha() {
        (4usize, decoded.to_rgba8().into_raw())
    } else {
        (3usize, decoded.to_rgb8().into_raw())
    };
    for pixel in raw.chunks_exact_mut(channels) {
        for (ch, sample) in pixel.iter_mut().enumerate() {
            *sample = apply_mr_curve_u8(*sample, ch);
        }
    }
    let tracked = TrackedBuf::from_vec(raw);
    black_box(tracked.as_slice());
    let px = u64::from(w).saturating_mul(u64::from(h));
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        Some(OracleImage::from_u8(
            w,
            h,
            u32::try_from(channels).unwrap_or(3),
            tracked.as_slice().to_vec(),
        )?)
    } else {
        None
    };
    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

fn execute_libimg_with_simd(
    asset_path: &Path,
    input_bytes: &[u8],
    input: &InputSpec,
    test: &TestSpec,
    threads: u32,
    simd_enabled: bool,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let asset = &input.assets[0];
    let lib_budget = to_libimg_budget(&test.budget);
    let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);
    let self_kind = if simd_enabled {
        AdapterKind::LibimgSimd
    } else {
        AdapterKind::LibimgSafe
    };

    if supports_zero_preload_tstream(&self_kind, input, test) {
        return execute_libimg_stream(
            asset_path,
            input_bytes,
            input,
            test,
            &lib_budget,
            simd_enabled,
            produce_oracle_output,
        );
    }

    if test
        .operation
        .nodes
        .iter()
        .any(|n| n.op == "range_coalesce")
    {
        let coalescer = libimg::RangeCoalescer {
            max_gap: input.transport.coalesce_max_gap_bytes,
            max_span: 4 * 1024 * 1024,
            align: 1,
        };
        let len_u64 = src_bytes;
        let mut ranges = Vec::new();
        if len_u64 > 0 {
            ranges.push(libimg::ByteRange::new(0, len_u64.min(32_768))?);
            if len_u64 > 34_816 {
                ranges.push(libimg::ByteRange::new(
                    34_816,
                    len_u64.min(65_536) - 34_816,
                )?);
            }
        }
        let spans = coalescer.plan(&ranges, Some(len_u64))?;
        let src = libimg::SliceSource::new(input_bytes);
        let metered = libimg::MeteredSource::with_budget(src, lib_budget.clone());
        let mut head = Vec::new();
        for sp in &spans {
            if sp.len > 0 {
                let mut buf = vec![0u8; usize::try_from(sp.len).unwrap_or(0)];
                let n = libimg::ByteSource::read_at(&metered, sp.offset, &mut buf)?;
                let start = usize::try_from(sp.offset).unwrap_or(0);
                let end = start.saturating_add(n);
                if end > head.len() {
                    head.resize(end, 0);
                }
                head[start..end].copy_from_slice(&buf[..n]);
            }
        }
        let report = libimg::check_container_prefix_preflight(&head, false, &lib_budget)?;
        let w = report.width.unwrap_or(asset.width);
        let h = report.height.unwrap_or(asset.height);
        let mut summary = Vec::with_capacity(8);
        summary.extend_from_slice(&w.to_le_bytes());
        summary.extend_from_slice(&h.to_le_bytes());
        let output_image = if produce_oracle_output {
            Some(OracleImage::from_u8(8, 1, 1, summary)?)
        } else {
            None
        };
        let px = u64::from(w).saturating_mul(u64::from(h));
        return Ok(WorkloadOutcome {
            output_image,
            multi_rep: None,
            sparse_mask: None,
            bomb_gate: None,
            wasm_output: None,
            subprocess_mem: None,
            serving_timing: None,
            gpu_timing: None,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
            gpu_leaked_bytes: None,
            header_ingest_bytes: Some(metered.meter().snapshot().bytes_read),
            src_pixels: px,
            dst_pixels: px,
            src_bytes,
            dst_bytes: 8,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }

    if asset.format_family == "raw" {
        return execute_raw_unpack_libimg(input_bytes, asset, &lib_budget, produce_oracle_output);
    }

    let ctx = libimg::ImgContext::new(lib_budget.clone())?.with_simd_enabled(simd_enabled);
    let decoded = ctx.decode_bytes(input_bytes)?;
    let src_pixels = u64::from(decoded.spec.width).saturating_mul(u64::from(decoded.spec.height));

    let has_native_f32_ops = test
        .operation
        .nodes
        .iter()
        .any(|n| matches!(n.op.as_str(), "opchain" | "convert_f32" | "blur"));
    let has_legacy_geom_ops = test
        .operation
        .nodes
        .iter()
        .any(|n| matches!(n.op.as_str(), "crop" | "resize"));

    if has_native_f32_ops && !has_legacy_geom_ops {
        let backend = ctx.backend();
        let rayon_exec = if threads > 1 {
            Some(libimg::RayonExecutor::new(threads as usize)?)
        } else {
            None
        };
        let seq_exec = libimg::SequentialExecutor::new();
        let w = decoded.spec.width;
        let h = decoded.spec.height;
        let mut rgba = ctx.image_to_rgba_f32(&decoded)?;
        let mut compiled_for_fusion: Option<(libimg::OpChain, libimg::CompiledOpChain)> = None;
        let pure_opchain = test
            .operation
            .nodes
            .iter()
            .all(|n| matches!(n.op.as_str(), "decode" | "opchain" | "sink_memory"));

        for node in &test.operation.nodes {
            match node.op.as_str() {
                "decode" | "sink_memory" | "convert_f32" => {}
                "opchain" => {
                    let chain = build_bench_opchain();
                    let compiled = chain.compile_with_budget(&lib_budget)?;
                    let mask =
                        libimg::Mask::new_full((w, h), libimg::AlphaPrecision::U8, &lib_budget)?;
                    let mut view = libimg::ImageViewF32Mut::new(w, h, &mut rgba)?;
                    if let Some(ref exec) = rayon_exec {
                        backend.execute_opchain_f32(&mut view, &mask, &compiled, exec)?;
                    } else {
                        backend.execute_opchain_f32(&mut view, &mask, &compiled, &seq_exec)?;
                    }
                    if pure_opchain {
                        compiled_for_fusion = Some((chain, compiled));
                    }
                }
                "blur" => {
                    let sigma = node
                        .params
                        .get("sigma")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0) as f32;
                    let op = libimg::SpatialOp::SeparableGaussian {
                        sigma,
                        border: libimg::BorderMode::Clamp,
                    };
                    let max_workers = rayon_exec
                        .as_ref()
                        .map_or(1, libimg::TileExecutor::max_workers);
                    let scratch = backend.spatial_op_scratch_bytes(w, h, &op, max_workers)?;
                    let buf_bytes = (rgba.len() as u64).saturating_mul(16);
                    let peak = buf_bytes.saturating_mul(2).saturating_add(scratch);
                    lib_budget.check_alloc_bytes(peak)?;
                    let view = libimg::ImageViewF32::new(w, h, &rgba)?;
                    let (_, _, next) = if let Some(ref exec) = rayon_exec {
                        backend.execute_spatial_op_f32_with(&view, &op, exec)?
                    } else {
                        backend.execute_spatial_op_f32_with(&view, &op, &seq_exec)?
                    };
                    rgba = next;
                }
                _ => {}
            }
        }

        let out_img = ctx.image_from_rgba_f32(decoded.spec.clone(), decoded.capabilities, &rgba)?;

        let (fusion_speedup, dram_amplification) =
            if produce_oracle_output && let Some((chain, compiled)) = compiled_for_fusion {
                let mask = libimg::Mask::new_full((w, h), libimg::AlphaPrecision::U8, &lib_budget)?;
                let base_rgba = ctx.image_to_rgba_f32(&decoded)?;
                let mut fused_ns = [0u64; 3];
                let mut unfused_ns = [0u64; 3];
                let stage_chains: Vec<libimg::CompiledOpChain> = chain
                    .ops
                    .iter()
                    .cloned()
                    .map(|op| libimg::OpChain::from_ops(vec![op])?.compile_with_budget(&lib_budget))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                for i in 0..3 {
                    let mut f_buf = base_rgba.clone();
                    let tf = Instant::now();
                    let mut view_f = libimg::ImageViewF32Mut::new(w, h, &mut f_buf)?;
                    if let Some(ref exec) = rayon_exec {
                        backend.execute_opchain_f32(&mut view_f, &mask, &compiled, exec)?;
                    } else {
                        backend.execute_opchain_f32(&mut view_f, &mask, &compiled, &seq_exec)?;
                    }
                    black_box(view_f.pixels.len());
                    fused_ns[i] = u64::try_from(tf.elapsed().as_nanos()).unwrap_or(1).max(1);

                    let mut u_buf = base_rgba.clone();
                    let tu = Instant::now();
                    let mut view_u = libimg::ImageViewF32Mut::new(w, h, &mut u_buf)?;
                    for sc in &stage_chains {
                        if let Some(ref exec) = rayon_exec {
                            backend.execute_opchain_f32(&mut view_u, &mask, sc, exec)?;
                        } else {
                            backend.execute_opchain_f32(&mut view_u, &mask, sc, &seq_exec)?;
                        }
                    }
                    black_box(view_u.pixels.len());
                    unfused_ns[i] = u64::try_from(tu.elapsed().as_nanos()).unwrap_or(1).max(1);
                }
                fused_ns.sort_unstable();
                unfused_ns.sort_unstable();
                let speedup = (unfused_ns[1] as f64) / (fused_ns[1] as f64);
                let dram_amp = compiled.stage_count().max(1) as f64;
                (Some(speedup), Some(dram_amp))
            } else {
                (None, None)
            };

        return finalize_decoded_libimg_outcome(
            out_img,
            src_pixels,
            src_bytes,
            matches!(asset.format_family.as_str(), "exr" | "hdr"),
            produce_oracle_output,
            fusion_speedup,
            dram_amplification,
        );
    }

    if has_legacy_geom_ops {
        let dyn_img = decoded_image_to_dynamic(&decoded)?;
        let had_alpha = dyn_img.color().has_alpha();
        let transformed = apply_pipeline_ops(dyn_img, &test.operation.nodes);
        let w = transformed.width();
        let h = transformed.height();
        let (channels, raw) = if had_alpha {
            (4u32, transformed.to_rgba8().into_raw())
        } else {
            (3u32, transformed.to_rgb8().into_raw())
        };
        let tracked = TrackedBuf::from_vec(raw);
        black_box(tracked.as_slice());
        let dst_pixels = u64::from(w).saturating_mul(u64::from(h));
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
        return Ok(WorkloadOutcome {
            output_image,
            multi_rep: None,
            sparse_mask: None,
            bomb_gate: None,
            wasm_output: None,
            subprocess_mem: None,
            serving_timing: None,
            gpu_timing: None,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
            gpu_leaked_bytes: None,
            header_ingest_bytes: None,
            src_pixels,
            dst_pixels,
            src_bytes,
            dst_bytes,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }

    finalize_decoded_libimg_outcome(
        decoded,
        src_pixels,
        src_bytes,
        matches!(asset.format_family.as_str(), "exr" | "hdr"),
        produce_oracle_output,
        None,
        None,
    )
}

fn decoded_image_to_dynamic(decoded: &libimg::DecodedImage) -> Result<DynamicImage> {
    let w = decoded.spec.width;
    let h = decoded.spec.height;
    match (decoded.spec.format.sample_type, decoded.spec.format.layout) {
        (libimg::SampleType::U8, libimg::ChannelLayout::Gray) => Ok(DynamicImage::ImageLuma8(
            image::GrayImage::from_raw(w, h, decoded.data.clone())
                .context("invalid Gray8 DecodedImage")?,
        )),
        (libimg::SampleType::U8, libimg::ChannelLayout::GrayAlpha) => {
            Ok(DynamicImage::ImageLumaA8(
                image::GrayAlphaImage::from_raw(w, h, decoded.data.clone())
                    .context("invalid GrayAlpha8 DecodedImage")?,
            ))
        }
        (libimg::SampleType::U8, libimg::ChannelLayout::Rgb) => Ok(DynamicImage::ImageRgb8(
            image::RgbImage::from_raw(w, h, decoded.data.clone())
                .context("invalid Rgb8 DecodedImage")?,
        )),
        (libimg::SampleType::U8, libimg::ChannelLayout::Rgba) => Ok(DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(w, h, decoded.data.clone())
                .context("invalid Rgba8 DecodedImage")?,
        )),
        _ => {
            let rgba = decoded.to_rgba_f32()?;
            let mut raw = Vec::with_capacity(rgba.len() * 4);
            for p in rgba {
                for v in p {
                    raw.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            }
            Ok(DynamicImage::ImageRgba8(
                image::RgbaImage::from_raw(w, h, raw)
                    .context("invalid fallback Rgba8 DecodedImage")?,
            ))
        }
    }
}

fn finalize_decoded_libimg_outcome(
    decoded: libimg::DecodedImage,
    src_pixels: u64,
    src_bytes: u64,
    prefer_f32_oracle: bool,
    produce_oracle_output: bool,
    fusion_speedup: Option<f64>,
    dram_amplification: Option<f64>,
) -> Result<WorkloadOutcome> {
    let w = decoded.spec.width;
    let h = decoded.spec.height;
    let dst_pixels = u64::from(w).saturating_mul(u64::from(h));
    let output_image = if produce_oracle_output {
        if prefer_f32_oracle {
            match (decoded.spec.format.sample_type, decoded.spec.format.layout) {
                (libimg::SampleType::F32, libimg::ChannelLayout::Rgb) => {
                    let f32_samples: Vec<f32> = decoded
                        .data
                        .chunks_exact(4)
                        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    Some(OracleImage::from_f32(w, h, 3, &f32_samples)?)
                }
                (libimg::SampleType::F32, libimg::ChannelLayout::Rgba) => {
                    let f32_samples: Vec<f32> = decoded
                        .data
                        .chunks_exact(4)
                        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    Some(OracleImage::from_f32(w, h, 4, &f32_samples)?)
                }
                _ => {
                    let rgba = decoded.to_rgba_f32()?;
                    let mut f32_samples = Vec::with_capacity(rgba.len().saturating_mul(4));
                    for p in rgba {
                        f32_samples.extend_from_slice(&p);
                    }
                    Some(OracleImage::from_f32(w, h, 4, &f32_samples)?)
                }
            }
        } else {
            match (decoded.spec.format.sample_type, decoded.spec.format.layout) {
                (libimg::SampleType::U8, libimg::ChannelLayout::Rgb) => {
                    Some(OracleImage::from_u8(w, h, 3, decoded.data.clone())?)
                }
                (libimg::SampleType::U8, libimg::ChannelLayout::Rgba) => {
                    Some(OracleImage::from_u8(w, h, 4, decoded.data.clone())?)
                }
                _ => {
                    let dyn_img = decoded_image_to_dynamic(&decoded)?;
                    if dyn_img.color().has_alpha() {
                        Some(OracleImage::from_u8(
                            w,
                            h,
                            4,
                            dyn_img.to_rgba8().into_raw(),
                        )?)
                    } else {
                        Some(OracleImage::from_u8(w, h, 3, dyn_img.to_rgb8().into_raw())?)
                    }
                }
            }
        }
    } else {
        None
    };
    let tracked = TrackedBuf::from_vec(decoded.data);
    black_box(tracked.as_slice());
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels,
        dst_pixels,
        src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup,
        dram_amplification,
    })
}

fn execute_zune_jpeg(
    input_bytes: &[u8],
    format_family: &str,
    test: &TestSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    if format_family != "jpeg" {
        bail!("zune-jpeg adapter only handles JPEG assets (got '{format_family}')");
    }
    let max_dim = budget.max_live_bytes.min(65535) as usize;
    let opts = zune_core::options::DecoderOptions::default()
        .set_max_width(max_dim)
        .set_max_height(max_dim);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(
        zune_core::bytestream::ZCursor::new(input_bytes),
        opts,
    );
    dec.decode_headers()
        .map_err(|e| anyhow::anyhow!("zune-jpeg header error: {e:?}"))?;
    let info = dec.info().context("missing zune-jpeg image info")?;
    let est_bytes = u64::from(info.width)
        .saturating_mul(u64::from(info.height))
        .saturating_mul(u64::from(info.components.max(1)));
    if est_bytes > budget.max_live_bytes {
        bail!(
            "zune-jpeg decoded size {} exceeds budget.max_live_bytes {}",
            est_bytes,
            budget.max_live_bytes
        );
    }
    let pixels = dec
        .decode()
        .map_err(|e| anyhow::anyhow!("zune-jpeg decode error: {e:?}"))?;

    let src_w = u32::from(info.width);
    let src_h = u32::from(info.height);
    let src_ch = u32::from(info.components.max(1));
    let src_pixels = u64::from(src_w).saturating_mul(u64::from(src_h));

    let has_post_ops = test
        .operation
        .nodes
        .iter()
        .any(|n| matches!(n.op.as_str(), "crop" | "resize" | "blur"));

    let (w, h, ch, tracked) = if has_post_ops {
        let dyn_img = match src_ch {
            1 => image::DynamicImage::ImageLuma8(
                image::GrayImage::from_raw(src_w, src_h, pixels)
                    .context("invalid zune-jpeg grayscale buffer")?,
            ),
            3 => image::DynamicImage::ImageRgb8(
                image::RgbImage::from_raw(src_w, src_h, pixels)
                    .context("invalid zune-jpeg RGB buffer")?,
            ),
            4 => image::DynamicImage::ImageRgba8(
                image::RgbaImage::from_raw(src_w, src_h, pixels)
                    .context("invalid zune-jpeg RGBA buffer")?,
            ),
            other => bail!("unsupported zune-jpeg channel count {other} for pipeline ops"),
        };
        let transformed = apply_pipeline_ops(dyn_img, &test.operation.nodes);
        let tw = transformed.width();
        let th = transformed.height();
        let (tch, raw) = match transformed.color().channel_count() {
            1 => (1u32, transformed.to_luma8().into_raw()),
            4 => (4u32, transformed.to_rgba8().into_raw()),
            _ => (3u32, transformed.to_rgb8().into_raw()),
        };
        (tw, th, tch, TrackedBuf::from_vec(raw))
    } else {
        (src_w, src_h, src_ch, TrackedBuf::from_vec(pixels))
    };

    black_box(tracked.as_slice());

    let dst_pixels = u64::from(w).saturating_mul(u64::from(h));
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        Some(OracleImage::from_u8(w, h, ch, tracked.as_slice().to_vec())?)
    } else {
        None
    };
    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels,
        dst_pixels,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

fn execute_reference_codec(
    asset_path: &Path,
    input_bytes: &[u8],
    input: &InputSpec,
    asset: &AssetSpec,
    test: &TestSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let oracle_budget;
    let effective_budget =
        if produce_oracle_output && input.transport.profile == TransportProfile::TStream {
            oracle_budget = ResourceBudget {
                max_live_bytes: budget.max_live_bytes.max(2 * 1024 * 1024 * 1024),
                max_total_bytes: budget.max_total_bytes.max(4 * 1024 * 1024 * 1024),
                max_wall_ms: budget.max_wall_ms.max(120_000),
                ..budget.clone()
            };
            &oracle_budget
        } else {
            budget
        };
    if test
        .operation
        .nodes
        .iter()
        .any(|n| n.op == "range_coalesce")
    {
        let lib_budget = to_libimg_budget(effective_budget);
        let report = libimg::check_container_prefix_preflight(input_bytes, false, &lib_budget)?;
        let w = report.width.unwrap_or(asset.width);
        let h = report.height.unwrap_or(asset.height);
        let mut summary = Vec::with_capacity(8);
        summary.extend_from_slice(&w.to_le_bytes());
        summary.extend_from_slice(&h.to_le_bytes());
        let output_image = if produce_oracle_output {
            Some(OracleImage::from_u8(8, 1, 1, summary)?)
        } else {
            None
        };
        let px = u64::from(w).saturating_mul(u64::from(h));
        return Ok(WorkloadOutcome {
            output_image,
            multi_rep: None,
            sparse_mask: None,
            bomb_gate: None,
            wasm_output: None,
            subprocess_mem: None,
            serving_timing: None,
            gpu_timing: None,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
            gpu_leaked_bytes: None,
            header_ingest_bytes: None,
            src_pixels: px,
            dst_pixels: px,
            src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
            dst_bytes: 8,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }
    if test
        .operation
        .nodes
        .iter()
        .any(|n| n.op == "opchain" || n.op == "stream_opchain")
        && !test
            .operation
            .nodes
            .iter()
            .any(|n| matches!(n.op.as_str(), "crop" | "resize" | "blur"))
    {
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(effective_budget.max_live_bytes);
        let (decoded, effective_src_bytes) =
            if input.transport.profile == TransportProfile::TStream && input_bytes.is_empty() {
                let meta_len = fs::metadata(asset_path)
                    .with_context(|| format!("stating asset {}", asset_path.display()))?
                    .len();
                let file = fs::File::open(asset_path).with_context(|| {
                    format!(
                        "opening asset {} for reference opchain",
                        asset_path.display()
                    )
                })?;
                let mut reader = image::ImageReader::new(BufReader::with_capacity(65_536, file))
                    .with_guessed_format()
                    .context("guessing image format for reference opchain stream")?;
                reader.limits(limits);
                (
                    reader
                        .decode()
                        .context("reference opchain stream decode failed")?,
                    meta_len,
                )
            } else {
                let mut reader = image::ImageReader::new(Cursor::new(input_bytes))
                    .with_guessed_format()
                    .context("guessing image format for reference opchain")?;
                reader.limits(limits);
                (
                    reader.decode().context("reference opchain decode failed")?,
                    u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
                )
            };
        let w = decoded.width();
        let h = decoded.height();
        let has_alpha = decoded.color().has_alpha();
        let chain = build_bench_opchain();
        if matches!(asset.format_family.as_str(), "exr" | "hdr") {
            let rgba_f32 = decoded.to_rgba32f().into_raw();
            let mut out_f32 = Vec::with_capacity(rgba_f32.len());
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
                    let px = [
                        rgba_f32[idx],
                        rgba_f32[idx + 1],
                        rgba_f32[idx + 2],
                        rgba_f32[idx + 3],
                    ];
                    let out_px = chain.eval_unfused_pixel(x, y, px)?;
                    out_f32.extend_from_slice(&out_px);
                }
            }
            let mut raw_bytes = Vec::with_capacity(out_f32.len().saturating_mul(4));
            for &v in &out_f32 {
                raw_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let tracked = TrackedBuf::from_vec(raw_bytes);
            black_box(tracked.as_slice());
            let px_total = u64::from(w).saturating_mul(u64::from(h));
            let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
            let output_image = if produce_oracle_output {
                Some(OracleImage::from_f32(w, h, 4, &out_f32)?)
            } else {
                None
            };
            return Ok(WorkloadOutcome {
                output_image,
                multi_rep: None,
                sparse_mask: None,
                bomb_gate: None,
                wasm_output: None,
                subprocess_mem: None,
                serving_timing: None,
                gpu_timing: None,
                vram_peak_bytes: None,
                h2d_bytes: None,
                d2h_bytes: None,
                gpu_leaked_bytes: None,
                header_ingest_bytes: None,
                src_pixels: px_total,
                dst_pixels: px_total,
                src_bytes: effective_src_bytes,
                dst_bytes,
                temp_disk_bytes: 0,
                fusion_speedup: None,
                dram_amplification: None,
            });
        }
        let rgba = decoded.to_rgba8().into_raw();
        let mut out_raw = Vec::with_capacity(if has_alpha {
            (w as usize) * (h as usize) * 4
        } else {
            (w as usize) * (h as usize) * 3
        });
        for y in 0..h {
            for x in 0..w {
                let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
                let px = [
                    f32::from(rgba[idx]) / 255.0,
                    f32::from(rgba[idx + 1]) / 255.0,
                    f32::from(rgba[idx + 2]) / 255.0,
                    f32::from(rgba[idx + 3]) / 255.0,
                ];
                let out_px = chain.eval_unfused_pixel(x, y, px)?;
                out_raw.push((out_px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
                out_raw.push((out_px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
                out_raw.push((out_px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
                if has_alpha {
                    out_raw.push((out_px[3].clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            }
        }
        let channels = if has_alpha { 4u32 } else { 3u32 };
        let tracked = TrackedBuf::from_vec(out_raw);
        black_box(tracked.as_slice());
        let px_total = u64::from(w).saturating_mul(u64::from(h));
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
        return Ok(WorkloadOutcome {
            output_image,
            multi_rep: None,
            sparse_mask: None,
            bomb_gate: None,
            wasm_output: None,
            subprocess_mem: None,
            serving_timing: None,
            gpu_timing: None,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
            gpu_leaked_bytes: None,
            header_ingest_bytes: None,
            src_pixels: px_total,
            dst_pixels: px_total,
            src_bytes: effective_src_bytes,
            dst_bytes,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }
    if asset.format_family == "raw" {
        return execute_raw_unpack(
            input_bytes,
            asset.width,
            asset.height,
            asset.channels,
            produce_oracle_output,
        );
    }
    if asset.format_family == "dng" {
        return execute_reference_dng_develop_f64(
            input_bytes,
            effective_budget,
            produce_oracle_output,
        );
    }
    if asset.format_family == "avif" {
        // `image` 0.25 has no pure-Rust AVIF decoder enabled in this workspace;
        // decode via `libimg::decode_avif` (backed by `fabric_av1`) for determinism checks.
        let lib_budget = to_libimg_budget(effective_budget);
        let decoded = libimg::decode_avif(input_bytes, &lib_budget)?;
        let src_pixels =
            u64::from(decoded.spec.width).saturating_mul(u64::from(decoded.spec.height));
        let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);
        return finalize_decoded_libimg_outcome(
            decoded,
            src_pixels,
            src_bytes,
            false,
            produce_oracle_output,
            None,
            None,
        );
    }
    // Use image-rs with strict limits as canonical reference decoder + DAG evaluator.
    execute_image_rs(
        asset_path,
        input_bytes,
        input,
        asset,
        test,
        effective_budget,
        produce_oracle_output,
    )
}

fn execute_raw_unpack(
    input_bytes: &[u8],
    width: u32,
    height: u32,
    channels: u32,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(channels.max(1) as usize);
    let mut out = vec![0u8; expected];
    let n = input_bytes.len().min(expected);
    out[..n].copy_from_slice(&input_bytes[..n]);
    let tracked = TrackedBuf::from_vec(out);
    black_box(tracked.as_slice());

    let px = u64::from(width).saturating_mul(u64::from(height));
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        Some(OracleImage::from_u8(
            width,
            height,
            channels.max(1),
            tracked.as_slice().to_vec(),
        )?)
    } else {
        None
    };

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

fn execute_raw_unpack_libimg(
    input_bytes: &[u8],
    asset: &AssetSpec,
    budget: &libimg::ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let w = asset.width;
    let h = asset.height;
    let pattern = match asset.cfa_pattern.as_deref() {
        Some("bggr") => libimg::CfaPattern::Bggr,
        Some("gbrg") => libimg::CfaPattern::Gbrg,
        Some("grbg") => libimg::CfaPattern::Grbg,
        _ => libimg::CfaPattern::Rggb,
    };

    let variant_lc = asset.format_variant.to_ascii_lowercase();
    let is_u8_fixture = input_bytes.len() == (w as usize).saturating_mul(h as usize);
    let decoded = if is_u8_fixture {
        let mut widened = Vec::with_capacity(input_bytes.len().saturating_mul(2));
        for &b in input_bytes {
            widened.push(b);
            widened.push(0);
        }
        libimg::unpack_raw_bayer(
            &widened,
            libimg::RawUnpackParams {
                width: w,
                height: h,
                pattern,
                pack: libimg::RawPackFormat::Unpacked16Le { bit_depth: 8 },
                row_stride_bytes: None,
            },
            budget,
        )?
    } else {
        let pack = if variant_lc.contains("packed12_be") {
            libimg::RawPackFormat::Packed12Be
        } else if variant_lc.contains("packed12") {
            libimg::RawPackFormat::Packed12Le
        } else if variant_lc.contains("packed14_be") {
            libimg::RawPackFormat::Packed14Be
        } else if variant_lc.contains("packed14") {
            libimg::RawPackFormat::Packed14Le
        } else if variant_lc.contains("16_be") {
            libimg::RawPackFormat::Unpacked16Be { bit_depth: 16 }
        } else {
            libimg::RawPackFormat::Unpacked16Le { bit_depth: 16 }
        };
        libimg::unpack_raw_bayer(
            input_bytes,
            libimg::RawUnpackParams {
                width: w,
                height: h,
                pattern,
                pack,
                row_stride_bytes: None,
            },
            budget,
        )?
    };

    let tracked = TrackedBuf::from_vec(decoded.data);
    black_box(tracked.as_slice());

    let px = u64::from(w).saturating_mul(u64::from(h));
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        if is_u8_fixture {
            let low_bytes: Vec<u8> = tracked.as_slice().chunks_exact(2).map(|c| c[0]).collect();
            Some(OracleImage::from_u8(w, h, 1, low_bytes)?)
        } else {
            let scale = 1.0f32
                / f32::from(
                    (1u32 << decoded.spec.format.bit_depth.bits()).saturating_sub(1) as u16,
                );
            let f32_samples: Vec<f32> = tracked
                .as_slice()
                .chunks_exact(2)
                .map(|c| f32::from(u16::from_le_bytes([c[0], c[1]])) * scale)
                .collect();
            Some(OracleImage::from_f32(w, h, 1, &f32_samples)?)
        }
    } else {
        None
    };

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

fn resolve_camera_profile_from_tuning(
    binary: &BinarySpec,
) -> Result<Option<libimg::raw::CameraProfile>> {
    let mut reg = libimg::raw::CameraRegistry::with_builtin_defaults()?;
    if let Some(dir_rel) = binary
        .runtime_tuning
        .get("cameras_config")
        .and_then(|v| v.as_str())
    {
        validate_rel_path(dir_rel, "runtime_tuning.cameras_config")?;
        let ws_root = crate::wasm_runner::find_workspace_root()?;
        let cam_dir = ws_root.join(dir_rel);
        if !cam_dir.is_dir() {
            bail!(
                "runtime_tuning.cameras_config '{}' does not exist at {}",
                dir_rel,
                cam_dir.display()
            );
        }
        reg.load_dir(&cam_dir)
            .with_context(|| format!("loading CameraRegistry from {}", cam_dir.display()))?;
    }

    let Some(raw) = binary
        .runtime_tuning
        .get("camera_profile")
        .and_then(|v| v.as_str())
    else {
        return Ok(None);
    };
    if let Some(found) = reg.get(raw) {
        return Ok(Some(found.clone()));
    }
    if raw.eq_ignore_ascii_case("srgb") || raw.eq_ignore_ascii_case("identity") {
        return Ok(Some(libimg::raw::CameraProfile {
            id: "srgb_identity".to_string(),
            make: "libimg".to_string(),
            model: "sRGB-Identity".to_string(),
            unique_camera_model: None,
            cfa_pattern: libimg::CfaPattern::Rggb,
            bit_depth: 16,
            black_level: [0.0; 4],
            white_level: [65535.0; 4],
            as_shot_neutral: [1.0, 1.0, 1.0],
            calibration_illuminant1: 21,
            color_matrix_1: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }));
    }
    bail!("unknown runtime_tuning.camera_profile '{raw}' in CameraRegistry")
}

fn execute_libimg_raw(
    input_bytes: &[u8],
    binary: &BinarySpec,
    asset: &AssetSpec,
    test: &TestSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let lib_budget = to_libimg_budget(budget);
    let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);

    if asset.format_family == "dng" {
        let dng = libimg::raw::decode_dng(input_bytes, &lib_budget)?;
        let w = dng.mosaic.width();
        let h = dng.mosaic.height();
        let px = u64::from(w).saturating_mul(u64::from(h));
        let wants_unpack_only = test.operation.nodes.iter().any(|n| n.op == "raw_unpack")
            && !test
                .operation
                .nodes
                .iter()
                .any(|n| matches!(n.op.as_str(), "raw_develop" | "demosaic"));
        if wants_unpack_only {
            let mut f32_samples = Vec::with_capacity(dng.mosaic.samples.len());
            let denom = f32::from(((1u32 << dng.mosaic.bit_depth().bits().min(16)) - 1) as u16);
            for &s in &dng.mosaic.samples {
                f32_samples.push(f32::from(s) / denom.max(1.0));
            }
            let tracked =
                TrackedBuf::from_vec(f32_samples.iter().flat_map(|v| v.to_le_bytes()).collect());
            black_box(tracked.as_slice());
            let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
            let output_image = if produce_oracle_output {
                Some(OracleImage::from_f32(w, h, 1, &f32_samples)?)
            } else {
                None
            };
            return Ok(WorkloadOutcome {
                output_image,
                multi_rep: None,
                sparse_mask: None,
                bomb_gate: None,
                wasm_output: None,
                subprocess_mem: None,
                serving_timing: None,
                gpu_timing: None,
                vram_peak_bytes: None,
                h2d_bytes: None,
                d2h_bytes: None,
                gpu_leaked_bytes: None,
                header_ingest_bytes: None,
                src_pixels: px,
                dst_pixels: px,
                src_bytes,
                dst_bytes,
                temp_disk_bytes: 0,
                fusion_speedup: None,
                dram_amplification: None,
            });
        }
        let fallback_profile = resolve_camera_profile_from_tuning(binary)?;
        let mut params = libimg::raw::DevelopParams::from_dng_metadata(
            &dng.metadata,
            fallback_profile.as_ref(),
        )?;
        if test
            .operation
            .nodes
            .iter()
            .any(|n| n.params.get("algorithm").and_then(|v| v.as_str()) == Some("bilinear"))
        {
            params.algorithm = libimg::raw::DemosaicAlgorithm::Bilinear;
        }
        let pixels = libimg::raw::develop_raw_pixels(&dng.mosaic, &params, &lib_budget)?;
        let mut f32_samples = Vec::with_capacity(pixels.len().saturating_mul(4));
        for p in pixels {
            f32_samples.extend_from_slice(&p);
        }
        let mut raw_bytes = Vec::with_capacity(f32_samples.len().saturating_mul(4));
        for &v in &f32_samples {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let tracked = TrackedBuf::from_vec(raw_bytes);
        black_box(tracked.as_slice());
        let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
        let output_image = if produce_oracle_output {
            Some(OracleImage::from_f32(w, h, 4, &f32_samples)?)
        } else {
            None
        };
        return Ok(WorkloadOutcome {
            output_image,
            multi_rep: None,
            sparse_mask: None,
            bomb_gate: None,
            wasm_output: None,
            subprocess_mem: None,
            serving_timing: None,
            gpu_timing: None,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
            gpu_leaked_bytes: None,
            header_ingest_bytes: None,
            src_pixels: px,
            dst_pixels: px,
            src_bytes,
            dst_bytes,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }

    execute_raw_unpack_libimg(input_bytes, asset, &lib_budget, produce_oracle_output)
}

/// f64-precision reference DNG develop oracle (verifies f32-vs-f64 linearization + MHC demosaic parity).
fn execute_reference_dng_develop_f64(
    input_bytes: &[u8],
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let lib_budget = to_libimg_budget(budget);
    let dng = libimg::raw::decode_dng(input_bytes, &lib_budget)?;
    let params = libimg::raw::DevelopParams::from_dng_metadata(&dng.metadata, None)?;
    let w = dng.mosaic.width() as usize;
    let h = dng.mosaic.height() as usize;
    let pattern = dng.mosaic.pattern()?;

    let wb_gains = [
        1.0f64 / f64::from(params.as_shot_neutral[0]),
        1.0f64 / f64::from(params.as_shot_neutral[1]),
        1.0f64 / f64::from(params.as_shot_neutral[2]),
    ];
    let cam_wb_to_srgb_f32 =
        libimg::raw::camera_wb_to_linear_srgb(&params.color_matrix_1, params.as_shot_neutral)?;
    let cam_wb_to_srgb = [
        [
            f64::from(cam_wb_to_srgb_f32[0][0]),
            f64::from(cam_wb_to_srgb_f32[0][1]),
            f64::from(cam_wb_to_srgb_f32[0][2]),
        ],
        [
            f64::from(cam_wb_to_srgb_f32[1][0]),
            f64::from(cam_wb_to_srgb_f32[1][1]),
            f64::from(cam_wb_to_srgb_f32[1][2]),
        ],
        [
            f64::from(cam_wb_to_srgb_f32[2][0]),
            f64::from(cam_wb_to_srgb_f32[2][1]),
            f64::from(cam_wb_to_srgb_f32[2][2]),
        ],
    ];

    let mut norm = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let phase = ((y & 1) << 1) | (x & 1);
            let ch = libimg::raw::bayer_channel_at(pattern, x as u32, y as u32)?;
            let raw = f64::from(dng.mosaic.samples[y * w + x]);
            let black = f64::from(params.black_level[phase]);
            let white = f64::from(params.white_level[phase]);
            let lin = ((raw - black) / (white - black)).max(0.0);
            norm.push(lin * wb_gains[ch.rgb_index()]);
        }
    }

    let sample = |ix: isize, iy: isize| -> f64 {
        let mirror2 = |idx: isize, len: usize| -> usize {
            if idx < 0 {
                (idx + 2).clamp(0, (len - 1) as isize) as usize
            } else if idx >= len as isize {
                (idx - 2).clamp(0, (len - 1) as isize) as usize
            } else {
                idx as usize
            }
        };
        let cx = mirror2(ix, w);
        let cy = mirror2(iy, h);
        norm[cy * w + cx]
    };

    let mut out_f32 = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let xi = x as isize;
            let yi = y as isize;
            let c = sample(xi, yi);
            let ch = libimg::raw::bayer_channel_at(pattern, x as u32, y as u32)?;
            let (r, g, b) = match ch {
                libimg::raw::CfaChannel::Red => {
                    let g_val = (4.0 * c
                        + 2.0
                            * (sample(xi - 1, yi)
                                + sample(xi + 1, yi)
                                + sample(xi, yi - 1)
                                + sample(xi, yi + 1))
                        - (sample(xi - 2, yi)
                            + sample(xi + 2, yi)
                            + sample(xi, yi - 2)
                            + sample(xi, yi + 2)))
                        / 8.0;
                    let b_val = (6.0 * c
                        + 2.0
                            * (sample(xi - 1, yi - 1)
                                + sample(xi + 1, yi - 1)
                                + sample(xi - 1, yi + 1)
                                + sample(xi + 1, yi + 1))
                        - 1.5
                            * (sample(xi - 2, yi)
                                + sample(xi + 2, yi)
                                + sample(xi, yi - 2)
                                + sample(xi, yi + 2)))
                        / 8.0;
                    (c, g_val, b_val)
                }
                libimg::raw::CfaChannel::Blue => {
                    let g_val = (4.0 * c
                        + 2.0
                            * (sample(xi - 1, yi)
                                + sample(xi + 1, yi)
                                + sample(xi, yi - 1)
                                + sample(xi, yi + 1))
                        - (sample(xi - 2, yi)
                            + sample(xi + 2, yi)
                            + sample(xi, yi - 2)
                            + sample(xi, yi + 2)))
                        / 8.0;
                    let r_val = (6.0 * c
                        + 2.0
                            * (sample(xi - 1, yi - 1)
                                + sample(xi + 1, yi - 1)
                                + sample(xi - 1, yi + 1)
                                + sample(xi + 1, yi + 1))
                        - 1.5
                            * (sample(xi - 2, yi)
                                + sample(xi + 2, yi)
                                + sample(xi, yi - 2)
                                + sample(xi, yi + 2)))
                        / 8.0;
                    (r_val, g_val, c)
                }
                libimg::raw::CfaChannel::GreenOnRedRow => {
                    let r_val = (5.0 * c + 4.0 * (sample(xi - 1, yi) + sample(xi + 1, yi))
                        - (sample(xi - 1, yi - 1)
                            + sample(xi + 1, yi - 1)
                            + sample(xi - 1, yi + 1)
                            + sample(xi + 1, yi + 1)
                            + sample(xi - 2, yi)
                            + sample(xi + 2, yi))
                        + 0.5 * (sample(xi, yi - 2) + sample(xi, yi + 2)))
                        / 8.0;
                    let b_val = (5.0 * c + 4.0 * (sample(xi, yi - 1) + sample(xi, yi + 1))
                        - (sample(xi - 1, yi - 1)
                            + sample(xi + 1, yi - 1)
                            + sample(xi - 1, yi + 1)
                            + sample(xi + 1, yi + 1)
                            + sample(xi, yi - 2)
                            + sample(xi, yi + 2))
                        + 0.5 * (sample(xi - 2, yi) + sample(xi + 2, yi)))
                        / 8.0;
                    (r_val, c, b_val)
                }
                libimg::raw::CfaChannel::GreenOnBlueRow => {
                    let b_val = (5.0 * c + 4.0 * (sample(xi - 1, yi) + sample(xi + 1, yi))
                        - (sample(xi - 1, yi - 1)
                            + sample(xi + 1, yi - 1)
                            + sample(xi - 1, yi + 1)
                            + sample(xi + 1, yi + 1)
                            + sample(xi - 2, yi)
                            + sample(xi + 2, yi))
                        + 0.5 * (sample(xi, yi - 2) + sample(xi, yi + 2)))
                        / 8.0;
                    let r_val = (5.0 * c + 4.0 * (sample(xi, yi - 1) + sample(xi, yi + 1))
                        - (sample(xi - 1, yi - 1)
                            + sample(xi + 1, yi - 1)
                            + sample(xi - 1, yi + 1)
                            + sample(xi + 1, yi + 1)
                            + sample(xi, yi - 2)
                            + sample(xi, yi + 2))
                        + 0.5 * (sample(xi - 2, yi) + sample(xi + 2, yi)))
                        / 8.0;
                    (r_val, c, b_val)
                }
            };
            let (mut sr, mut sg, mut sb) = if (r - g).abs() < 1e-12 && (g - b).abs() < 1e-12 {
                (r, r, r)
            } else {
                (
                    cam_wb_to_srgb[0][0] * r + cam_wb_to_srgb[0][1] * g + cam_wb_to_srgb[0][2] * b,
                    cam_wb_to_srgb[1][0] * r + cam_wb_to_srgb[1][1] * g + cam_wb_to_srgb[1][2] * b,
                    cam_wb_to_srgb[2][0] * r + cam_wb_to_srgb[2][1] * g + cam_wb_to_srgb[2][2] * b,
                )
            };
            if params.clamp_output {
                sr = sr.clamp(0.0, 1.0);
                sg = sg.clamp(0.0, 1.0);
                sb = sb.clamp(0.0, 1.0);
            }
            out_f32.push(sr as f32);
            out_f32.push(sg as f32);
            out_f32.push(sb as f32);
            out_f32.push(1.0);
        }
    }

    let px = u64::try_from(w * h).unwrap_or(u64::MAX);
    let dst_bytes = u64::try_from(out_f32.len().saturating_mul(4)).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        Some(OracleImage::from_f32(w as u32, h as u32, 4, &out_f32)?)
    } else {
        None
    };
    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

fn agent_context_for_budget(
    lib_budget: &libimg::ResourceBudget,
) -> Result<libimg_agent::AgentContext> {
    libimg_agent::AgentContext::new(lib_budget.clone())
        .map_err(|e| anyhow::anyhow!("invalid libimg-agent resource budget: {e}"))
}

fn build_agent_dag_doc(nodes: &[DagNodeSpec]) -> libimg_agent::DagDocument {
    let mut dag_nodes = Vec::new();
    for (idx, n) in nodes.iter().enumerate() {
        if matches!(
            n.op.as_str(),
            "decode"
                | "sink_memory"
                | "agent_probe"
                | "probe"
                | "agent_dry_run"
                | "dry_run"
                | "agent_serve"
                | "serve_queue"
        ) {
            continue;
        }
        dag_nodes.push(libimg_agent::DagNodeSpec {
            id: if n.id.is_empty() {
                format!("n{idx}")
            } else {
                n.id.clone()
            },
            op: n.op.clone(),
            inputs: vec![],
            params: n.params.clone(),
        });
    }
    libimg_agent::DagDocument {
        version: libimg_agent::DAG_SCHEMA_VERSION.to_string(),
        name: None,
        source: None,
        nodes: dag_nodes,
        sink: None,
        mask: None,
    }
}

fn execute_libimg_agent(
    input_bytes: &[u8],
    input: &InputSpec,
    test: &TestSpec,
    budget: &ResourceBudget,
    threads: u32,
    worker_pool_m: u32,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let asset = &input.assets[0];
    let lib_budget = to_libimg_budget(budget);
    let ctx = agent_context_for_budget(&lib_budget)?;
    let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);

    let probe = libimg_agent::probe_bytes(input_bytes, &ctx)
        .map_err(|e| anyhow::anyhow!("libimg-agent probe failed: {e}"))?;
    let ingest_bytes = probe.bytes_read;

    let wants_probe_only = test
        .operation
        .nodes
        .iter()
        .any(|n| matches!(n.op.as_str(), "agent_probe" | "probe"));
    if wants_probe_only {
        let w = probe.width.unwrap_or(asset.width);
        let h = probe.height.unwrap_or(asset.height);
        let mut summary = Vec::with_capacity(8);
        summary.extend_from_slice(&w.to_le_bytes());
        summary.extend_from_slice(&h.to_le_bytes());
        let output_image = if produce_oracle_output {
            Some(OracleImage::from_u8(8, 1, 1, summary)?)
        } else {
            None
        };
        let px = u64::from(w).saturating_mul(u64::from(h));
        return Ok(WorkloadOutcome {
            output_image,
            multi_rep: None,
            sparse_mask: None,
            bomb_gate: None,
            wasm_output: None,
            subprocess_mem: None,
            serving_timing: None,
            gpu_timing: None,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
            gpu_leaked_bytes: None,
            header_ingest_bytes: Some(ingest_bytes),
            src_pixels: px,
            dst_pixels: px,
            src_bytes,
            dst_bytes: 8,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }

    let dag_doc = build_agent_dag_doc(&test.operation.nodes);
    let plan = libimg_agent::dry_run_bytes(&dag_doc, Some(input_bytes), &ctx)
        .map_err(|e| anyhow::anyhow!("libimg-agent dry_run failed: {e}"))?;
    if !plan.verdict.is_pass() {
        bail!(
            "libimg-agent dry_run rejected plan: {:?}",
            plan.verdict.first_error()
        );
    }

    let wants_dry_run_only = test
        .operation
        .nodes
        .iter()
        .any(|n| matches!(n.op.as_str(), "agent_dry_run" | "dry_run"));
    if wants_dry_run_only {
        let w = probe.width.unwrap_or(asset.width);
        let h = probe.height.unwrap_or(asset.height);
        let mut summary = Vec::with_capacity(8);
        summary.extend_from_slice(&w.to_le_bytes());
        summary.extend_from_slice(&h.to_le_bytes());
        let output_image = if produce_oracle_output {
            Some(OracleImage::from_u8(8, 1, 1, summary)?)
        } else {
            None
        };
        let px = u64::from(w).saturating_mul(u64::from(h));
        return Ok(WorkloadOutcome {
            output_image,
            multi_rep: None,
            sparse_mask: None,
            bomb_gate: None,
            wasm_output: None,
            subprocess_mem: None,
            serving_timing: None,
            gpu_timing: None,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
            gpu_leaked_bytes: None,
            header_ingest_bytes: Some(ingest_bytes),
            src_pixels: px,
            dst_pixels: px,
            src_bytes,
            dst_bytes: 8,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }

    let is_serving = test
        .operation
        .nodes
        .iter()
        .any(|n| matches!(n.op.as_str(), "agent_serve" | "serve_queue"))
        || worker_pool_m > 1;
    if is_serving {
        let workers = worker_pool_m.clamp(1, 16) as usize;
        let requests = (workers * 2).max(4);
        let t_serve = Instant::now();
        let queue = Arc::new(Mutex::new((0..requests).collect::<VecDeque<usize>>()));
        let lock_wait_ns_vec = Arc::new(Mutex::new(Vec::with_capacity(requests)));
        let err_vec = Arc::new(Mutex::new(Vec::new()));
        let img_ctx = libimg::ImgContext::new(lib_budget.clone())?;
        let has_dag_ops = !dag_doc.nodes.is_empty();
        std::thread::scope(|s| {
            for _ in 0..workers {
                let q = Arc::clone(&queue);
                let waits = Arc::clone(&lock_wait_ns_vec);
                let errs = Arc::clone(&err_vec);
                let ic = &img_ctx;
                let ag_ctx = &ctx;
                let d_doc = &dag_doc;
                s.spawn(move || {
                    loop {
                        let t_lock = Instant::now();
                        let next_item = {
                            let mut guard = q.lock().unwrap_or_else(|e| e.into_inner());
                            guard.pop_front()
                        };
                        let lock_wait_ns = u64::try_from(t_lock.elapsed().as_nanos()).unwrap_or(0);
                        let Some(_) = next_item else {
                            break;
                        };
                        {
                            let mut wguard = waits.lock().unwrap_or_else(|e| e.into_inner());
                            wguard.push(lock_wait_ns);
                        }
                        let req_res: Result<()> = if has_dag_ops {
                            libimg_agent::dry_run_bytes(d_doc, Some(input_bytes), ag_ctx)
                                .map_err(|e| anyhow::anyhow!("agent dry_run: {e}"))
                                .and_then(|plan| {
                                    if !plan.verdict.is_pass() {
                                        bail!("agent dry_run verdict failed");
                                    }
                                    execute_libimg_with_simd(
                                        Path::new(""),
                                        input_bytes,
                                        input,
                                        test,
                                        threads.max(1),
                                        false,
                                        false,
                                    )
                                    .map(|_| ())
                                })
                        } else {
                            ic.decode_bytes(input_bytes).map(|_| ()).map_err(Into::into)
                        };
                        if let Err(e) = req_res {
                            let mut eguard = errs.lock().unwrap_or_else(|e| e.into_inner());
                            eguard.push(e.to_string());
                        }
                    }
                });
            }
        });
        let errs = err_vec.lock().unwrap_or_else(|e| e.into_inner());
        let err_count = errs.len();
        if err_count == requests
            && let Some(first_err) = errs.first()
        {
            bail!("all {requests} libimg-agent serving requests failed: {first_err}");
        }
        let total_serve_ns = u64::try_from(t_serve.elapsed().as_nanos())
            .unwrap_or(1)
            .max(1);
        let mut waits = lock_wait_ns_vec.lock().unwrap_or_else(|e| e.into_inner());
        waits.sort_unstable();
        let median_wait = waits.get(waits.len() / 2).copied().unwrap_or(0);
        let decoded = img_ctx.decode_bytes(input_bytes)?;
        let src_pixels =
            u64::from(decoded.spec.width).saturating_mul(u64::from(decoded.spec.height));
        let mut out = finalize_decoded_libimg_outcome(
            decoded,
            src_pixels,
            src_bytes,
            matches!(asset.format_family.as_str(), "exr" | "hdr"),
            produce_oracle_output,
            None,
            None,
        )?;
        let total_serve_s = (total_serve_ns as f64) / 1e9;
        let ok_reqs = requests.saturating_sub(err_count);
        let req_per_s = (requests as f64) / total_serve_s.max(1e-9);
        let goodput_mp_s = ((src_pixels as f64) * (ok_reqs as f64) / 1e6) / total_serve_s.max(1e-9);
        let error_rate = (err_count as f64) / (requests as f64);
        out.serving_timing = Some(ServingTimingMetrics {
            req_per_s,
            goodput_mp_s,
            error_rate,
            lock_wait_ns: median_wait,
        });
        out.header_ingest_bytes = Some(ingest_bytes);
        return Ok(out);
    }

    let img_ctx = libimg::ImgContext::new(lib_budget.clone())?;
    let decoded = img_ctx.decode_bytes(input_bytes)?;
    let src_pixels = u64::from(decoded.spec.width).saturating_mul(u64::from(decoded.spec.height));
    let _ = threads;
    let mut out = finalize_decoded_libimg_outcome(
        decoded,
        src_pixels,
        src_bytes,
        matches!(asset.format_family.as_str(), "exr" | "hdr"),
        produce_oracle_output,
        None,
        None,
    )?;
    out.header_ingest_bytes = Some(ingest_bytes);
    Ok(out)
}

struct SubprocessWorkloadReq<'a> {
    executable: &'a Path,
    template_args: &'a [String],
    library_name: &'a str,
    env_overrides: &'a BTreeMap<String, String>,
    asset_path: &'a Path,
    asset: &'a libimg_bench_schema::AssetSpec,
    src_pixels: u64,
    src_bytes: u64,
    threads: u32,
    budget: &'a ResourceBudget,
    produce_oracle_output: bool,
}

fn execute_subprocess_cli(req: SubprocessWorkloadReq<'_>) -> Result<WorkloadOutcome> {
    let SubprocessWorkloadReq {
        executable,
        template_args,
        library_name,
        env_overrides,
        asset_path,
        asset,
        src_pixels,
        src_bytes,
        threads,
        budget,
        produce_oracle_output,
    } = req;
    let tmp_dir = tempfile::tempdir()?;
    let out_file = tmp_dir.path().join(if asset.channels == 4 {
        "out.pam"
    } else {
        "out.ppm"
    });
    let args = build_subprocess_args_for_asset(
        template_args,
        library_name,
        asset_path,
        &out_file,
        asset,
        threads,
    )?;
    let envs = build_subprocess_env(env_overrides, library_name, threads);
    let timeout = Duration::from_millis(budget.max_wall_ms.max(500));

    let sub = run_subprocess_with_memory_probe(executable, &args, &envs, timeout)?;
    if !sub.status.success() {
        bail!(
            "subprocess {} failed ({}): {}",
            executable.display(),
            sub.status,
            String::from_utf8_lossy(&sub.stderr).trim()
        );
    }

    let (dst_bytes, output_image) = if out_file.is_file() {
        let raw = fs::read(&out_file)?;
        let len = u64::try_from(raw.len()).unwrap_or(u64::MAX);
        let img = if produce_oracle_output {
            Some(decode_ppm_oracle(&raw).with_context(|| {
                format!("decoding subprocess oracle output {}", out_file.display())
            })?)
        } else {
            None
        };
        (len, img)
    } else {
        (
            src_pixels.saturating_mul(u64::from(asset.channels.max(1))),
            None,
        )
    };

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: Some(sub.mem),
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels,
        dst_pixels: src_pixels,
        src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

fn decode_ppm_oracle(raw: &[u8]) -> Result<OracleImage> {
    if raw.starts_with(b"P7\n") || raw.starts_with(b"P7\r\n") {
        return decode_pam_p7_oracle(raw);
    }
    let img = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()?
        .decode()?;
    match img {
        DynamicImage::ImageLuma8(g) => OracleImage::from_u8(g.width(), g.height(), 1, g.into_raw()),
        DynamicImage::ImageRgba8(rgba) => {
            OracleImage::from_u8(rgba.width(), rgba.height(), 4, rgba.into_raw())
        }
        other => {
            let rgb = other.to_rgb8();
            OracleImage::from_u8(rgb.width(), rgb.height(), 3, rgb.into_raw())
        }
    }
}

fn decode_pam_p7_oracle(raw: &[u8]) -> Result<OracleImage> {
    let endhdr = raw
        .windows(7)
        .position(|w| w == b"ENDHDR\n")
        .ok_or_else(|| anyhow::anyhow!("PAM P7 output missing ENDHDR"))?;
    let header_str = std::str::from_utf8(&raw[..endhdr]).context("non-UTF8 PAM header")?;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 0u32;
    let mut maxval = 0u32;
    for line in header_str.lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("WIDTH") => {
                width = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            Some("HEIGHT") => {
                height = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            Some("DEPTH") => {
                depth = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            Some("MAXVAL") => {
                maxval = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            _ => {}
        }
    }
    if width == 0 || height == 0 || !(1..=4).contains(&depth) || maxval != 255 {
        bail!("unsupported PAM P7 header: {width}x{height} depth={depth} maxval={maxval}");
    }
    let payload = &raw[endhdr + 7..];
    OracleImage::from_u8(width, height, depth, payload.to_vec())
}

/// Build strict argv-only command arguments with validated placeholder substitution (zero shell).
pub fn build_subprocess_args(
    template_args: &[String],
    library_name: &str,
    input_path: &Path,
    output_path: &Path,
    width: u32,
    height: u32,
    threads: u32,
) -> Result<Vec<String>> {
    build_subprocess_args_inner(
        template_args,
        library_name,
        input_path,
        output_path,
        (width, height, 3),
        threads,
    )
}

fn build_subprocess_args_for_asset(
    template_args: &[String],
    library_name: &str,
    input_path: &Path,
    output_path: &Path,
    asset: &libimg_bench_schema::AssetSpec,
    threads: u32,
) -> Result<Vec<String>> {
    build_subprocess_args_inner(
        template_args,
        library_name,
        input_path,
        output_path,
        (asset.width, asset.height, asset.channels),
        threads,
    )
}

fn build_subprocess_args_inner(
    template_args: &[String],
    library_name: &str,
    input_path: &Path,
    output_path: &Path,
    dims: (u32, u32, u32),
    threads: u32,
) -> Result<Vec<String>> {
    let (width, height, channels) = dims;
    let in_abs = fs::canonicalize(input_path).unwrap_or_else(|_| input_path.to_path_buf());
    let in_str = in_abs.to_string_lossy().to_string();
    let out_str = output_path.to_string_lossy().to_string();
    if in_str.starts_with('-') || out_str.starts_with('-') {
        bail!("subprocess input/output path must not start with '-'");
    }

    if !template_args.is_empty() {
        let mut resolved = Vec::with_capacity(template_args.len());
        for arg in template_args {
            if arg.contains("..") {
                bail!("disallowed '..' in invocation_args template '{arg}'");
            }
            let s = arg
                .replace("{input}", &in_str)
                .replace("{output}", &out_str)
                .replace("{width}", &width.to_string())
                .replace("{height}", &height.to_string())
                .replace("{threads}", &threads.to_string());
            resolved.push(s);
        }
        return Ok(resolved);
    }

    let codec = if channels == 4 { "pam" } else { "ppm" };
    // Default clean argv recipes for discovered system tools
    let args = match library_name {
        "ffmpeg" => vec![
            "-y".to_string(),
            "-loglevel".to_string(),
            "error".to_string(),
            "-threads".to_string(),
            threads.to_string(),
            "-i".to_string(),
            in_str,
            "-frames:v".to_string(),
            "1".to_string(),
            "-f".to_string(),
            "image2".to_string(),
            "-vcodec".to_string(),
            codec.to_string(),
            out_str,
        ],
        "magick" | "imagemagick" => vec![in_str, format!("{codec}:{out_str}")],
        "vips" | "libvips" => vec!["copy".to_string(), in_str, out_str],
        _ => vec![in_str, out_str],
    };
    Ok(args)
}

fn build_subprocess_env(
    overrides: &BTreeMap<String, String>,
    library_name: &str,
    threads: u32,
) -> Vec<(String, String)> {
    let mut envs: Vec<(String, String)> = overrides
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    match library_name {
        "magick" | "imagemagick" => {
            envs.push(("MAGICK_THREAD_LIMIT".to_string(), threads.to_string()))
        }
        "vips" | "libvips" => envs.push(("VIPS_CONCURRENCY".to_string(), threads.to_string())),
        "image" | "zune-image" | "rayon" => {
            envs.push(("RAYON_NUM_THREADS".to_string(), threads.to_string()))
        }
        _ => {}
    }
    envs
}

#[cfg(test)]
mod tests {
    use super::*;
    use libimg_bench_schema::{
        BenchTier, BitstreamTier, BuildProvenance, ColorMetadata, ComparisonMode, DagNodeSpec,
        FairnessTier, MathContract, OperationKind, OperationSpec, OracleClass, OracleSpec,
        SCHEMA_VERSION_V1, UnsafeTier,
    };

    #[test]
    fn build_subprocess_args_rejects_traversal_and_leading_dash() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let err = build_subprocess_args(
            &["../evil".to_string()],
            "ffmpeg",
            tmp.path(),
            tmp.path(),
            64,
            64,
            1,
        );
        assert!(err.is_err());

        let ok = build_subprocess_args(&[], "ffmpeg", tmp.path(), tmp.path(), 64, 64, 2).unwrap();
        assert!(ok.contains(&"-threads".to_string()));
        assert!(ok.contains(&"2".to_string()));
    }

    #[test]
    fn image_rs_adapter_decodes_resizes_and_produces_oracle() {
        // Build a 16x16 PNG in memory via image crate
        let img = image::RgbImage::from_fn(16, 16, |x, y| {
            image::Rgb([(x * 16) as u8, (y * 16) as u8, 128])
        });
        let mut png_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();

        let test = TestSpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            test_id: "t1.test".to_string(),
            tier: BenchTier::MicroKernel,
            comparison_mode: ComparisonMode::KernelEquivalent,
            math_contract: MathContract {
                working_precision: "u8".to_string(),
                transfer_space: "encoded_srgb".to_string(),
                alpha_mode: "none".to_string(),
                filter: None,
                allow_shrink_on_load: false,
                allow_fast_dct_or_upsample: false,
            },
            operation: OperationSpec {
                kind: OperationKind::BuiltinDag,
                nodes: vec![
                    DagNodeSpec {
                        id: "n0".to_string(),
                        op: "decode".to_string(),
                        params: BTreeMap::new(),
                    },
                    DagNodeSpec {
                        id: "n1".to_string(),
                        op: "resize".to_string(),
                        params: BTreeMap::from([
                            ("scale_x".to_string(), serde_json::json!(0.5)),
                            ("scale_y".to_string(), serde_json::json!(0.5)),
                        ]),
                    },
                ],
                edges: vec![["n0".to_string(), "n1".to_string()]],
                compiled_kernel: None,
            },
            multi_rep: None,
            oracle: OracleSpec {
                class: OracleClass::Class1,
                metrics: vec!["sha256".to_string()],
                thresholds: BTreeMap::new(),
            },
            budget: ResourceBudget {
                max_live_bytes: 16 * 1024 * 1024,
                max_total_bytes: 64 * 1024 * 1024,
                max_bytes_read: None,
                max_wall_ms: 1000,
                max_scans: None,
                max_frames: None,
            },
        };

        let _bin = BinarySpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            binary_id: "image-rs-0.25".to_string(),
            library_name: "image".to_string(),
            version_or_commit: "0.25.10".to_string(),
            license: "MIT OR Apache-2.0".to_string(),
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            fairness_tier: FairnessTier::PureSafe,
            build: BuildProvenance {
                compiler: "rustc 1.93.0".to_string(),
                opt_level: "3".to_string(),
                lto: "thin".to_string(),
                codegen_units: Some(1),
                target_cpu: "x86-64-v3".to_string(),
                pgo: None,
                allocator: "system".to_string(),
                linked_deps: vec![],
                wasm_artifact: None,
                git_commit: None,
                git_dirty: None,
                target_triple: None,
                rustflags: None,
                cflags: None,
                cxxflags: None,
                features: vec![],
                binary_sha256: None,
                build_timestamp_utc: None,
            },
            runtime_tuning: BTreeMap::new(),
            invocation_args: vec![],
            env_overrides: BTreeMap::new(),
        };

        let asset = AssetSpec {
            asset_id: "test_png".to_string(),
            sha256: "a".repeat(64),
            byte_len: u64::try_from(png_bytes.len()).unwrap(),
            format_family: "png".to_string(),
            format_variant: "rgb8".to_string(),
            bitstream_tier: BitstreamTier::A,
            tile_grid: None,
            width: 16,
            height: 16,
            frames: 1,
            channels: 3,
            sample_type: "u8".to_string(),
            layout: "interleaved".to_string(),
            alpha_mode: "none".to_string(),
            color: ColorMetadata {
                primaries: "srgb".to_string(),
                transfer: "srgb".to_string(),
                cicp: Some([1, 13, 0, 1]),
                icc_sha256: None,
                has_gain_map: false,
            },
            cfa_pattern: None,
            theoretical_min_bytes_for_op: 1,
            derived_from: None,
        };
        let inp = InputSpec {
            schema_version: libimg_bench_schema::SCHEMA_VERSION_V1.to_string(),
            input_id: "test_inp".to_string(),
            corpus_slice: libimg_bench_schema::CorpusSlice::CiFast,
            size_class: libimg_bench_schema::SizeClass::S0,
            assets: vec![asset.clone()],
            transport: libimg_bench_schema::TransportSpec {
                profile: TransportProfile::TMem,
                api: "slice".to_string(),
                chunk_bytes: None,
                rtt_ms: 0.0,
                bandwidth_mbps: None,
                coalesce_max_gap_bytes: 0,
                cold_evict: false,
                verify_mincore_zero: false,
                cgroup_memory_max_bytes: None,
            },
            mask: None,
            bomb_class: None,
        };
        let out = execute_image_rs(
            Path::new(""),
            &png_bytes,
            &inp,
            &asset,
            &test,
            &test.budget,
            true,
        )
        .unwrap();
        let oimg = out.output_image.unwrap();
        assert_eq!((oimg.width, oimg.height, oimg.channels), (8, 8, 3));
    }

    #[test]
    fn zune_jpeg_adapter_executes_pipeline_resize_node() {
        let img = image::RgbImage::from_fn(32, 32, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 7) as u8, 96])
        });
        let mut jpg_bytes = Vec::new();
        let mut cur = std::io::Cursor::new(&mut jpg_bytes);
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut cur, image::ImageFormat::Jpeg)
            .unwrap();

        let mut resize_params = BTreeMap::new();
        resize_params.insert("dst_w".to_string(), serde_json::json!(16));
        resize_params.insert("dst_h".to_string(), serde_json::json!(16));
        let test = TestSpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            test_id: "t_zune_resize".to_string(),
            tier: BenchTier::Pipeline,
            comparison_mode: ComparisonMode::KernelEquivalent,
            math_contract: MathContract {
                working_precision: "u8".to_string(),
                transfer_space: "encoded_srgb".to_string(),
                alpha_mode: "none".to_string(),
                filter: None,
                allow_shrink_on_load: false,
                allow_fast_dct_or_upsample: false,
            },
            operation: OperationSpec {
                kind: OperationKind::BuiltinDag,
                nodes: vec![
                    DagNodeSpec {
                        id: "n0".to_string(),
                        op: "decode".to_string(),
                        params: BTreeMap::new(),
                    },
                    DagNodeSpec {
                        id: "n1".to_string(),
                        op: "resize".to_string(),
                        params: resize_params,
                    },
                ],
                edges: vec![["n0".to_string(), "n1".to_string()]],
                compiled_kernel: None,
            },
            multi_rep: None,
            oracle: OracleSpec {
                class: OracleClass::Class2,
                metrics: vec!["de00_p95".to_string()],
                thresholds: BTreeMap::new(),
            },
            budget: ResourceBudget {
                max_live_bytes: 64 * 1024 * 1024,
                max_total_bytes: 128 * 1024 * 1024,
                max_bytes_read: None,
                max_wall_ms: 5000,
                max_scans: None,
                max_frames: None,
            },
        };
        let out = execute_zune_jpeg(&jpg_bytes, "jpeg", &test, &test.budget, true).unwrap();
        let oimg = out.output_image.unwrap();
        assert_eq!((oimg.width, oimg.height, oimg.channels), (16, 16, 3));
    }

    #[test]
    fn image_rs_rejects_mask_and_raw_stub_formats() {
        use libimg_bench_schema::{
            AssetSpec, BinarySpec, BitstreamTier, BuildProvenance, ColorMetadata, ComparisonMode,
            CorpusSlice, DagNodeSpec, FairnessTier, InputSpec, MaskKind, MaskSpec, MaskTopology,
            MathContract, OperationKind, OperationSpec, OracleClass, OracleSpec, ResourceBudget,
            SCHEMA_VERSION_V1, TestSpec, TransportProfile, TransportSpec, UnsafeTier,
        };

        let bin = BinarySpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            binary_id: "image-rs-0.25".to_string(),
            library_name: "image".to_string(),
            version_or_commit: "0.25.10".to_string(),
            license: "MIT OR Apache-2.0".to_string(),
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            fairness_tier: FairnessTier::PureSafe,
            build: BuildProvenance {
                compiler: "rustc".to_string(),
                opt_level: "3".to_string(),
                lto: "thin".to_string(),
                codegen_units: Some(1),
                target_cpu: "x86-64".to_string(),
                pgo: None,
                allocator: "system".to_string(),
                linked_deps: vec![],
                wasm_artifact: None,
                git_commit: None,
                git_dirty: None,
                target_triple: None,
                rustflags: None,
                cflags: None,
                cxxflags: None,
                features: vec![],
                binary_sha256: None,
                build_timestamp_utc: None,
            },
            runtime_tuning: BTreeMap::new(),
            invocation_args: vec![],
            env_overrides: BTreeMap::new(),
        };

        let test = TestSpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            test_id: "t1.test".to_string(),
            tier: libimg_bench_schema::BenchTier::MicroKernel,
            comparison_mode: ComparisonMode::KernelEquivalent,
            math_contract: MathContract {
                working_precision: "u8".to_string(),
                transfer_space: "srgb".to_string(),
                alpha_mode: "none".to_string(),
                filter: None,
                allow_shrink_on_load: false,
                allow_fast_dct_or_upsample: false,
            },
            operation: OperationSpec {
                kind: OperationKind::BuiltinDag,
                nodes: vec![DagNodeSpec {
                    id: "n0".to_string(),
                    op: "decode".to_string(),
                    params: BTreeMap::new(),
                }],
                edges: vec![],
                compiled_kernel: None,
            },
            multi_rep: None,
            oracle: OracleSpec {
                class: OracleClass::Class1,
                metrics: vec![],
                thresholds: BTreeMap::new(),
            },
            budget: ResourceBudget {
                max_live_bytes: 16 * 1024 * 1024,
                max_total_bytes: 64 * 1024 * 1024,
                max_bytes_read: None,
                max_wall_ms: 1000,
                max_scans: None,
                max_frames: None,
            },
        };

        let raw_asset = AssetSpec {
            asset_id: "raw_asset".to_string(),
            sha256: "b".repeat(64),
            byte_len: 16,
            format_family: "raw".to_string(),
            format_variant: "rggb".to_string(),
            bitstream_tier: BitstreamTier::A,
            tile_grid: None,
            width: 4,
            height: 4,
            frames: 1,
            channels: 1,
            sample_type: "u8".to_string(),
            layout: "interleaved".to_string(),
            alpha_mode: "none".to_string(),
            color: ColorMetadata {
                primaries: "srgb".to_string(),
                transfer: "srgb".to_string(),
                cicp: Some([1, 13, 0, 1]),
                icc_sha256: None,
                has_gain_map: false,
            },
            cfa_pattern: None,
            theoretical_min_bytes_for_op: 16,
            derived_from: None,
        };
        let raw_inp = InputSpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            input_id: "raw_asset".to_string(),
            corpus_slice: CorpusSlice::CiFast,
            bomb_class: None,
            size_class: libimg_bench_schema::SizeClass::S0,
            assets: vec![raw_asset],
            transport: TransportSpec {
                profile: TransportProfile::TMem,
                api: "slice".to_string(),
                chunk_bytes: None,
                rtt_ms: 0.0,
                bandwidth_mbps: None,
                coalesce_max_gap_bytes: 0,
                cold_evict: false,
                verify_mincore_zero: false,
                cgroup_memory_max_bytes: None,
            },
            mask: None,
        };
        let err_raw = execute_workload_once(WorkloadRequest {
            adapter: &AdapterKind::ImageRs,
            binary: &bin,
            input: &raw_inp,
            test: &test,
            asset_path: Path::new("dummy.raw"),
            input_bytes: &[0u8; 16],
            threads: 1,
            worker_pool_m: 1,
            produce_oracle_output: false,
        })
        .unwrap_err();
        assert!(err_raw.to_string().contains("does not support raw"));

        let mut mask_inp = raw_inp;
        mask_inp.assets[0].format_family = "mask".to_string();
        mask_inp.mask = Some(MaskSpec {
            topology: MaskTopology::T1,
            alpha: 0.01,
            kind: MaskKind::Binary,
            tile_count_k: None,
            halo_radius_px: 0,
            stencil_mode: None,
        });
        let err_mask = execute_workload_once(WorkloadRequest {
            adapter: &AdapterKind::ImageRs,
            binary: &bin,
            input: &mask_inp,
            test: &test,
            asset_path: Path::new("dummy.mask"),
            input_bytes: b"LIMBMASK",
            threads: 1,
            worker_pool_m: 1,
            produce_oracle_output: false,
        })
        .unwrap_err();
        assert!(err_mask.to_string().contains("LIMBMASK"));
    }

    #[test]
    fn decode_pam_p7_oracle_preserves_rgba_channels() {
        let mut pam =
            b"P7\nWIDTH 2\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n".to_vec();
        pam.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        let img = decode_ppm_oracle(&pam).unwrap();
        assert_eq!((img.width, img.height, img.channels), (2, 1, 4));
        assert_eq!(img.raw_bytes, vec![10, 20, 30, 40, 50, 60, 70, 80]);
    }

    #[test]
    fn libimg_safe_adapter_decodes_png_jpeg_pnm_qoi_and_raw() {
        use libimg_bench_schema::{
            AssetSpec, BinarySpec, BitstreamTier, BuildProvenance, ColorMetadata, ComparisonMode,
            CorpusSlice, DagNodeSpec, FairnessTier, InputSpec, MathContract, OperationKind,
            OperationSpec, OracleClass, OracleSpec, ResourceBudget, SCHEMA_VERSION_V1, TestSpec,
            TransportProfile, TransportSpec, UnsafeTier,
        };

        let bin = BinarySpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            binary_id: "libimg-safe".to_string(),
            library_name: "libimg".to_string(),
            version_or_commit: "0.1.0-m1".to_string(),
            license: "MIT OR Apache-2.0".to_string(),
            unsafe_tier: UnsafeTier::ForbidUnsafe,
            fairness_tier: FairnessTier::PureSafe,
            build: BuildProvenance {
                compiler: "rustc".to_string(),
                opt_level: "3".to_string(),
                lto: "thin".to_string(),
                codegen_units: Some(1),
                target_cpu: "x86-64".to_string(),
                pgo: None,
                allocator: "system".to_string(),
                linked_deps: vec![],
                wasm_artifact: None,
                git_commit: None,
                git_dirty: None,
                target_triple: None,
                rustflags: None,
                cflags: None,
                cxxflags: None,
                features: vec![],
                binary_sha256: None,
                build_timestamp_utc: None,
            },
            runtime_tuning: BTreeMap::new(),
            invocation_args: vec![],
            env_overrides: BTreeMap::new(),
        };
        assert!(matches!(
            resolve_adapter(&bin, Path::new(".")).unwrap(),
            Some(AdapterKind::LibimgSafe)
        ));

        let test = TestSpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            test_id: "t1.libimg_safe_formats".to_string(),
            tier: libimg_bench_schema::BenchTier::MicroKernel,
            comparison_mode: ComparisonMode::KernelEquivalent,
            math_contract: MathContract {
                working_precision: "u8".to_string(),
                transfer_space: "srgb".to_string(),
                alpha_mode: "none".to_string(),
                filter: None,
                allow_shrink_on_load: false,
                allow_fast_dct_or_upsample: false,
            },
            operation: OperationSpec {
                kind: OperationKind::BuiltinDag,
                nodes: vec![DagNodeSpec {
                    id: "n0".to_string(),
                    op: "decode".to_string(),
                    params: BTreeMap::new(),
                }],
                edges: vec![],
                compiled_kernel: None,
            },
            multi_rep: None,
            oracle: OracleSpec {
                class: OracleClass::Class1,
                metrics: vec!["exact_bit_mismatches".to_string()],
                thresholds: BTreeMap::new(),
            },
            budget: ResourceBudget {
                max_live_bytes: 32 * 1024 * 1024,
                max_total_bytes: 64 * 1024 * 1024,
                max_bytes_read: None,
                max_wall_ms: 5000,
                max_scans: None,
                max_frames: None,
            },
        };

        let rgba_spec = libimg::ImageSpec::new(8, 6, libimg::PixelFormat::RGBA8).unwrap();
        let rgba_pixels = vec![120u8; 8 * 6 * 4];
        let png_bytes = libimg::encode_png(&rgba_spec, &rgba_pixels).unwrap();
        let qoi_bytes = libimg::encode_qoi(&rgba_spec, &rgba_pixels).unwrap();
        let rgb_spec = libimg::ImageSpec::new(8, 6, libimg::PixelFormat::RGB8).unwrap();
        let rgb_pixels = vec![90u8; 8 * 6 * 3];
        let ppm_bytes = libimg::encode_pnm(&rgb_spec, &rgb_pixels).unwrap();
        let mut jpg_bytes = Vec::new();
        let rgb_img = image::RgbImage::from_raw(8, 6, rgb_pixels).unwrap();
        image::DynamicImage::ImageRgb8(rgb_img)
            .write_to(&mut Cursor::new(&mut jpg_bytes), image::ImageFormat::Jpeg)
            .unwrap();

        for (fmt, variant, sample_type, ch, bytes) in [
            ("png", "png", "u8", 4u32, png_bytes),
            ("qoi", "qoi", "u8", 4u32, qoi_bytes),
            ("pnm", "ppm_p6", "u8", 3u32, ppm_bytes),
            ("jpeg", "jpeg", "u8", 3u32, jpg_bytes),
            ("raw", "raw_bayer", "u8", 1u32, vec![77u8; 8 * 6]),
            ("raw", "packed12_le", "u16", 1u32, {
                let cfa_fmt = libimg::PixelFormat::new(
                    libimg::core::ChannelLayout::Cfa {
                        pattern: libimg::CfaPattern::Rggb,
                    },
                    libimg::core::SampleType::U16,
                    libimg::BitDepth::B12,
                    false,
                )
                .unwrap();
                let cfa_spec = libimg::ImageSpec::new(8, 6, cfa_fmt).unwrap();
                let mut raw_u16 = Vec::with_capacity(8 * 6 * 2);
                for i in 0..(8 * 6) {
                    raw_u16.extend_from_slice(&(((i as u16) * 53) & 0x0FFF).to_le_bytes());
                }
                libimg::pack_raw_bayer(&cfa_spec, &raw_u16, libimg::RawPackFormat::Packed12Le)
                    .unwrap()
            }),
        ] {
            let inp = InputSpec {
                schema_version: SCHEMA_VERSION_V1.to_string(),
                input_id: format!("fixture_{fmt}_{variant}"),
                corpus_slice: CorpusSlice::CiFast,
                bomb_class: None,
                size_class: libimg_bench_schema::SizeClass::S0,
                assets: vec![AssetSpec {
                    asset_id: format!("fixture_{fmt}_{variant}"),
                    sha256: "0".repeat(64),
                    byte_len: bytes.len() as u64,
                    format_family: fmt.to_string(),
                    format_variant: variant.to_string(),
                    bitstream_tier: BitstreamTier::A,
                    tile_grid: None,
                    width: 8,
                    height: 6,
                    frames: 1,
                    channels: ch,
                    sample_type: sample_type.to_string(),
                    layout: "interleaved".to_string(),
                    alpha_mode: if ch == 4 { "straight" } else { "none" }.to_string(),
                    color: ColorMetadata {
                        primaries: "srgb".to_string(),
                        transfer: "srgb".to_string(),
                        cicp: Some([1, 13, 0, 1]),
                        icc_sha256: None,
                        has_gain_map: false,
                    },
                    cfa_pattern: None,
                    theoretical_min_bytes_for_op: 16,
                    derived_from: None,
                }],
                transport: TransportSpec {
                    profile: TransportProfile::TMem,
                    api: "slice".to_string(),
                    chunk_bytes: None,
                    rtt_ms: 0.0,
                    bandwidth_mbps: None,
                    coalesce_max_gap_bytes: 0,
                    cold_evict: false,
                    verify_mincore_zero: false,
                    cgroup_memory_max_bytes: None,
                },
                mask: None,
            };
            let out = execute_workload_once(WorkloadRequest {
                adapter: &AdapterKind::LibimgSafe,
                binary: &bin,
                input: &inp,
                test: &test,
                asset_path: Path::new("fixture"),
                input_bytes: &bytes,
                threads: 1,
                worker_pool_m: 1,
                produce_oracle_output: true,
            })
            .unwrap();
            let o = out.output_image.unwrap();
            assert_eq!((o.width, o.height, o.channels), (8, 6, ch));
        }
    }

    fn encode_test_png(w: u32, h: u32, rgba: bool) -> Vec<u8> {
        let dyn_img = if rgba {
            let img = image::RgbaImage::from_fn(w, h, |x, y| {
                image::Rgba([
                    (x.wrapping_mul(17) ^ y.wrapping_mul(31)) as u8,
                    (x.wrapping_mul(7).wrapping_add(y.wrapping_mul(13))) as u8,
                    (x.wrapping_add(y).wrapping_mul(29)) as u8,
                    (x.wrapping_mul(3).wrapping_add(y.wrapping_mul(5))) as u8,
                ])
            });
            image::DynamicImage::ImageRgba8(img)
        } else {
            let img = image::RgbImage::from_fn(w, h, |x, y| {
                image::Rgb([
                    (x.wrapping_mul(17) ^ y.wrapping_mul(31)) as u8,
                    (x.wrapping_mul(7).wrapping_add(y.wrapping_mul(13))) as u8,
                    (x.wrapping_add(y).wrapping_mul(29)) as u8,
                ])
            });
            image::DynamicImage::ImageRgb8(img)
        };
        let mut buf = Vec::new();
        dyn_img
            .write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        buf
    }

    fn assert_multi_rep_finite(m: &MultiRepMetrics) {
        assert!(m.retained_cache_ratio.is_finite() && m.retained_cache_ratio >= 0.0);
        assert!(m.cache_hit_rate.is_finite() && (0.0..=1.0).contains(&m.cache_hit_rate));
        for v in [
            m.dirty_sync_ratio,
            m.fg_gain_vs_r1,
            m.wasted_sync_ratio,
            m.total_all_threads_joules,
        ]
        .into_iter()
        .flatten()
        {
            assert!(v.is_finite(), "non-finite metric in {:?}: {v}", m.regime);
        }
    }

    #[test]
    fn multi_rep_math_helpers_guard_zero_and_non_finite() {
        assert_eq!(safe_ratio(0.0, 0.0), 0.0);
        assert_eq!(safe_ratio(5.0, 0.0), 0.0);
        assert_eq!(safe_ratio(5.0, -1.0), 0.0);
        assert_eq!(safe_ratio(f64::NAN, 1.0), 0.0);
        assert_eq!(safe_ratio(1.0, f64::INFINITY), 0.0);
        assert_eq!(safe_ratio(f64::MAX, f64::MIN_POSITIVE), 0.0);
        assert_eq!(safe_ratio(3.0, 4.0), 0.75);

        // t_conv + K * t_opt < K * t_src
        assert_eq!(compute_breakeven_k_star(100, 50, 50), None);
        assert_eq!(compute_breakeven_k_star(100, 60, 50), None);
        assert_eq!(compute_breakeven_k_star(100, 50, 100), Some(3)); // 100+150 < 300; K=2 ties
        assert_eq!(compute_breakeven_k_star(0, 50, 100), Some(1));
        assert_eq!(compute_breakeven_k_star(u64::MAX, 0, 1), None);

        assert!(select_dirty_indices(0, 0.5).is_empty());
        assert!(select_dirty_indices(16, 0.0).is_empty());
        assert!(select_dirty_indices(16, f64::NAN).is_empty());
        assert_eq!(select_dirty_indices(16, 0.01).len(), 1);
        assert_eq!(select_dirty_indices(16, 0.25).len(), 4);
        assert_eq!(select_dirty_indices(16, 1.0).len(), 16);
        assert_eq!(select_dirty_indices(510, 0.01).len(), 5);
    }

    #[test]
    fn multi_rep_r0_through_r5_are_class1_exact_and_honor_regime_invariants() {
        let budget = ResourceBudget {
            max_live_bytes: 16 * 1024 * 1024,
            max_total_bytes: 64 * 1024 * 1024,
            max_bytes_read: None,
            max_wall_ms: 10_000,
            max_scans: None,
            max_frames: None,
        };
        let oracle_spec = OracleSpec {
            class: OracleClass::Class1,
            metrics: vec!["exact_bit_mismatches".to_string()],
            thresholds: BTreeMap::new(),
        };

        // 256x256 RGB8 = 16 canonical 64x64 tiles.
        let png = encode_test_png(256, 256, false);
        let ref_img = execute_reference_multi_rep(&png, &budget, true)
            .unwrap()
            .output_image
            .unwrap();

        for regime in [
            MultiRepRegime::R0,
            MultiRepRegime::R1,
            MultiRepRegime::R2,
            MultiRepRegime::R3,
            MultiRepRegime::R4,
            MultiRepRegime::R5,
        ] {
            let spec = MultiRepSpec {
                regime,
                idle_gap_ms: Some(500),
                dirty_frac: Some(0.25),
            };
            let out = execute_libimg_multi_rep(&png, &spec, &budget, true).unwrap();
            let cand = out.output_image.unwrap();
            let fid = crate::oracles::evaluate_oracle(&oracle_spec, &ref_img, &cand, None).unwrap();
            assert!(fid.passed, "Class1 oracle failed for {regime:?}: {fid:?}");
            assert_eq!(fid.exact_bit_mismatches, Some(0));

            let m = out.multi_rep.unwrap();
            assert_eq!(m.regime, regime);
            assert_multi_rep_finite(&m);
            assert!(m.total_all_threads_dram_bytes > 0);
            #[cfg(target_os = "linux")]
            assert!(m.total_all_threads_cpu_ns > 0);

            match regime {
                MultiRepRegime::R0 => {
                    assert_eq!(m.t_conv_ns, 0);
                    assert_eq!(m.tiles_converted, 0);
                    assert_eq!(m.bytes_converted, 0);
                    assert_eq!(m.cache_hit_rate, 1.0);
                }
                MultiRepRegime::R1 => {
                    assert_eq!(m.tiles_converted, 32);
                    assert!(m.bytes_converted > 0);
                    assert_eq!(m.cache_hit_rate, 0.0);
                }
                MultiRepRegime::R2 => {
                    assert_eq!(m.t_conv_ns, 0);
                    assert_eq!(m.tiles_converted, 0);
                    assert_eq!(m.bytes_converted, 0);
                    assert_eq!(m.cache_hit_rate, 1.0);
                    assert!(m.retained_cache_ratio > 2.0);
                }
                MultiRepRegime::R3 => {
                    assert!(m.eviction_count > 0, "expected R3 LRU evictions");
                    assert!(
                        m.redundant_conversion_bytes > 0,
                        "expected R3 redundant re-conversion"
                    );
                    assert!(m.cache_hit_rate > 0.0 && m.cache_hit_rate < 1.0);
                }
                MultiRepRegime::R4 => {
                    assert_eq!(m.tiles_converted, 4);
                    assert_eq!(m.dirty_sync_ratio, Some(0.25));
                }
                MultiRepRegime::R5 => {
                    assert!(m.fg_gain_vs_r1.is_some());
                    assert!(m.cancel_latency_ns.is_some());
                    assert!(m.fg_delta_p50_ns.is_some());
                    assert!(m.fg_delta_p99_ns.is_some());
                    assert!(m.wasted_sync_ratio.is_some());
                }
            }
        }

        // R4 O(d) scaling including dirty_frac = 0.0 and 1.0.
        for (d, expected_tiles, expected_ratio) in [(0.0, 0, 0.0), (0.5, 8, 0.5), (1.0, 16, 1.0)] {
            let spec = MultiRepSpec {
                regime: MultiRepRegime::R4,
                idle_gap_ms: None,
                dirty_frac: Some(d),
            };
            let out = execute_libimg_multi_rep(&png, &spec, &budget, true).unwrap();
            let fid = crate::oracles::evaluate_oracle(
                &oracle_spec,
                &ref_img,
                out.output_image.as_ref().unwrap(),
                None,
            )
            .unwrap();
            assert_eq!(fid.exact_bit_mismatches, Some(0));
            let m = out.multi_rep.unwrap();
            assert_eq!(m.tiles_converted, expected_tiles);
            assert_eq!(m.dirty_sync_ratio, Some(expected_ratio));
        }

        // R5 with idle_gap_ms = 0 stays cold (0/0 wasted_sync_ratio guard) and still measures
        // preemption deterministically.
        let cold_r5 = execute_libimg_multi_rep(
            &png,
            &MultiRepSpec {
                regime: MultiRepRegime::R5,
                idle_gap_ms: Some(0),
                dirty_frac: Some(0.0),
            },
            &budget,
            true,
        )
        .unwrap();
        let cold_m = cold_r5.multi_rep.unwrap();
        assert_multi_rep_finite(&cold_m);
        assert_eq!(cold_m.wasted_sync_ratio, Some(0.0));
        assert!(cold_m.cancel_latency_ns.is_some());
        assert_eq!(
            crate::oracles::evaluate_oracle(
                &oracle_spec,
                &ref_img,
                cold_r5.output_image.as_ref().unwrap(),
                None,
            )
            .unwrap()
            .exact_bit_mismatches,
            Some(0)
        );

        // Single-tile 32x32 RGBA8 exercises R3 cap floor and R5 deterministic hooked probe.
        let small_png = encode_test_png(32, 32, true);
        let small_ref = execute_reference_multi_rep(&small_png, &budget, true)
            .unwrap()
            .output_image
            .unwrap();
        for regime in [MultiRepRegime::R3, MultiRepRegime::R5] {
            let out = execute_libimg_multi_rep(
                &small_png,
                &MultiRepSpec {
                    regime,
                    idle_gap_ms: Some(500),
                    dirty_frac: Some(0.0),
                },
                &budget,
                true,
            )
            .unwrap();
            let m = out.multi_rep.unwrap();
            assert_multi_rep_finite(&m);
            if regime == MultiRepRegime::R5 {
                assert!(m.cancel_latency_ns.is_some());
            }
            assert_eq!(
                crate::oracles::evaluate_oracle(
                    &oracle_spec,
                    &small_ref,
                    out.output_image.as_ref().unwrap(),
                    None,
                )
                .unwrap()
                .exact_bit_mismatches,
                Some(0)
            );
        }

        // Invalid dirty_frac rejected cleanly.
        for bad in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
            let res = execute_libimg_multi_rep(
                &small_png,
                &MultiRepSpec {
                    regime: MultiRepRegime::R4,
                    idle_gap_ms: None,
                    dirty_frac: Some(bad),
                },
                &budget,
                false,
            );
            assert!(res.is_err(), "expected dirty_frac={bad} to fail");
        }
    }
}
