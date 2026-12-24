use super::agent::execute_libimg_agent;
use super::bombs::execute_bomb_workload;
use super::image_rs_exec::{execute_image_rs, execute_zune_jpeg};
use super::libimg_exec::execute_libimg_with_simd;
use super::masks::execute_sparse_mask_workload;
use super::multirep::{execute_libimg_multi_rep, execute_reference_multi_rep};
use super::raw::execute_libimg_raw;
use super::reference::execute_reference_codec;
use super::subprocess::{SubprocessWorkloadReq, execute_subprocess_cli};
use super::wgpu::execute_libimg_wgpu;
use super::{AdapterKind, WorkloadOutcome, WorkloadRequest, to_libimg_budget};
use crate::doctor::find_in_path;
use crate::memory::ProcMemSnapshot;
use crate::procure::{validate_rel_path, validate_safe_id};
use crate::wasm_runner::{
    BuiltWasmBundle, ChromeWasmBenchReq, ensure_libimg_wasm_bundle, parse_wasm_profile,
    run_headless_chrome_wasm_bench, run_wasmtime_bench,
};
use anyhow::{Result, bail};
use libimg_bench_schema::{BinarySpec, WasmFeaturesProfile};
use std::fs;
use std::path::Path;
use std::time::Duration;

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
            ops: &test.operation.nodes,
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
