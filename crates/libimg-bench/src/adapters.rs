use crate::doctor::find_in_path;
use crate::memory::{
    ProcMemSnapshot, TrackedBuf, read_proc_self_mem, run_subprocess_with_memory_probe,
    tls_alloc_snapshot,
};
use crate::oracles::{BombGateResult, OracleImage, check_adversarial_budget};
use crate::procure::{validate_rel_path, validate_safe_id};
use crate::wasm_runner::{WasmRunOutput, run_wasmtime_bench, run_wasmtime_bomb};
use anyhow::{Context, Result, bail};
use image::imageops::FilterType;
use image::{DynamicImage, ImageReader};
use libimg_bench_schema::{
    AssetSpec, BinarySpec, DagNodeSpec, InputSpec, MaskSpec, ResourceBudget, SparseMaskMetrics,
    TestSpec,
};
use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum AdapterKind {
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
    },
}

#[derive(Debug, Clone)]
pub struct WorkloadOutcome {
    pub output_image: Option<OracleImage>,
    pub sparse_mask: Option<SparseMaskMetrics>,
    pub bomb_gate: Option<BombGateResult>,
    pub wasm_output: Option<WasmRunOutput>,
    pub subprocess_mem: Option<ProcMemSnapshot>,
    pub src_pixels: u64,
    pub dst_pixels: u64,
    pub src_bytes: u64,
    pub dst_bytes: u64,
    pub temp_disk_bytes: u64,
}

pub fn resolve_adapter(binary: &BinarySpec, work_dir: &Path) -> Result<Option<AdapterKind>> {
    validate_safe_id(&binary.binary_id, "binary_id")?;

    if binary.binary_id == "libimg-bench-ref" || binary.library_name == "libimg-bench-ref" {
        return Ok(Some(AdapterKind::ReferenceOracle));
    }
    if binary.library_name == "image" || binary.binary_id.starts_with("image-rs") {
        return Ok(Some(AdapterKind::ImageRs));
    }
    if binary.library_name == "zune-jpeg" || binary.binary_id.starts_with("zune-jpeg") {
        return Ok(Some(AdapterKind::ZuneJpeg));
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
                return Ok(Some(AdapterKind::Wasm { wasm_path: p }));
            }
        }
        let candidate = work_dir.join(format!("{}.wasm", binary.binary_id));
        if candidate.is_file() {
            return Ok(Some(AdapterKind::Wasm {
                wasm_path: candidate,
            }));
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

#[derive(Debug, Clone, Copy)]
pub struct WorkloadRequest<'a> {
    pub adapter: &'a AdapterKind,
    pub binary: &'a BinarySpec,
    pub input: &'a InputSpec,
    pub test: &'a TestSpec,
    pub asset_path: &'a Path,
    pub input_bytes: &'a [u8],
    pub threads: u32,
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
        produce_oracle_output,
    } = req;
    let asset = &input.assets[0];
    let src_pixels = u64::from(asset.width)
        .saturating_mul(u64::from(asset.height))
        .saturating_mul(u64::from(asset.frames));
    let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);

    // Sparse mask inputs (`LIMBMASK` v1): supported only by the harness reference adapter.
    if let Some(mask_spec) = &input.mask
        && asset.format_family == "mask"
    {
        if !matches!(adapter, AdapterKind::ReferenceOracle) {
            bail!(
                "adapter '{}' does not support LIMBMASK inputs",
                binary.binary_id
            );
        }
        return execute_sparse_mask_workload(input_bytes, mask_spec, asset.width, asset.height);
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

    match adapter {
        AdapterKind::ImageRs => execute_image_rs(
            input_bytes,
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
            input_bytes,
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
        AdapterKind::Wasm { wasm_path } => {
            let extra = vec![asset_path.to_string_lossy().to_string()];
            let simd128 = binary.build.wasm_artifact.as_ref().is_none_or(|_w| {
                !matches!(
                    binary.fairness_tier,
                    libimg_bench_schema::FairnessTier::WasmScalar
                )
            });
            let wasm_out = run_wasmtime_bench(
                wasm_path,
                &extra,
                simd128,
                1,
                1,
                Duration::from_millis(test.budget.max_wall_ms.max(1000)),
            )?;
            let vm_hwm = wasm_out.as_ref().map_or(0, |w| w.vm_hwm_bytes);
            Ok(WorkloadOutcome {
                output_image: None,
                sparse_mask: None,
                bomb_gate: None,
                wasm_output: wasm_out,
                subprocess_mem: Some(ProcMemSnapshot {
                    vm_hwm_bytes: vm_hwm,
                    vm_rss_bytes: vm_hwm,
                    minor_page_faults: 0,
                    major_page_faults: 0,
                }),
                src_pixels,
                dst_pixels: src_pixels,
                src_bytes,
                dst_bytes: src_pixels.saturating_mul(u64::from(asset.channels)),
                temp_disk_bytes: 0,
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
        AdapterKind::Wasm { wasm_path } => {
            let extra = vec![asset_path.to_string_lossy().to_string()];
            let simd128 = binary.build.wasm_artifact.as_ref().is_none_or(|_| {
                !matches!(
                    binary.fairness_tier,
                    libimg_bench_schema::FairnessTier::WasmScalar
                )
            });
            let timeout = Duration::from_millis(budget.max_wall_ms.max(200));
            let t0 = Instant::now();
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

    Ok(WorkloadOutcome {
        output_image: None,
        sparse_mask: None,
        bomb_gate: Some(bomb_gate),
        wasm_output: None,
        subprocess_mem: sub_mem,
        src_pixels: 1,
        dst_pixels: 1,
        src_bytes: bytes_len,
        dst_bytes: 0,
        temp_disk_bytes: 0,
    })
}

fn execute_sparse_mask_workload(
    bytes: &[u8],
    mask_spec: &MaskSpec,
    width: u32,
    height: u32,
) -> Result<WorkloadOutcome> {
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

    let t0 = Instant::now();
    let tags = &bytes[44..tag_end];
    let mut empty = 0u64;
    let mut full = 0u64;
    let mut p_bin = 0u64;
    let mut p_alpha = 0u64;

    // Simulate sparse tile evaluation (touching active tiles only)
    let mut acc = 0u64;
    for (idx, &tag) in tags.iter().enumerate() {
        match tag {
            0 => empty += 1,
            1 => {
                full += 1;
                acc = acc.wrapping_add((idx as u64).wrapping_mul(4096));
            }
            2 => {
                p_bin += 1;
                acc = acc.wrapping_add(idx as u64);
            }
            _ => {
                p_alpha += 1;
                acc = acc.wrapping_add((idx as u64).wrapping_mul(2));
            }
        }
    }
    black_box(acc);
    let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(1).max(1);

    let tt = total_tiles.max(1) as f64;
    let frame_px = u64::from(width).saturating_mul(u64::from(height)).max(1);
    let active_px = ((frame_px as f64) * mask_spec.alpha.clamp(0.0, 1.0)).max(1.0);
    let active_mp_s = (active_px / 1e6) / ((elapsed_ns as f64) / 1e9);

    let tracked = TrackedBuf::from_vec(tags.to_vec());
    black_box(tracked.as_slice());

    let mask_bytes = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let sparse_mask = SparseMaskMetrics {
        alpha: mask_spec.alpha,
        topology: mask_spec.topology,
        halo_radius_px: mask_spec.halo_radius_px,
        mask_build_ns: elapsed_ns,
        mask_bytes,
        mask_bytes_per_frame_px: (mask_bytes as f64) / (frame_px as f64),
        speedup_vs_dense: None,
        overhead_at_full: None,
        active_mp_s,
        tiles_empty_frac: (empty as f64) / tt,
        tiles_full_frac: (full as f64) / tt,
        tiles_partial_bin_frac: (p_bin as f64) / tt,
        tiles_partial_alpha_frac: (p_alpha as f64) / tt,
        halo_dilated_frac: ((full + p_bin + p_alpha) as f64) / tt,
    };

    let ref_img = OracleImage::from_u8(1, 1, 1, vec![u8::try_from(acc & 0xff).unwrap_or(0)])?;
    Ok(WorkloadOutcome {
        output_image: Some(ref_img),
        sparse_mask: Some(sparse_mask),
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        src_pixels: frame_px,
        dst_pixels: frame_px,
        src_bytes: mask_bytes,
        dst_bytes: u64::try_from(total_tiles).unwrap_or(0),
        temp_disk_bytes: 0,
    })
}

fn apply_pipeline_ops(mut img: DynamicImage, ops: &[DagNodeSpec]) -> DynamicImage {
    for node in ops {
        match node.op.as_str() {
            "decode" | "sink_memory" => {}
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
    input_bytes: &[u8],
    asset: &AssetSpec,
    test: &TestSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    if asset.format_family == "raw" {
        bail!("image-rs adapter does not support raw planar/bayer inputs");
    }

    let mut limits = image::Limits::default();
    limits.max_alloc = Some(budget.max_live_bytes);

    let mut reader = image::ImageReader::new(Cursor::new(input_bytes))
        .with_guessed_format()
        .context("guessing image format for image-rs")?;
    reader.limits(limits);
    let decoded = reader.decode().context("image-rs decode failed")?;
    let src_pixels = u64::from(decoded.width()).saturating_mul(u64::from(decoded.height()));
    let img = apply_pipeline_ops(decoded, &test.operation.nodes);

    let w = img.width();
    let h = img.height();
    let has_alpha = img.color().has_alpha();
    let (channels, raw) = if has_alpha {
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
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        src_pixels,
        dst_pixels,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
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
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        src_pixels,
        dst_pixels,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
    })
}

fn execute_reference_codec(
    input_bytes: &[u8],
    asset: &AssetSpec,
    test: &TestSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    if asset.format_family == "raw" {
        return execute_raw_unpack(
            input_bytes,
            asset.width,
            asset.height,
            asset.channels,
            produce_oracle_output,
        );
    }
    // Use image-rs with strict limits as canonical reference decoder + DAG evaluator.
    execute_image_rs(input_bytes, asset, test, budget, produce_oracle_output)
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
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
    })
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
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: Some(sub.mem),
        src_pixels,
        dst_pixels: src_pixels,
        src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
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
        let out = execute_image_rs(&png_bytes, &asset, &test, &test.budget, true).unwrap();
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
}
