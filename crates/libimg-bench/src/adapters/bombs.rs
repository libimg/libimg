use super::agent::{agent_context_for_budget, build_agent_dag_doc};
use super::subprocess::{build_subprocess_args, build_subprocess_env};
use super::{AdapterKind, WorkloadOutcome, to_libimg_budget};
use crate::memory::{read_proc_self_mem, run_subprocess_with_memory_probe, tls_alloc_snapshot};
use crate::oracles::{BombGateResult, check_adversarial_budget};
use crate::wasm_runner::{run_headless_chrome_wasm_bomb, run_wasmtime_bomb};
use anyhow::{Result, bail};
use image::ImageReader;
use libimg_bench_schema::{BinarySpec, ResourceBudget};
use std::io::Cursor;
use std::path::Path;
use std::time::{Duration, Instant};

pub(super) fn execute_bomb_workload(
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
            let lib_budget = to_libimg_budget(budget);
            let mem_before = read_proc_self_mem();
            let tls_before = tls_alloc_snapshot();
            let mut probe_over_read: Option<u64> = None;
            let t0 = Instant::now();
            // Avoid `anyhow::Error` conversion (and any `RUST_BACKTRACE` capture) inside the
            // timed header-abort window, and stop the clock before formatting rejection strings.
            let (elapsed, res): (Duration, Result<(), String>) = match adapter {
                AdapterKind::LibimgAgent => {
                    let ctx = agent_context_for_budget(&lib_budget)?;
                    match libimg_agent::probe_bytes(input_bytes, &ctx) {
                        Ok(probe) => {
                            if probe.bytes_read > 65_536 {
                                probe_over_read = Some(probe.bytes_read);
                            }
                            let dag = build_agent_dag_doc(&[]);
                            match libimg_agent::dry_run_bytes(&dag, Some(input_bytes), &ctx) {
                                Ok(plan) if !plan.verdict.is_pass() => (
                                    t0.elapsed(),
                                    Err(format!(
                                        "agent dry_run rejected bomb: {:?}",
                                        plan.verdict.first_error()
                                    )),
                                ),
                                Ok(_) => {
                                    let img_ctx = libimg::ImgContext::new(lib_budget.clone())?;
                                    let r = img_ctx.decode_bytes(input_bytes);
                                    (t0.elapsed(), r.map(|_| ()).map_err(|e| e.to_string()))
                                }
                                Err(e) => (t0.elapsed(), Err(e.to_string())),
                            }
                        }
                        Err(e) => (t0.elapsed(), Err(e.to_string())),
                    }
                }
                AdapterKind::LibimgRaw if format_family == "dng" => {
                    let r = libimg::raw::decode_dng(input_bytes, &lib_budget);
                    (t0.elapsed(), r.map(|_| ()).map_err(|e| e.to_string()))
                }
                _ => {
                    let r = libimg::check_container_preflight(input_bytes, &lib_budget).and_then(
                        |_| {
                            let ctx = libimg::ImgContext::new(lib_budget.clone())?;
                            ctx.decode_bytes(input_bytes).map(|_| ())
                        },
                    );
                    (t0.elapsed(), r.map_err(|e| e.to_string()))
                }
            };
            let elapsed_ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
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
