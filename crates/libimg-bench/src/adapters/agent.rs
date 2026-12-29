use super::libimg_exec::{execute_libimg_with_simd, finalize_decoded_libimg_outcome};
use super::{WorkloadOutcome, to_libimg_budget};
use crate::oracles::OracleImage;
use anyhow::{Result, bail};
use libimg_bench_schema::{DagNodeSpec, InputSpec, ResourceBudget, ServingTimingMetrics, TestSpec};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub(super) fn agent_context_for_budget(
    lib_budget: &libimg::ResourceBudget,
) -> Result<libimg_agent::AgentContext> {
    libimg_agent::AgentContext::new(lib_budget.clone())
        .map_err(|e| anyhow::anyhow!("invalid libimg-agent resource budget: {e}"))
}

pub(super) fn build_agent_dag_doc(nodes: &[DagNodeSpec]) -> libimg_agent::DagDocument {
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
        sinks: Vec::new(),
        srcset: None,
        mask: None,
    }
}

pub(super) fn execute_libimg_agent(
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
