use crate::adapters::{
    AdapterKind, WorkloadOutcome, WorkloadRequest, execute_workload_once, resolve_adapter,
    supports_zero_preload_tstream,
};
use crate::doctor::{CalibrationMode, DEFAULT_BUNDLE_PREFIX, DoctorOptions, probe_local_host};
use crate::energy::measure_rapl_energy;
use crate::memory::{
    MemoryPassOutput, invoke_isolated_memory_child, read_proc_self_mem, tls_alloc_reset,
    tls_alloc_snapshot,
};
use crate::oracles::{detect_sanitizer_mode, evaluate_oracle};
use crate::procure::validate_rel_path;
use crate::stats::{
    TimingStatsInput, calibrate_empty_loop_ns, check_temp_drift_ok, choose_adaptive_iters,
    compute_timing_stats, read_cpu_freq_mhz, read_process_cpu_time_ns, read_thermal_c,
};
use crate::transport::{
    load_coalesced_range_preflight, load_via_transport, prefault_bytes, stat_stream_transport,
};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use libimg_bench_schema::{
    FidelityMetrics, HostEnvSpec, MemoryMetrics, MultiRepMetrics, ResultsSpec, SCHEMA_VERSION_V1,
    SparseMaskMetrics, TimingMetrics, TransportProfile, TrialSpec,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::hint::black_box;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchPass {
    Timing,
    Memory,
    PmuEnergy,
    Oracle,
}

impl BenchPass {
    pub fn parse_list(raw: &[String]) -> Result<Vec<Self>> {
        if raw.is_empty() {
            return Ok(vec![
                Self::Timing,
                Self::Memory,
                Self::PmuEnergy,
                Self::Oracle,
            ]);
        }
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for item in raw {
            let p = match item.trim().to_ascii_lowercase().as_str() {
                "timing" => Self::Timing,
                "memory" => Self::Memory,
                "pmu_energy" | "energy" => Self::PmuEnergy,
                "oracle" => Self::Oracle,
                other => {
                    bail!("unsupported pass '{other}' (expected timing|memory|pmu_energy|oracle)")
                }
            };
            if seen.insert(p) {
                out.push(p);
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProtocolOverrides {
    pub warmup_ms: Option<u64>,
    pub min_sample_ms: Option<u64>,
    pub max_sample_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorkerRequest {
    ProbeHost,
    ExecuteTrial {
        run_id: String,
        trial: Box<TrialSpec>,
        passes: Vec<BenchPass>,
        asset_rel_path: String,
        protocol: ProtocolOverrides,
        seed: u64,
    },
    Shutdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorkerEvent {
    HostProbed {
        host_env: Box<HostEnvSpec>,
        host_env_sha256: String,
    },
    TrialStarted {
        trial_id: String,
    },
    TrialResult {
        result: Box<ResultsSpec>,
    },
    TrialError {
        trial_id: String,
        error: String,
    },
    Done,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemChildRequest {
    pub trial: Box<TrialSpec>,
    pub asset_path: PathBuf,
    pub work_dir: PathBuf,
}

/// Exclusive advisory host lock (`flock`) held for the duration of a worker session.
pub struct WorkerHostLock {
    file: File,
    pub lock_path: PathBuf,
}

impl WorkerHostLock {
    pub fn acquire(work_dir: &Path) -> Result<Self> {
        fs::create_dir_all(work_dir)
            .with_context(|| format!("creating worker work_dir {}", work_dir.display()))?;
        let lock_path = work_dir.join(".libimg-bench-worker.lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("opening worker lock {}", lock_path.display()))?;

        #[cfg(unix)]
        {
            rustix::io::retry_on_intr(|| {
                rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive)
            })
            .with_context(|| {
                format!(
                    "another libimg-bench worker holds exclusive host lock {}",
                    lock_path.display()
                )
            })?;
        }

        Ok(Self { file, lock_path })
    }
}

impl Drop for WorkerHostLock {
    fn drop(&mut self) {
        // `flock(2)` locks live on the open file description (OFD), not the fd. Even with
        // `O_CLOEXEC`, a concurrent thread spawning a subprocess (`clone`/`fork` without
        // `CLONE_FILES`) briefly duplicates this fd before `execve` closes it; relying on
        // `close(2)` alone leaves `LOCK_EX` held until the child calls `execve` or exits.
        // Each `WorkerHostLock` owns a distinct private OFD, so explicit `LOCK_UN` releases
        // the lock immediately without affecting any other holder.
        #[cfg(unix)]
        {
            let _ = rustix::io::retry_on_intr(|| {
                rustix::fs::flock(&self.file, rustix::fs::FlockOperation::Unlock)
            });
        }
        #[cfg(not(unix))]
        {
            let _ = &self.file;
        }
    }
}

/// Run the headless JSONL stdio worker endpoint (`libimg-bench worker --stdio --work-dir ...`).
pub fn run_worker_stdio(work_dir: &Path, corpus_dir: Option<&Path>) -> Result<()> {
    let _lock = WorkerHostLock::acquire(work_dir)?;
    let base_corpus = corpus_dir.unwrap_or(work_dir);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res.context("reading WorkerRequest from stdin")?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: WorkerRequest =
            serde_json::from_str(trimmed).context("parsing WorkerRequest JSON")?;
        match req {
            WorkerRequest::ProbeHost => {
                let doc = probe_local_host(&DoctorOptions {
                    hosts: vec!["local".to_string()],
                    bundle_prefix: PathBuf::from(DEFAULT_BUNDLE_PREFIX),
                    calibration: CalibrationMode::Quick,
                    baseline_paths: Vec::new(),
                })?;
                write_worker_event(
                    &mut out,
                    &WorkerEvent::HostProbed {
                        host_env: Box::new(doc.host_env),
                        host_env_sha256: doc.host_env_sha256,
                    },
                )?;
            }
            WorkerRequest::ExecuteTrial {
                run_id,
                trial,
                passes,
                asset_rel_path,
                protocol,
                seed,
            } => {
                let trial_id = trial.trial_id.clone();
                write_worker_event(
                    &mut out,
                    &WorkerEvent::TrialStarted {
                        trial_id: trial_id.clone(),
                    },
                )?;
                if let Err(e) = trial
                    .validate()
                    .map_err(|e| anyhow::anyhow!("invalid trial: {e}"))
                    .and_then(|()| validate_rel_path(&asset_rel_path, "asset_rel_path"))
                {
                    write_worker_event(
                        &mut out,
                        &WorkerEvent::TrialError {
                            trial_id,
                            error: e.to_string(),
                        },
                    )?;
                    continue;
                }
                let asset_path = resolve_worker_asset_path(
                    base_corpus,
                    &asset_rel_path,
                    &trial.input.assets[0].sha256,
                );
                match execute_trial_locally(
                    &run_id,
                    &trial,
                    &passes,
                    &asset_path,
                    work_dir,
                    &protocol,
                    seed,
                ) {
                    Ok(res) => {
                        write_worker_event(
                            &mut out,
                            &WorkerEvent::TrialResult {
                                result: Box::new(res),
                            },
                        )?;
                    }
                    Err(e) => {
                        write_worker_event(
                            &mut out,
                            &WorkerEvent::TrialError {
                                trial_id,
                                error: format!("{e:#}"),
                            },
                        )?;
                    }
                }
            }
            WorkerRequest::Shutdown => {
                write_worker_event(&mut out, &WorkerEvent::Done)?;
                break;
            }
        }
    }
    Ok(())
}

fn write_worker_event<W: Write>(w: &mut W, ev: &WorkerEvent) -> Result<()> {
    serde_json::to_writer(&mut *w, ev)?;
    w.write_all(b"\n")?;
    w.flush()?;
    Ok(())
}

/// Entrypoint for isolated child process `libimg-bench worker --exec-mem-trial`.
pub fn exec_isolated_memory_trial_stdio() -> Result<()> {
    let mut raw = Vec::new();
    io::stdin()
        .read_to_end(&mut raw)
        .context("reading MemChildRequest from stdin")?;
    let req: MemChildRequest =
        serde_json::from_slice(&raw).context("parsing MemChildRequest JSON")?;
    req.trial
        .validate()
        .map_err(|e| anyhow::anyhow!("invalid trial in isolated memory child: {e}"))?;

    let adapter = resolve_adapter(&req.trial.binary, &req.work_dir)?
        .context("binary adapter unavailable in isolated memory child")?;
    let asset = &req.trial.input.assets[0];
    let (input_bytes, _t_metrics) =
        if supports_zero_preload_tstream(&adapter, &req.trial.input, &req.trial.test)
            && req.asset_path.is_file()
        {
            (
                Vec::new(),
                stat_stream_transport(&req.asset_path, asset.theoretical_min_bytes_for_op)?,
            )
        } else if req.trial.input.transport.profile == TransportProfile::TRangeHttp
            && req
                .trial
                .test
                .operation
                .nodes
                .iter()
                .any(|n| n.op == "range_coalesce")
        {
            load_coalesced_range_preflight(&req.asset_path, &req.trial.input.transport)?
        } else {
            load_via_transport(
                &req.asset_path,
                &req.trial.input.transport,
                asset.theoretical_min_bytes_for_op,
            )?
        };

    let baseline_proc = read_proc_self_mem();
    tls_alloc_reset();

    let outcome = execute_workload_once(WorkloadRequest {
        adapter: &adapter,
        binary: &req.trial.binary,
        input: &req.trial.input,
        test: &req.trial.test,
        asset_path: &req.asset_path,
        input_bytes: &input_bytes,
        threads: req.trial.execution.threads,
        worker_pool_m: req.trial.execution.worker_pool_m,
        produce_oracle_output: false,
    })?;

    let tls = tls_alloc_snapshot();
    let after_proc = read_proc_self_mem();

    let sub_hwm = outcome.subprocess_mem.map_or(0, |m| m.vm_hwm_bytes);
    let hwm_delta = after_proc
        .vm_hwm_bytes
        .saturating_sub(baseline_proc.vm_rss_bytes);
    let vm_hwm_bytes = after_proc.vm_hwm_bytes.max(sub_hwm);
    let peak_live_bytes = tls.peak_live_bytes.max(sub_hwm).max(hwm_delta);
    let total_alloc_bytes = tls.total_alloc_bytes.max(peak_live_bytes);
    let alloc_count = tls.alloc_count;
    let canonical_bytes = u64::from(asset.width)
        .saturating_mul(u64::from(asset.height))
        .saturating_mul(u64::from(asset.channels.max(1)))
        .max(1);
    let wsa = (peak_live_bytes as f64) / (canonical_bytes as f64);

    let (crash_or_ub, bomb_leaked, abort_latency_ns, abort_peak_bytes, bomb_gate) =
        if let Some(bg) = outcome.bomb_gate {
            (
                bg.crash_or_ub,
                bg.leaked_bytes,
                Some(bg.abort_latency_ns),
                Some(bg.abort_peak_bytes),
                Some(bg),
            )
        } else {
            (false, tls.live_bytes, None, None, None)
        };

    let out = MemoryPassOutput {
        memory: MemoryMetrics {
            vm_hwm_bytes,
            rss_baseline_bytes: baseline_proc.vm_rss_bytes,
            peak_live_bytes,
            total_alloc_bytes,
            alloc_count,
            wsa,
            temp_disk_bytes: outcome.temp_disk_bytes,
            major_page_faults: after_proc
                .major_page_faults
                .saturating_sub(baseline_proc.major_page_faults)
                .max(outcome.subprocess_mem.map_or(0, |m| m.major_page_faults)),
            minor_page_faults: after_proc
                .minor_page_faults
                .saturating_sub(baseline_proc.minor_page_faults)
                .max(outcome.subprocess_mem.map_or(0, |m| m.minor_page_faults)),
            vram_peak_bytes: outcome.vram_peak_bytes,
            h2d_bytes: outcome.h2d_bytes,
            d2h_bytes: outcome.d2h_bytes,
        },
        leaked_bytes: bomb_leaked
            .max(tls.live_bytes)
            .max(outcome.gpu_leaked_bytes.unwrap_or(0)),
        crash_or_ub,
        abort_latency_ns,
        abort_peak_bytes,
        bomb_gate,
    };

    serde_json::to_writer(io::stdout(), &out)?;
    Ok(())
}

/// Execute all requested orthogonal passes for a single validated `TrialSpec` locally.
pub fn execute_trial_locally(
    run_id: &str,
    trial: &TrialSpec,
    passes: &[BenchPass],
    asset_path: &Path,
    work_dir: &Path,
    protocol: &ProtocolOverrides,
    seed: u64,
) -> Result<ResultsSpec> {
    trial.validate()?;
    let adapter = resolve_adapter(&trial.binary, work_dir)?.with_context(|| {
        format!(
            "binary '{}' is not available on this host",
            trial.binary.binary_id
        )
    })?;

    let started_at_utc = Utc::now().to_rfc3339();
    let trial_date_utc = started_at_utc.get(..10).unwrap_or("1970-01-01").to_string();

    let asset = &trial.input.assets[0];
    let (input_bytes, transport_metrics) =
        if supports_zero_preload_tstream(&adapter, &trial.input, &trial.test)
            && asset_path.is_file()
        {
            (
                Vec::new(),
                stat_stream_transport(asset_path, asset.theoretical_min_bytes_for_op)?,
            )
        } else if trial.input.transport.profile == TransportProfile::TRangeHttp
            && trial
                .test
                .operation
                .nodes
                .iter()
                .any(|n| n.op == "range_coalesce")
        {
            load_coalesced_range_preflight(asset_path, &trial.input.transport)?
        } else {
            load_via_transport(
                asset_path,
                &trial.input.transport,
                asset.theoretical_min_bytes_for_op,
            )?
        };
    if !input_bytes.is_empty() {
        prefault_bytes(&input_bytes);
    }

    let pass_set: BTreeSet<BenchPass> = passes.iter().copied().collect();
    let pre_temp_c = read_thermal_c();
    let pre_freq_mhz = read_cpu_freq_mhz();

    // ---- Pass 1: Timing ----
    let timing_ran = pass_set.contains(&BenchPass::Timing);
    let (mut timing, throughput, single_iter_ns, last_outcome) = if timing_ran {
        run_timing_pass(trial, &adapter, asset_path, &input_bytes, protocol, seed)?
    } else {
        let t_probe = Instant::now();
        let single_outcome = execute_workload_once(WorkloadRequest {
            adapter: &adapter,
            binary: &trial.binary,
            input: &trial.input,
            test: &trial.test,
            asset_path,
            input_bytes: &input_bytes,
            threads: trial.execution.threads,
            worker_pool_m: trial.execution.worker_pool_m,
            produce_oracle_output: false,
        })?;
        let probe_ns = u64::try_from(t_probe.elapsed().as_nanos())
            .unwrap_or(1)
            .max(1);
        let (t, tp) = compute_timing_stats(TimingStatsInput {
            samples_ns: &[probe_ns],
            iters_per_run: 1,
            cpu_time_ns: probe_ns,
            src_pixels: single_outcome.src_pixels,
            dst_pixels: single_outcome.dst_pixels,
            src_bytes: single_outcome.src_bytes,
            dst_bytes: single_outcome.dst_bytes,
            bootstrap_seed: seed,
        })?;
        (t, tp, probe_ns, single_outcome)
    };
    if timing.serving.is_none()
        && let Some(st) = last_outcome.serving_timing.clone()
    {
        timing.serving = Some(st);
    }
    if timing.gpu.is_none()
        && let Some(gt) = last_outcome.gpu_timing.clone()
    {
        timing.gpu = Some(gt);
    }
    if timing.cold_init_ns.is_none()
        && let Some(ref gt) = timing.gpu
    {
        timing.cold_init_ns = Some(gt.t_cold_init_ns);
    }
    let mut transport_metrics = transport_metrics;
    if let Some(ingest_b) = last_outcome.header_ingest_bytes {
        transport_metrics.header_ingest_bytes = ingest_b;
    }

    let post_temp_c = read_thermal_c();
    let post_freq_mhz = read_cpu_freq_mhz();
    let temp_drift_ok = check_temp_drift_ok(pre_temp_c, post_temp_c, 5.0);

    // ---- Pass 2: Memory (fresh isolated subprocess) ----
    let mem_out = if pass_set.contains(&BenchPass::Memory) {
        invoke_isolated_memory_child(&MemChildRequest {
            trial: Box::new(trial.clone()),
            asset_path: asset_path.to_path_buf(),
            work_dir: work_dir.to_path_buf(),
        })?
    } else {
        MemoryPassOutput {
            memory: MemoryMetrics {
                vm_hwm_bytes: 0,
                rss_baseline_bytes: 0,
                peak_live_bytes: 0,
                total_alloc_bytes: 0,
                alloc_count: 0,
                wsa: 0.0,
                temp_disk_bytes: 0,
                major_page_faults: 0,
                minor_page_faults: 0,
                vram_peak_bytes: last_outcome.vram_peak_bytes,
                h2d_bytes: last_outcome.h2d_bytes,
                d2h_bytes: last_outcome.d2h_bytes,
            },
            leaked_bytes: last_outcome.gpu_leaked_bytes.unwrap_or(0),
            crash_or_ub: false,
            abort_latency_ns: None,
            abort_peak_bytes: None,
            bomb_gate: None,
        }
    };

    // ---- Pass 3: PMU / RAPL Energy (sustained >= 1.0 s window, None when denied) ----
    let energy = if pass_set.contains(&BenchPass::PmuEnergy) {
        measure_rapl_energy(single_iter_ns, timing.median_ns, || {
            let out = execute_workload_once(WorkloadRequest {
                adapter: &adapter,
                binary: &trial.binary,
                input: &trial.input,
                test: &trial.test,
                asset_path,
                input_bytes: &input_bytes,
                threads: trial.execution.threads,
                worker_pool_m: trial.execution.worker_pool_m,
                produce_oracle_output: false,
            })?;
            black_box(out.dst_bytes);
            Ok(())
        })?
    } else {
        None
    };

    // ---- Pass 4: Out-of-Loop Fidelity Oracle + H11 Bomb Gate ----
    let oracle_out = if pass_set.contains(&BenchPass::Oracle) {
        run_oracle_pass(trial, &adapter, asset_path, &input_bytes)?
    } else {
        let mem_bg = mem_out.bomb_gate.clone().or(last_outcome.bomb_gate.clone());
        let passed = mem_bg.as_ref().is_none_or(|bg| {
            bg.rejected && bg.budget_honored && !bg.crash_or_ub && bg.leaked_bytes == 0
        });
        OraclePassOutput {
            fidelity: FidelityMetrics {
                passed,
                oracle_class: trial.test.oracle.class,
                exact_bit_mismatches: None,
                max_abs_err: None,
                rmse: None,
                de00_p95: None,
                de00_max: None,
                ssimulacra2: None,
                butteraugli: None,
                hdr_flip_mean: None,
                bpp: None,
                psnr_db: None,
                stripe_psnr_db: None,
                fc_rms: None,
                de00_mean: None,
                hl_rmse: None,
                output_sha256: None,
            },
            bomb_gate: mem_bg,
            multi_rep: None,
            sparse_mask: None,
            fusion_speedup: None,
            dram_amplification: None,
        }
    };
    let OraclePassOutput {
        fidelity,
        bomb_gate,
        multi_rep: oracle_multi_rep,
        sparse_mask: oracle_sparse_mask,
        fusion_speedup: oracle_fusion_speedup,
        dram_amplification: oracle_dram_amp,
    } = oracle_out;

    let mem_ok = !pass_set.contains(&BenchPass::Memory)
        || (mem_out.memory.peak_live_bytes <= trial.test.budget.max_live_bytes
            && mem_out.memory.vm_hwm_bytes <= trial.test.budget.max_total_bytes
            && mem_out
                .memory
                .vram_peak_bytes
                .is_none_or(|v| v <= trial.test.budget.max_live_bytes));

    let timing_abort_latency_ns = if timing_ran {
        last_outcome.bomb_gate.as_ref().map(|b| b.abort_latency_ns)
    } else {
        None
    };
    let (budget_honored, crash_or_ub, leaked_bytes, abort_latency_ns, abort_peak_bytes) =
        if let Some(bg) = bomb_gate {
            (
                bg.budget_honored && mem_ok,
                bg.crash_or_ub || mem_out.crash_or_ub,
                bg.leaked_bytes.max(mem_out.leaked_bytes),
                Some(resolve_abort_latency_ns(
                    timing_abort_latency_ns,
                    bg.abort_latency_ns,
                )),
                Some(bg.abort_peak_bytes),
            )
        } else {
            (
                mem_ok,
                mem_out.crash_or_ub,
                mem_out.leaked_bytes,
                mem_out.abort_latency_ns,
                mem_out.abort_peak_bytes,
            )
        };

    let mut invalid_reasons = Vec::new();
    if !timing_ran {
        invalid_reasons.push("timing_pass_skipped");
    }
    if crash_or_ub {
        invalid_reasons.push("crash_or_ub=true");
    }
    if !budget_honored {
        invalid_reasons.push("budget_honored=false");
    }
    if leaked_bytes > 0 {
        invalid_reasons.push("leaked_bytes>0");
    }
    if !fidelity.passed {
        invalid_reasons.push("fidelity.passed=false");
    }
    if !temp_drift_ok {
        invalid_reasons.push("temp_drift_ok=false");
    }
    let valid_for_ranking = invalid_reasons.is_empty();
    let invalid_reason = (!valid_for_ranking).then(|| invalid_reasons.join("; "));

    let mut guards = vec!["interleaved_ab_schedule".to_string()];
    if timing_ran && pass_set.contains(&BenchPass::Memory) && pass_set.contains(&BenchPass::Oracle)
    {
        guards.push("four_orthogonal_passes".to_string());
    }
    if pass_set.contains(&BenchPass::Oracle) {
        guards.push("out_of_loop_oracle".to_string());
    }
    if pass_set.contains(&BenchPass::Memory) {
        guards.push("isolated_memory_child".to_string());
    }
    if temp_drift_ok {
        guards.push("thermal_guard_ok".to_string());
    }

    let mut throughput = throughput;
    if throughput.fusion_speedup.is_none() {
        throughput.fusion_speedup = oracle_fusion_speedup.or(last_outcome.fusion_speedup);
    }
    if throughput.dram_amplification.is_none() {
        throughput.dram_amplification = oracle_dram_amp.or(last_outcome.dram_amplification);
    }
    let mut multi_rep = last_outcome.multi_rep.or(oracle_multi_rep);
    if let (Some(mr), Some(e)) = (multi_rep.as_mut(), energy.as_ref())
        && mr.total_all_threads_joules.is_none()
    {
        let joules = (e.total_energy_uj as f64) / 1_000_000.0;
        if joules.is_finite() {
            mr.total_all_threads_joules = Some(joules);
        }
    }

    let finished_at_utc = Utc::now().to_rfc3339();
    let res = ResultsSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: run_id.to_string(),
        trial_id: trial.trial_id.clone(),
        trial_date_utc,
        started_at_utc,
        finished_at_utc,
        trial_spec_sha256: trial.trial_spec_sha256.clone(),
        binary_spec_sha256: trial.binary_spec_sha256.clone(),
        input_spec_sha256: trial.input_spec_sha256.clone(),
        test_spec_sha256: trial.test_spec_sha256.clone(),
        host_env_sha256: trial.host_env_sha256.clone(),
        pre_temp_c,
        post_temp_c,
        pre_freq_mhz,
        post_freq_mhz,
        temp_drift_ok,
        pitfall_guards_passed: guards,
        valid_for_ranking,
        invalid_reason,
        budget_honored,
        leaked_bytes,
        crash_or_ub,
        abort_latency_ns,
        abort_peak_bytes,
        sanitizer_mode: detect_sanitizer_mode(),
        timing,
        throughput,
        memory: mem_out.memory,
        multi_rep,
        sparse_mask: oracle_sparse_mask.or(last_outcome.sparse_mask),
        transport: transport_metrics,
        fidelity,
        energy,
    };
    res.validate()?;
    Ok(res)
}

fn run_timing_pass(
    trial: &TrialSpec,
    adapter: &AdapterKind,
    asset_path: &Path,
    input_bytes: &[u8],
    protocol: &ProtocolOverrides,
    seed: u64,
) -> Result<(
    TimingMetrics,
    libimg_bench_schema::ThroughputMetrics,
    u64,
    WorkloadOutcome,
)> {
    let timer_overhead_ns = calibrate_empty_loop_ns();
    let warmup_iters = trial.execution.warmup_iters.max(1);
    let warmup_ms = protocol.warmup_ms.unwrap_or(0);
    let min_sample_ms = protocol.min_sample_ms.unwrap_or(50);
    let max_sample_ms = protocol.max_sample_ms.unwrap_or(5_000);

    let n_samples = trial.execution.min_samples.max(1) as usize;
    if let AdapterKind::Wasm {
        wasm_path,
        chrome_bundle,
    } = adapter
        && trial.input.bomb_class.is_none()
        && trial.test.multi_rep.is_none()
        && trial.input.assets[0].format_family != "mask"
    {
        let extra = vec![asset_path.to_string_lossy().to_string()];
        let simd128 = !matches!(
            trial.binary.fairness_tier,
            libimg_bench_schema::FairnessTier::WasmScalar
        );
        let timeout = Duration::from_millis(trial.test.budget.max_wall_ms.max(2_000));
        let asset = &trial.input.assets[0];
        let w = if let Some(bundle) = chrome_bundle {
            let lib_budget =
                crate::adapters::to_libimg_budget(&trial.test.budget).clamped_for_wasm32();
            let budget_json = serde_json::to_string(&lib_budget)?;
            let format_hint = match asset.format_family.as_str() {
                "png" | "jpeg" | "webp" | "gif" | "qoi" | "pnm" | "tiff" | "exr" | "dng"
                | "bmp" | "tga" | "hdr" | "ico" | "avif" => Some(asset.format_family.as_str()),
                _ => None,
            };
            let (chrome_out, _, _ver) = crate::wasm_runner::run_headless_chrome_wasm_bench(
                crate::wasm_runner::ChromeWasmBenchReq {
                    bundle,
                    input_bytes,
                    expected_channels: asset.channels.max(1),
                    format_hint,
                    budget_json: Some(&budget_json),
                    warmup_iters,
                    timed_runs: u32::try_from(n_samples).unwrap_or(15).min(31),
                    produce_oracle_output: false,
                    timeout,
                },
            )?
            .context("headless Chrome executable not available for WASM timing pass")?;
            chrome_out
        } else if let Some(wt) = crate::wasm_runner::run_wasmtime_bench(
            wasm_path,
            &extra,
            simd128,
            warmup_iters,
            u32::try_from(n_samples).unwrap_or(31),
            timeout,
        )? {
            wt
        } else {
            bail!("wasmtime executable not found on PATH for WASM timing pass");
        };
        let px = u64::from(asset.width)
            .saturating_mul(u64::from(asset.height))
            .saturating_mul(u64::from(asset.frames));
        let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);
        let dst_bytes = px.saturating_mul(u64::from(asset.channels.max(1)));
        let (mut timing, throughput) = compute_timing_stats(TimingStatsInput {
            samples_ns: &w.samples_ns,
            iters_per_run: 1,
            cpu_time_ns: 0,
            src_pixels: px,
            dst_pixels: px,
            src_bytes,
            dst_bytes,
            bootstrap_seed: seed,
        })?;
        timing.wasm = Some(w.wasm_timing.clone());
        let median_ns = timing.median_ns;
        let outcome = WorkloadOutcome {
            output_image: None,
            multi_rep: None,
            sparse_mask: None,
            bomb_gate: None,
            wasm_output: Some(w),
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
        };
        return Ok((timing, throughput, median_ns, outcome));
    }

    let warmup_start = Instant::now();
    let mut last_outcome = None;
    for _ in 0..warmup_iters {
        let o = execute_workload_once(WorkloadRequest {
            adapter,
            binary: &trial.binary,
            input: &trial.input,
            test: &trial.test,
            asset_path,
            input_bytes,
            threads: trial.execution.threads,
            worker_pool_m: trial.execution.worker_pool_m,
            produce_oracle_output: false,
        })?;
        black_box(o.dst_bytes);
        last_outcome = Some(o);
    }
    while warmup_ms > 0 && warmup_start.elapsed() < Duration::from_millis(warmup_ms) {
        let o = execute_workload_once(WorkloadRequest {
            adapter,
            binary: &trial.binary,
            input: &trial.input,
            test: &trial.test,
            asset_path,
            input_bytes,
            threads: trial.execution.threads,
            worker_pool_m: trial.execution.worker_pool_m,
            produce_oracle_output: false,
        })?;
        black_box(o.dst_bytes);
        last_outcome = Some(o);
    }

    let iters_per_run =
        choose_adaptive_iters(min_sample_ms, max_sample_ms, timer_overhead_ns, || {
            let o = execute_workload_once(WorkloadRequest {
                adapter,
                binary: &trial.binary,
                input: &trial.input,
                test: &trial.test,
                asset_path,
                input_bytes,
                threads: trial.execution.threads,
                worker_pool_m: trial.execution.worker_pool_m,
                produce_oracle_output: false,
            })?;
            black_box(o.dst_bytes);
            Ok(())
        })?;

    let n_samples = trial.execution.min_samples.max(1) as usize;
    let mut samples_ns = Vec::with_capacity(n_samples);
    let max_wall = Duration::from_secs_f64(trial.execution.max_wall_s.max(1.0));
    let total_start = Instant::now();
    let cpu_before = read_process_cpu_time_ns();
    let mut wasm_metrics = None;
    let mut gpu_samples: Vec<libimg_bench_schema::GpuTimingMetrics> = Vec::new();
    let mut abort_samples_ns: Vec<u64> = Vec::with_capacity(n_samples);

    for sample_idx in 0..n_samples {
        if sample_idx > 0 && total_start.elapsed() >= max_wall {
            break;
        }
        let mut batch_abort_ns: u128 = 0;
        let mut batch_abort_count: u64 = 0;
        let t0 = Instant::now();
        for _ in 0..iters_per_run {
            let o = execute_workload_once(WorkloadRequest {
                adapter,
                binary: &trial.binary,
                input: &trial.input,
                test: &trial.test,
                asset_path,
                input_bytes,
                threads: trial.execution.threads,
                worker_pool_m: trial.execution.worker_pool_m,
                produce_oracle_output: false,
            })?;
            black_box(o.dst_bytes);
            if wasm_metrics.is_none()
                && let Some(ref w) = o.wasm_output
            {
                wasm_metrics = Some(w.wasm_timing.clone());
            }
            if let Some(ref gt) = o.gpu_timing {
                gpu_samples.push(gt.clone());
            }
            if let Some(ref bg) = o.bomb_gate {
                batch_abort_ns = batch_abort_ns.saturating_add(u128::from(bg.abort_latency_ns));
                batch_abort_count = batch_abort_count.saturating_add(1);
            }
            last_outcome = Some(o);
        }
        let batch_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let per_iter_ns = (batch_ns / u64::from(iters_per_run)).max(1);
        samples_ns.push(per_iter_ns);
        if batch_abort_count > 0 {
            let per_iter_abort_ns =
                u64::try_from(batch_abort_ns / u128::from(batch_abort_count)).unwrap_or(u64::MAX);
            abort_samples_ns.push(per_iter_abort_ns.max(1));
        }
    }

    let cpu_after = read_process_cpu_time_ns();
    let cpu_time_ns = cpu_after.saturating_sub(cpu_before);
    let mut outcome = last_outcome.context("timing pass produced no outcome")?;

    let (mut timing, throughput) = compute_timing_stats(TimingStatsInput {
        samples_ns: &samples_ns,
        iters_per_run,
        cpu_time_ns,
        src_pixels: outcome.src_pixels,
        dst_pixels: outcome.dst_pixels,
        src_bytes: outcome.src_bytes,
        dst_bytes: outcome.dst_bytes,
        bootstrap_seed: seed,
    })?;
    timing.wasm = wasm_metrics;
    timing.serving = outcome.serving_timing.clone();
    timing.gpu = median_gpu_timing(&gpu_samples).or_else(|| outcome.gpu_timing.clone());
    if let Some(ref gt) = timing.gpu {
        timing.cold_init_ns = Some(gt.t_cold_init_ns);
    }
    if let (Some(bg), Some(median_abort_ns)) = (
        outcome.bomb_gate.as_mut(),
        median_abort_latency_ns(&abort_samples_ns),
    ) {
        bg.abort_latency_ns = median_abort_ns;
    }
    let median_ns = timing.median_ns;
    Ok((timing, throughput, median_ns, outcome))
}

fn median_abort_latency_ns(samples: &[u64]) -> Option<u64> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    Some(crate::stats::median_sorted_u64(&sorted).max(1))
}

/// Prefer the warmed-up Pass 1 median `abort_latency_ns` when the timing pass ran so a single-shot
/// Pass 4 oracle call cannot turn an OS scheduler preemption into a spurious H11 latency spike;
/// fall back to the oracle/memory pass measurement when timing was skipped.
fn resolve_abort_latency_ns(timing_median_ns: Option<u64>, fallback_ns: u64) -> u64 {
    timing_median_ns.unwrap_or(fallback_ns)
}

fn median_gpu_timing(
    samples: &[libimg_bench_schema::GpuTimingMetrics],
) -> Option<libimg_bench_schema::GpuTimingMetrics> {
    if samples.is_empty() {
        return None;
    }
    let median_of = |mut vals: Vec<u64>| -> u64 {
        vals.sort_unstable();
        crate::stats::median_sorted_u64(&vals)
    };
    let median_opt = |mut vals: Vec<u64>| -> Option<u64> {
        if vals.is_empty() {
            None
        } else {
            vals.sort_unstable();
            Some(crate::stats::median_sorted_u64(&vals))
        }
    };
    Some(libimg_bench_schema::GpuTimingMetrics {
        t_cold_init_ns: median_of(samples.iter().map(|s| s.t_cold_init_ns).collect()),
        t_kernel_pipelined_ns: median_of(samples.iter().map(|s| s.t_kernel_pipelined_ns).collect()),
        t_e2e_host_pageable_ns: median_of(
            samples.iter().map(|s| s.t_e2e_host_pageable_ns).collect(),
        ),
        t_e2e_host_pinned_ns: median_of(samples.iter().map(|s| s.t_e2e_host_pinned_ns).collect()),
        t_e2e_unified_shared_ns: median_opt(
            samples
                .iter()
                .filter_map(|s| s.t_e2e_unified_shared_ns)
                .collect(),
        ),
        t_chain_k_ns: median_opt(samples.iter().filter_map(|s| s.t_chain_k_ns).collect()),
    })
}

struct OraclePassOutput {
    fidelity: FidelityMetrics,
    bomb_gate: Option<crate::oracles::BombGateResult>,
    multi_rep: Option<MultiRepMetrics>,
    sparse_mask: Option<SparseMaskMetrics>,
    fusion_speedup: Option<f64>,
    dram_amplification: Option<f64>,
}

fn run_oracle_pass(
    trial: &TrialSpec,
    adapter: &AdapterKind,
    asset_path: &Path,
    input_bytes: &[u8],
) -> Result<OraclePassOutput> {
    let cand_outcome = execute_workload_once(WorkloadRequest {
        adapter,
        binary: &trial.binary,
        input: &trial.input,
        test: &trial.test,
        asset_path,
        input_bytes,
        threads: trial.execution.threads,
        worker_pool_m: trial.execution.worker_pool_m,
        produce_oracle_output: true,
    })?;

    if let Some(bg) = cand_outcome.bomb_gate {
        return Ok(OraclePassOutput {
            fidelity: FidelityMetrics {
                passed: bg.rejected && bg.budget_honored && !bg.crash_or_ub && bg.leaked_bytes == 0,
                oracle_class: trial.test.oracle.class,
                exact_bit_mismatches: None,
                max_abs_err: None,
                rmse: None,
                de00_p95: None,
                de00_max: None,
                ssimulacra2: None,
                butteraugli: None,
                hdr_flip_mean: None,
                bpp: None,
                psnr_db: None,
                stripe_psnr_db: None,
                fc_rms: None,
                de00_mean: None,
                hl_rmse: None,
                output_sha256: None,
            },
            bomb_gate: Some(bg),
            multi_rep: cand_outcome.multi_rep,
            sparse_mask: cand_outcome.sparse_mask,
            fusion_speedup: cand_outcome.fusion_speedup,
            dram_amplification: cand_outcome.dram_amplification,
        });
    }

    let ref_outcome = execute_workload_once(WorkloadRequest {
        adapter: &AdapterKind::ReferenceOracle,
        binary: &trial.binary,
        input: &trial.input,
        test: &trial.test,
        asset_path,
        input_bytes,
        threads: 1,
        worker_pool_m: 1,
        produce_oracle_output: true,
    })?;

    let bpp = {
        let px = cand_outcome.src_pixels.max(1) as f64;
        let payload_len = if input_bytes.is_empty() {
            fs::metadata(asset_path)
                .map(|m| m.len())
                .unwrap_or(trial.input.assets[0].byte_len)
        } else {
            input_bytes.len() as u64
        };
        Some(((payload_len as f64) * 8.0) / px)
    };

    let fidelity = match (ref_outcome.output_image, cand_outcome.output_image) {
        (Some(ref_img), Some(cand_img)) => {
            evaluate_oracle(&trial.test.oracle, &ref_img, &cand_img, bpp)?
        }
        (_, None) | (None, _) => FidelityMetrics {
            passed: false,
            oracle_class: trial.test.oracle.class,
            exact_bit_mismatches: None,
            max_abs_err: None,
            rmse: None,
            de00_p95: None,
            de00_max: None,
            ssimulacra2: None,
            butteraugli: None,
            hdr_flip_mean: None,
            bpp,
            psnr_db: None,
            stripe_psnr_db: None,
            fc_rms: None,
            de00_mean: None,
            hl_rmse: None,
            output_sha256: None,
        },
    };
    Ok(OraclePassOutput {
        fidelity,
        bomb_gate: None,
        multi_rep: cand_outcome.multi_rep,
        sparse_mask: cand_outcome.sparse_mask,
        fusion_speedup: cand_outcome.fusion_speedup,
        dram_amplification: cand_outcome.dram_amplification,
    })
}

fn resolve_worker_asset_path(base_corpus: &Path, asset_rel_path: &str, sha256: &str) -> PathBuf {
    let direct = base_corpus.join(asset_rel_path);
    if direct.is_file() {
        return direct;
    }
    let mat = base_corpus.join("materialized").join(asset_rel_path);
    if mat.is_file() {
        return mat;
    }
    let cas = base_corpus.join("cas").join(sha256);
    if cas.is_file() {
        return cas;
    }
    let sha = base_corpus.join("sha256").join(sha256);
    if sha.is_file() {
        return sha;
    }
    direct
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn worker_host_lock_prevents_concurrent_exclusive_holders() {
        let tmp = TempDir::new().unwrap();
        let lock1 = WorkerHostLock::acquire(tmp.path()).unwrap();
        assert!(lock1.lock_path.exists());
        let lock2 = WorkerHostLock::acquire(tmp.path());
        assert!(
            lock2.is_err(),
            "second exclusive flock on same work_dir must fail"
        );
        drop(lock1);
        WorkerHostLock::acquire(tmp.path())
            .expect("re-acquiring exclusive flock after drop must succeed");
    }

    #[cfg(unix)]
    #[test]
    fn worker_host_lock_drop_unlocks_with_duplicated_ofd() {
        // Simulates a concurrent thread's `Command::spawn` (`clone`/`fork` without
        // `CLONE_FILES`) holding a duplicated fd to the same open file description
        // in the window before `execve` closes `O_CLOEXEC` descriptors.
        let tmp = TempDir::new().unwrap();
        let lock1 = WorkerHostLock::acquire(tmp.path()).unwrap();
        let dup_fd = lock1.file.try_clone().unwrap();
        assert!(
            WorkerHostLock::acquire(tmp.path()).is_err(),
            "second exclusive flock must fail while lock1 is alive"
        );
        drop(lock1);
        let lock3 = WorkerHostLock::acquire(tmp.path())
            .expect("dropping WorkerHostLock must unlock OFD immediately despite duplicated fd");
        drop(dup_fd);
        assert!(
            WorkerHostLock::acquire(tmp.path()).is_err(),
            "new holder lock3 must remain exclusive after stale duplicated fd closes"
        );
        drop(lock3);
    }

    #[cfg(unix)]
    #[test]
    fn worker_host_lock_reacquire_under_concurrent_spawn() {
        use std::process::Command;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let spawner = std::thread::spawn(move || {
            for _ in 0..16 {
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                let _ = Command::new("true").status();
            }
        });

        let tmp = TempDir::new().unwrap();
        for i in 0..64 {
            let lock = WorkerHostLock::acquire(tmp.path())
                .unwrap_or_else(|err| panic!("acquire iteration {i} failed: {err:#}"));
            drop(lock);
        }
        stop.store(true, Ordering::Relaxed);
        spawner.join().unwrap();
    }

    #[test]
    fn omitted_timing_pass_marks_result_invalid_for_ranking() {
        let tmp = TempDir::new().unwrap();
        let asset_path = tmp.path().join("s.png");
        let img = image::RgbImage::from_fn(8, 8, |x, y| {
            image::Rgb([(x * 16) as u8, (y * 16) as u8, 64])
        });
        image::DynamicImage::ImageRgb8(img)
            .save(&asset_path)
            .unwrap();
        let bytes = std::fs::read(&asset_path).unwrap();
        let sha = crate::procure::sha256_bytes(&bytes);

        let bin = crate::runner::reference_binary_spec();
        let host = crate::doctor::probe_local_host(&crate::doctor::DoctorOptions {
            hosts: vec!["local".to_string()],
            bundle_prefix: PathBuf::from(crate::doctor::DEFAULT_BUNDLE_PREFIX),
            calibration: crate::doctor::CalibrationMode::Quick,
            baseline_paths: vec![],
        })
        .unwrap()
        .host_env;
        let input = libimg_bench_schema::InputSpec {
            schema_version: libimg_bench_schema::SCHEMA_VERSION_V1.to_string(),
            input_id: "in_png".to_string(),
            corpus_slice: libimg_bench_schema::CorpusSlice::CiFast,
            size_class: libimg_bench_schema::SizeClass::S0,
            assets: vec![libimg_bench_schema::AssetSpec {
                asset_id: "s".to_string(),
                sha256: sha,
                byte_len: u64::try_from(bytes.len()).unwrap(),
                format_family: "png".to_string(),
                format_variant: "rgb8".to_string(),
                bitstream_tier: libimg_bench_schema::BitstreamTier::A,
                tile_grid: None,
                width: 8,
                height: 8,
                frames: 1,
                channels: 3,
                sample_type: "u8".to_string(),
                layout: "interleaved".to_string(),
                alpha_mode: "none".to_string(),
                color: libimg_bench_schema::ColorMetadata {
                    primaries: "srgb".to_string(),
                    transfer: "srgb".to_string(),
                    cicp: Some([1, 13, 0, 1]),
                    icc_sha256: None,
                    has_gain_map: false,
                },
                cfa_pattern: None,
                theoretical_min_bytes_for_op: 1,
                derived_from: None,
            }],
            bomb_class: None,
            transport: libimg_bench_schema::TransportSpec {
                profile: libimg_bench_schema::TransportProfile::TMem,
                api: "memory_slice".to_string(),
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
        let test = libimg_bench_schema::TestSpec {
            schema_version: libimg_bench_schema::SCHEMA_VERSION_V1.to_string(),
            test_id: "t_no_timing".to_string(),
            tier: libimg_bench_schema::BenchTier::MicroKernel,
            comparison_mode: libimg_bench_schema::ComparisonMode::KernelEquivalent,
            math_contract: libimg_bench_schema::MathContract {
                working_precision: "u8".to_string(),
                transfer_space: "encoded_srgb".to_string(),
                alpha_mode: "none".to_string(),
                filter: None,
                allow_shrink_on_load: false,
                allow_fast_dct_or_upsample: false,
            },
            operation: libimg_bench_schema::OperationSpec {
                kind: libimg_bench_schema::OperationKind::BuiltinDag,
                nodes: vec![libimg_bench_schema::DagNodeSpec {
                    id: "n0".to_string(),
                    op: "decode".to_string(),
                    params: std::collections::BTreeMap::new(),
                }],
                edges: vec![],
                compiled_kernel: None,
            },
            multi_rep: None,
            oracle: libimg_bench_schema::OracleSpec {
                class: libimg_bench_schema::OracleClass::Class1,
                metrics: vec!["exact_bit_mismatches".to_string()],
                thresholds: std::collections::BTreeMap::new(),
            },
            budget: libimg_bench_schema::ResourceBudget {
                max_live_bytes: 64 * 1024 * 1024,
                max_total_bytes: 128 * 1024 * 1024,
                max_bytes_read: None,
                max_wall_ms: 5000,
                max_scans: None,
                max_frames: None,
            },
        };
        let trial = TrialSpec::build(
            "trial_no_timing".to_string(),
            bin,
            input,
            test,
            host,
            libimg_bench_schema::ExecutionConfig {
                threads: 1,
                worker_pool_m: 1,
                inner_threads_n: 1,
                warmup_iters: 1,
                min_samples: 3,
                target_rel_ci_pct: 5.0,
                max_wall_s: 5.0,
                cpu_pinning: "none".to_string(),
                interleave_order: "seeded_ab".to_string(),
                cache_policy: libimg_bench_schema::CachePolicy {
                    op_cache_bytes: 0,
                    tile_cache_bytes: 0,
                    rep_cache_multiple: None,
                },
            },
        )
        .unwrap();

        let res = execute_trial_locally(
            "run_test",
            &trial,
            &[BenchPass::Oracle],
            &asset_path,
            tmp.path(),
            &ProtocolOverrides::default(),
            42,
        )
        .unwrap();
        assert!(!res.valid_for_ranking);
        assert!(
            res.invalid_reason
                .as_deref()
                .unwrap_or("")
                .contains("timing_pass_skipped")
        );
    }

    #[test]
    fn abort_latency_prefers_timing_pass_median_over_single_shot_outlier() {
        assert_eq!(median_abort_latency_ns(&[]), None);
        assert_eq!(median_abort_latency_ns(&[0]), Some(1));
        let median = median_abort_latency_ns(&[152_760, 4_200, 3_900, 110_670, 4_500]);
        assert_eq!(median, Some(4_500));
        // Even with a single-shot Pass 4 preemption spike, Pass 1's median wins.
        assert_eq!(resolve_abort_latency_ns(median, 152_760), 4_500);
        // When the timing pass is skipped, fall back to the oracle/memory measurement.
        assert_eq!(resolve_abort_latency_ns(None, 12_345), 12_345);
        // Genuinely slow aborts stay above the 100 us H11 threshold.
        let slow = median_abort_latency_ns(&[210_000, 250_000, 230_000]);
        assert_eq!(resolve_abort_latency_ns(slow, 5_000), 230_000);
    }
}
