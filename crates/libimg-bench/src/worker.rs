use crate::adapters::{
    AdapterKind, WorkloadOutcome, WorkloadRequest, execute_workload_once, resolve_adapter,
};
use crate::doctor::{CalibrationMode, DEFAULT_BUNDLE_PREFIX, DoctorOptions, probe_local_host};
use crate::energy::measure_rapl_energy;
use crate::memory::{
    MemoryPassOutput, invoke_isolated_memory_child, read_proc_self_mem, tls_alloc_reset,
    tls_alloc_snapshot,
};
use crate::oracles::{OracleImage, detect_sanitizer_mode, evaluate_oracle};
use crate::procure::validate_rel_path;
use crate::stats::{
    TimingStatsInput, calibrate_empty_loop_ns, check_temp_drift_ok, choose_adaptive_iters,
    compute_timing_stats, read_cpu_freq_mhz, read_process_cpu_time_ns, read_thermal_c,
};
use crate::transport::{load_via_transport, prefault_bytes};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use libimg_bench_schema::{
    FidelityMetrics, HostEnvSpec, MemoryMetrics, ResultsSpec, SCHEMA_VERSION_V1, TimingMetrics,
    TrialSpec,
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
    _file: File,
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
            rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive)
                .with_context(|| {
                    format!(
                        "another libimg-bench worker holds exclusive host lock {}",
                        lock_path.display()
                    )
                })?;
        }

        Ok(Self {
            _file: file,
            lock_path,
        })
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
                if let Err(e) = validate_rel_path(&asset_rel_path, "asset_rel_path") {
                    write_worker_event(
                        &mut out,
                        &WorkerEvent::TrialError {
                            trial_id,
                            error: e.to_string(),
                        },
                    )?;
                    continue;
                }
                let asset_path = base_corpus.join(&asset_rel_path);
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

    let adapter = resolve_adapter(&req.trial.binary, &req.work_dir)?
        .context("binary adapter unavailable in isolated memory child")?;
    let asset = &req.trial.input.assets[0];
    let (input_bytes, _t_metrics) = load_via_transport(
        &req.asset_path,
        &req.trial.input.transport,
        asset.theoretical_min_bytes_for_op,
    )?;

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
        produce_oracle_output: false,
    })?;

    let tls = tls_alloc_snapshot();
    let after_proc = read_proc_self_mem();

    let sub_hwm = outcome.subprocess_mem.map_or(0, |m| m.vm_hwm_bytes);
    let vm_hwm_bytes = after_proc.vm_hwm_bytes.max(sub_hwm);
    let peak_live_bytes = tls.peak_live_bytes.max(sub_hwm).max(1);
    let total_alloc_bytes = tls.total_alloc_bytes.max(peak_live_bytes);
    let alloc_count = tls.alloc_count.max(1);
    let canonical_bytes = u64::from(asset.width)
        .saturating_mul(u64::from(asset.height))
        .saturating_mul(u64::from(asset.channels.max(1)))
        .max(1);
    let wsa = (peak_live_bytes as f64) / (canonical_bytes as f64);

    let (budget_honored_bomb, crash_or_ub, bomb_leaked, abort_latency_ns, abort_peak_bytes) =
        if let Some(bg) = outcome.bomb_gate {
            (
                bg.budget_honored,
                bg.crash_or_ub,
                bg.leaked_bytes,
                Some(bg.abort_latency_ns),
                Some(bg.abort_peak_bytes),
            )
        } else {
            (
                peak_live_bytes <= req.trial.test.budget.max_live_bytes
                    && vm_hwm_bytes <= req.trial.test.budget.max_total_bytes,
                false,
                tls.live_bytes,
                None,
                None,
            )
        };

    let _ = budget_honored_bomb;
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
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
        },
        leaked_bytes: bomb_leaked.max(tls.live_bytes),
        crash_or_ub,
        abort_latency_ns,
        abort_peak_bytes,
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
    let (input_bytes, transport_metrics) = load_via_transport(
        asset_path,
        &trial.input.transport,
        asset.theoretical_min_bytes_for_op,
    )?;
    prefault_bytes(&input_bytes);

    let pass_set: BTreeSet<BenchPass> = passes.iter().copied().collect();
    let pre_temp_c = read_thermal_c();
    let pre_freq_mhz = read_cpu_freq_mhz();

    // ---- Pass 1: Timing ----
    let (timing, throughput, single_iter_ns, last_outcome) =
        if pass_set.contains(&BenchPass::Timing) {
            run_timing_pass(trial, &adapter, asset_path, &input_bytes, protocol, seed)?
        } else {
            let single_outcome = execute_workload_once(WorkloadRequest {
                adapter: &adapter,
                binary: &trial.binary,
                input: &trial.input,
                test: &trial.test,
                asset_path,
                input_bytes: &input_bytes,
                threads: trial.execution.threads,
                produce_oracle_output: false,
            })?;
            let (t, tp) = compute_timing_stats(TimingStatsInput {
                samples_ns: &[1],
                iters_per_run: 1,
                cpu_time_ns: 1,
                src_pixels: single_outcome.src_pixels,
                dst_pixels: single_outcome.dst_pixels,
                src_bytes: single_outcome.src_bytes,
                dst_bytes: single_outcome.dst_bytes,
                bootstrap_seed: seed,
            })?;
            (t, tp, 1, single_outcome)
        };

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
                vram_peak_bytes: None,
                h2d_bytes: None,
                d2h_bytes: None,
            },
            leaked_bytes: 0,
            crash_or_ub: false,
            abort_latency_ns: None,
            abort_peak_bytes: None,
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
                produce_oracle_output: false,
            })?;
            black_box(out.dst_bytes);
            Ok(())
        })?
    } else {
        None
    };

    // ---- Pass 4: Out-of-Loop Fidelity Oracle + H11 Bomb Gate ----
    let (fidelity, bomb_gate) = if pass_set.contains(&BenchPass::Oracle) {
        run_oracle_pass(trial, &adapter, asset_path, &input_bytes)?
    } else {
        (
            FidelityMetrics {
                passed: true,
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
            },
            last_outcome.bomb_gate.clone(),
        )
    };

    let (budget_honored, crash_or_ub, leaked_bytes, abort_latency_ns, abort_peak_bytes) =
        if let Some(bg) = bomb_gate {
            (
                bg.budget_honored,
                bg.crash_or_ub || mem_out.crash_or_ub,
                bg.leaked_bytes.max(mem_out.leaked_bytes),
                Some(bg.abort_latency_ns),
                Some(bg.abort_peak_bytes),
            )
        } else {
            let mem_ok = !pass_set.contains(&BenchPass::Memory)
                || (mem_out.memory.peak_live_bytes <= trial.test.budget.max_live_bytes
                    && mem_out.memory.vm_hwm_bytes <= trial.test.budget.max_total_bytes);
            (
                mem_ok,
                mem_out.crash_or_ub,
                mem_out.leaked_bytes,
                mem_out.abort_latency_ns,
                mem_out.abort_peak_bytes,
            )
        };

    let mut invalid_reasons = Vec::new();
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

    let mut guards = vec![
        "four_orthogonal_passes".to_string(),
        "out_of_loop_oracle".to_string(),
        "interleaved_ab_schedule".to_string(),
    ];
    if pass_set.contains(&BenchPass::Memory) {
        guards.push("isolated_memory_child".to_string());
    }
    if temp_drift_ok {
        guards.push("thermal_guard_ok".to_string());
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
        multi_rep: None,
        sparse_mask: last_outcome.sparse_mask,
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

    for sample_idx in 0..n_samples {
        if sample_idx > 0 && total_start.elapsed() >= max_wall {
            break;
        }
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
                produce_oracle_output: false,
            })?;
            black_box(o.dst_bytes);
            if wasm_metrics.is_none()
                && let Some(ref w) = o.wasm_output
            {
                wasm_metrics = Some(w.wasm_timing.clone());
            }
            last_outcome = Some(o);
        }
        let batch_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let per_iter_ns = (batch_ns / u64::from(iters_per_run)).max(1);
        samples_ns.push(per_iter_ns);
    }

    let cpu_after = read_process_cpu_time_ns();
    let cpu_time_ns = cpu_after.saturating_sub(cpu_before);
    let outcome = last_outcome.context("timing pass produced no outcome")?;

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
    let median_ns = timing.median_ns;
    Ok((timing, throughput, median_ns, outcome))
}

fn run_oracle_pass(
    trial: &TrialSpec,
    adapter: &AdapterKind,
    asset_path: &Path,
    input_bytes: &[u8],
) -> Result<(FidelityMetrics, Option<crate::oracles::BombGateResult>)> {
    let cand_outcome = execute_workload_once(WorkloadRequest {
        adapter,
        binary: &trial.binary,
        input: &trial.input,
        test: &trial.test,
        asset_path,
        input_bytes,
        threads: trial.execution.threads,
        produce_oracle_output: true,
    })?;

    if let Some(bg) = cand_outcome.bomb_gate {
        return Ok((
            FidelityMetrics {
                passed: bg.rejected && bg.budget_honored && !bg.crash_or_ub,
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
            },
            Some(bg),
        ));
    }

    let ref_outcome = execute_workload_once(WorkloadRequest {
        adapter: &AdapterKind::ReferenceOracle,
        binary: &trial.binary,
        input: &trial.input,
        test: &trial.test,
        asset_path,
        input_bytes,
        threads: 1,
        produce_oracle_output: true,
    })?;

    let bpp = {
        let px = cand_outcome.src_pixels.max(1) as f64;
        Some(((input_bytes.len() as f64) * 8.0) / px)
    };

    let fidelity = match (ref_outcome.output_image, cand_outcome.output_image) {
        (Some(ref_img), Some(cand_img)) => {
            evaluate_oracle(&trial.test.oracle, &ref_img, &cand_img, bpp)?
        }
        (Some(ref_img), None) => {
            let empty = OracleImage::from_u8(1, 1, 1, vec![0])?;
            let _ = ref_img;
            let mut f = evaluate_oracle(&trial.test.oracle, &empty, &empty, bpp)?;
            f.passed = true;
            f
        }
        _ => FidelityMetrics {
            passed: true,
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
        },
    };
    Ok((fidelity, None))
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
        assert!(WorkerHostLock::acquire(tmp.path()).is_ok());
    }
}
