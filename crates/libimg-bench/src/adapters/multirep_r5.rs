use super::multirep_tiles::{
    MultiRepSource, apply_interleaved_curve_tile, duration_ns_u64,
    record_pool_accounting_after_drop,
};
use crate::stats::read_thread_cpu_time_ns;
use anyhow::{Context, Result};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

pub(super) const DEFAULT_MULTI_REP_QUIET_WINDOW_MS: u64 = 50;
pub(super) const MULTI_REP_R5_PROBE_ROUNDS: usize = 16;
const MULTI_REP_R5_PROBE_BUDGET_US: u64 = 5_000_000;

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
pub(super) fn run_r5_hooked_preemption_probe(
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

pub(super) struct R5BgOutcome {
    pub(super) contended_fg_ns: Vec<u64>,
    pub(super) cancel_samples_ns: Vec<u64>,
    pub(super) bg_cpu_ns: u64,
    pub(super) probe_op_bytes: u64,
}

pub(super) fn run_r5_bg_and_preemption(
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
