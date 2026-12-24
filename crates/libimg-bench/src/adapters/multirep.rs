use super::multirep_r5::{
    DEFAULT_MULTI_REP_QUIET_WINDOW_MS, MULTI_REP_R5_PROBE_ROUNDS, run_r5_bg_and_preemption,
    run_r5_hooked_preemption_probe,
};
use super::multirep_tiles::{
    MultiRepSource, apply_interleaved_curve_and_mip1_tile, apply_interleaved_curve_tile,
    apply_mr_curve_u8, apply_planar_curve_tile, consume_pyramid_mip1, duration_ns_u64,
    materialize_oracle_from_planar, mutate_dirty_tiles, read_tile_timed_miss,
    record_pool_accounting_after_drop, run_planar_and_pyramid_fg_pass, select_dirty_indices,
};
use super::{WorkloadOutcome, to_libimg_budget};
use crate::memory::TrackedBuf;
use crate::oracles::OracleImage;
use crate::stats::{median_sorted_u64, percentile_sorted_u64, read_thread_cpu_time_ns};
use anyhow::{Context, Result, bail};
use image::ImageReader;
use libimg_bench_schema::{MultiRepMetrics, MultiRepRegime, MultiRepSpec, ResourceBudget};
use std::hint::black_box;
use std::io::Cursor;
use std::sync::Arc;
use std::time::Instant;

/// Default dirty-tile fraction for `R4`/`R5` when `MultiRepSpec::dirty_frac` is omitted.
pub const DEFAULT_MULTI_REP_DIRTY_FRAC: f64 = 0.01;
const DEFAULT_MULTI_REP_IDLE_GAP_MS: u64 = 500;
const MULTI_REP_R3_K_OPS: usize = 2;
const MULTI_REP_R3_TIMING_REPS: usize = 3;

#[inline]
pub(super) fn safe_ratio(num: f64, den: f64) -> f64 {
    if !num.is_finite() || !den.is_finite() || den <= 0.0 {
        return 0.0;
    }
    let r = num / den;
    if r.is_finite() { r } else { 0.0 }
}

#[inline]
fn saturating_delta_i64(a: u64, b: u64) -> i64 {
    let diff = i128::from(a) - i128::from(b);
    diff.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// Smallest `K >= 1` satisfying `t_conv + K * t_op_opt < K * t_op_src`
/// (`specs/benchmarks.md` §2.2), or `None` when `L_opt` is not faster than `L_src`.
pub(super) fn compute_breakeven_k_star(
    t_conv_ns: u64,
    t_op_opt_ns: u64,
    t_op_src_ns: u64,
) -> Option<u32> {
    if t_op_opt_ns >= t_op_src_ns {
        return None;
    }
    let delta = u128::from(t_op_src_ns - t_op_opt_ns);
    let k = (u128::from(t_conv_ns) / delta).saturating_add(1);
    u32::try_from(k).ok()
}

pub(super) fn execute_libimg_multi_rep(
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

pub(super) fn execute_reference_multi_rep(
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
