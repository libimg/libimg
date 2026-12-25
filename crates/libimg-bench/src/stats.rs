use anyhow::{Result, bail};
use libimg_bench_schema::{ThroughputMetrics, TimingMetrics};
use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

pub const BOOTSTRAP_RESAMPLES: usize = 10_000;

/// Deterministic SplitMix64 PRNG for seeded bootstrap and interleaved A/B ordering.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        let s = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state: s }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_usize_bound(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        usize::try_from(self.next_u64() % (bound as u64)).unwrap_or(0)
    }
}

/// Calibrate the empty-loop timer overhead in nanoseconds per iteration.
pub fn calibrate_empty_loop_ns() -> f64 {
    const ITERS: u64 = 10_000;
    let start = Instant::now();
    for i in 0..ITERS {
        black_box(i);
    }
    let elapsed_ns = start.elapsed().as_nanos() as f64;
    (elapsed_ns / ITERS as f64).max(0.1)
}

/// Read the highest readable thermal sensor temperature in Celsius, if exposed by Linux sysfs.
pub fn read_thermal_c() -> Option<f64> {
    let mut max_c: Option<f64> = None;

    if let Ok(entries) = fs::read_dir("/sys/class/thermal") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("thermal_zone") {
                continue;
            }
            if let Some(c) = read_millideg_celsius(&entry.path().join("temp")) {
                max_c = Some(max_c.map_or(c, |m| m.max(c)));
            }
        }
    }

    if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            if let Ok(files) = fs::read_dir(entry.path()) {
                for f in files.flatten() {
                    let fname = f.file_name();
                    let s = fname.to_string_lossy();
                    if s.starts_with("temp")
                        && s.ends_with("_input")
                        && let Some(c) = read_millideg_celsius(&f.path())
                    {
                        max_c = Some(max_c.map_or(c, |m| m.max(c)));
                    }
                }
            }
        }
    }

    max_c
}

fn read_millideg_celsius(path: &Path) -> Option<f64> {
    let raw = fs::read_to_string(path).ok()?;
    let milli: f64 = raw.trim().parse().ok()?;
    if !milli.is_finite() {
        return None;
    }
    let c = milli / 1000.0;
    if (0.0..=150.0).contains(&c) {
        Some(c)
    } else {
        None
    }
}

/// Read current CPU frequency in MHz from sysfs cpufreq or `/proc/cpuinfo`.
pub fn read_cpu_freq_mhz() -> Option<f64> {
    if let Ok(raw) = fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        && let Ok(khz) = raw.trim().parse::<f64>()
        && khz.is_finite()
        && khz > 0.0
    {
        return Some(khz / 1000.0);
    }
    let cpuinfo = fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut sum = 0.0;
    let mut count = 0usize;
    for line in cpuinfo.lines() {
        if let Some((k, v)) = line.split_once(':')
            && k.trim() == "cpu MHz"
            && let Ok(mhz) = v.trim().parse::<f64>()
            && mhz.is_finite()
            && mhz > 0.0
        {
            sum += mhz;
            count += 1;
        }
    }
    if count > 0 {
        Some(sum / count as f64)
    } else {
        None
    }
}

/// Read cumulative CPU time (in nanoseconds) for the current process on Linux.
pub fn read_process_cpu_time_ns() -> u64 {
    if let Ok(raw) = fs::read_to_string("/proc/self/schedstat")
        && let Some(first) = raw.split_whitespace().next()
        && let Ok(ns) = first.parse::<u64>()
    {
        return ns;
    }
    // Fallback to /proc/self/stat utime + stime (assuming 100 Hz USER_HZ = 10ms/tick)
    if let Ok(raw) = fs::read_to_string("/proc/self/stat")
        && let Some(rparen) = raw.rfind(')')
    {
        let rest: Vec<&str> = raw[rparen + 1..].split_whitespace().collect();
        if rest.len() > 12 {
            let utime = rest[11].parse::<u64>().unwrap_or(0);
            let stime = rest[12].parse::<u64>().unwrap_or(0);
            return utime.saturating_add(stime).saturating_mul(10_000_000);
        }
    }
    0
}

/// Read cumulative CPU time (in nanoseconds) consumed by the calling OS thread.
///
/// Uses `CLOCK_THREAD_CPUTIME_ID` via safe `rustix::time::clock_gettime` on supported Unix
/// targets, returning `0` on platforms without a safe thread CPU-time clock.
pub fn read_thread_cpu_time_ns() -> u64 {
    #[cfg(all(
        unix,
        not(any(
            target_os = "solaris",
            target_os = "illumos",
            target_os = "horizon",
            target_os = "netbsd",
            target_os = "redox",
            target_os = "vita"
        ))
    ))]
    {
        let ts = rustix::time::clock_gettime(rustix::time::ClockId::ThreadCPUTime);
        let secs = u64::try_from(ts.tv_sec).unwrap_or(0);
        let nsecs = u64::try_from(ts.tv_nsec).unwrap_or(0);
        secs.saturating_mul(1_000_000_000).saturating_add(nsecs)
    }
    #[cfg(not(all(
        unix,
        not(any(
            target_os = "solaris",
            target_os = "illumos",
            target_os = "horizon",
            target_os = "netbsd",
            target_os = "redox",
            target_os = "vita"
        ))
    )))]
    {
        0
    }
}

pub fn median_sorted_u64(sorted: &[u64]) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        let a = u128::from(sorted[n / 2 - 1]);
        let b = u128::from(sorted[n / 2]);
        u64::try_from((a + b) / 2).unwrap_or(sorted[n / 2])
    }
}

pub fn percentile_sorted_u64(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let clamped = pct.clamp(0.0, 100.0);
    let idx = ((clamped / 100.0) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Debug, Clone, Copy)]
pub struct TimingStatsInput<'a> {
    pub samples_ns: &'a [u64],
    pub iters_per_run: u32,
    pub cpu_time_ns: u64,
    pub src_pixels: u64,
    pub dst_pixels: u64,
    pub src_bytes: u64,
    pub dst_bytes: u64,
    pub bootstrap_seed: u64,
}

/// Compute `TimingMetrics` and `ThroughputMetrics` from raw per-iteration nanosecond samples.
pub fn compute_timing_stats(
    inp: TimingStatsInput<'_>,
) -> Result<(TimingMetrics, ThroughputMetrics)> {
    let TimingStatsInput {
        samples_ns,
        iters_per_run,
        cpu_time_ns,
        src_pixels,
        dst_pixels,
        src_bytes,
        dst_bytes,
        bootstrap_seed,
    } = inp;
    if samples_ns.is_empty() {
        bail!("compute_timing_stats requires at least one sample");
    }
    let mut sorted = samples_ns.to_vec();
    sorted.sort_unstable();

    let median_ns = median_sorted_u64(&sorted);
    let min_ns = sorted[0];
    let p95_ns = percentile_sorted_u64(&sorted, 95.0);
    let p99_ns = percentile_sorted_u64(&sorted, 99.0);
    let q25 = percentile_sorted_u64(&sorted, 25.0);
    let q75 = percentile_sorted_u64(&sorted, 75.0);
    let iqr_ns = q75.saturating_sub(q25);

    let mut abs_devs: Vec<u64> = sorted.iter().map(|&x| x.abs_diff(median_ns)).collect();
    abs_devs.sort_unstable();
    let mad_ns = median_sorted_u64(&abs_devs);

    let (ci95_low_ns, ci95_high_ns) =
        bootstrap_median_ci95(&sorted, BOOTSTRAP_RESAMPLES, bootstrap_seed);

    let total_wall_ns: u128 = samples_ns
        .iter()
        .map(|&s| u128::from(s) * u128::from(iters_per_run.max(1)))
        .sum();
    let cpu_over_wall = if total_wall_ns > 0 && cpu_time_ns > 0 {
        (cpu_time_ns as f64) / (total_wall_ns as f64)
    } else {
        1.0
    };

    let median_s = (median_ns.max(1) as f64) / 1e9;
    let src_mp_s = (src_pixels as f64 / 1e6) / median_s;
    let dst_mp_s = (dst_pixels as f64 / 1e6) / median_s;
    let src_mb_s = (src_bytes as f64 / (1024.0 * 1024.0)) / median_s;
    let dst_mb_s = (dst_bytes as f64 / (1024.0 * 1024.0)) / median_s;

    let timing = TimingMetrics {
        runs: u32::try_from(samples_ns.len()).unwrap_or(u32::MAX),
        iters_per_run: iters_per_run.max(1),
        median_ns,
        mad_ns,
        iqr_ns,
        ci95_low_ns,
        ci95_high_ns,
        p95_ns,
        p99_ns,
        min_ns,
        cpu_time_ns,
        cpu_over_wall,
        ttff_ns: None,
        cold_init_ns: None,
        strong_scaling_s: None,
        parallel_eff_e: None,
        gpu: None,
        wasm: None,
        serving: None,
        samples_ns: samples_ns.to_vec(),
    };

    let throughput = ThroughputMetrics {
        src_mp_s,
        dst_mp_s,
        src_mb_s,
        dst_mb_s,
        arithmetic_intensity: None,
        dram_amplification: None,
        fusion_speedup: None,
    };

    Ok((timing, throughput))
}

/// 10,000-resample deterministic PRNG nonparametric bootstrap for 95% CI of sample median.
pub fn bootstrap_median_ci95(samples: &[u64], resamples: usize, seed: u64) -> (u64, u64) {
    if samples.is_empty() {
        return (0, 0);
    }
    if samples.len() == 1 || resamples == 0 {
        return (samples[0], samples[0]);
    }
    let n = samples.len();
    let mut rng = SplitMix64::new(seed);
    let mut medians = Vec::with_capacity(resamples);
    let mut buf = vec![0u64; n];

    for _ in 0..resamples {
        for slot in &mut buf {
            let idx = rng.next_usize_bound(n);
            *slot = samples[idx];
        }
        buf.sort_unstable();
        medians.push(median_sorted_u64(&buf));
    }
    medians.sort_unstable();
    let lo = percentile_sorted_u64(&medians, 2.5);
    let hi = percentile_sorted_u64(&medians, 97.5);
    (lo, hi)
}

/// Compute logical bandwidth in GB/s (`(src_bytes + dst_bytes) / median_s / 1e9`).
pub fn logical_gb_s(src_bytes: u64, dst_bytes: u64, median_ns: u64) -> f64 {
    let total_bytes = src_bytes.saturating_add(dst_bytes) as f64;
    let secs = (median_ns.max(1) as f64) / 1e9;
    (total_bytes / secs) / 1e9
}

/// Deterministic seeded A/B interleaving order across `(test_id, input_id, threads)` strata.
/// Alternates candidate/baseline order per stratum using a deterministic coin flip so neither side
/// systematically executes first.
pub fn interleave_ab_indices<T>(
    items: &[T],
    seed: u64,
    key_fn: impl Fn(&T) -> (String, String, u32, String),
) -> Vec<usize> {
    let mut strata: BTreeMap<(String, String, u32), Vec<(usize, String)>> = BTreeMap::new();
    for (idx, item) in items.iter().enumerate() {
        let (test_id, input_id, threads, binary_id) = key_fn(item);
        strata
            .entry((test_id, input_id, threads))
            .or_default()
            .push((idx, binary_id));
    }

    let mut rng = SplitMix64::new(seed);
    let mut ordered = Vec::with_capacity(items.len());
    for (_stratum, mut entries) in strata {
        entries.sort_by(|a, b| a.1.cmp(&b.1));
        if entries.len() > 1 && (rng.next_u64() & 1) == 1 {
            entries.reverse();
        }
        for (idx, _) in entries {
            ordered.push(idx);
        }
    }
    ordered
}

/// Determine the adaptive batch size (`iters_per_run`) so one timed batch clears both
/// `min_sample_ms` and `>= 10_000 * timer_overhead_ns` (< 0.01% timer overhead), capped by `max_sample_ms`.
pub fn choose_adaptive_iters<F>(
    min_sample_ms: u64,
    max_sample_ms: u64,
    timer_overhead_ns: f64,
    mut run_once: F,
) -> anyhow::Result<u32>
where
    F: FnMut() -> anyhow::Result<()>,
{
    let t0 = Instant::now();
    run_once()?;
    let single_ns = t0.elapsed().as_nanos().max(1) as u64;

    let min_target_ns = min_sample_ms.saturating_mul(1_000_000);
    let overhead_floor_ns = (timer_overhead_ns * 10_000.0).ceil() as u64;
    let target_ns = min_target_ns.max(overhead_floor_ns).max(1);
    let max_ns = max_sample_ms.max(min_sample_ms).saturating_mul(1_000_000);

    let mut iters = (target_ns / single_ns).max(1);
    if single_ns.saturating_mul(iters) > max_ns && max_ns > single_ns {
        iters = (max_ns / single_ns).max(1);
    }
    Ok(u32::try_from(iters.min(100_000)).unwrap_or(100_000))
}

/// Check thermal drift guard (`|post_temp_c - pre_temp_c| <= max_drift_c` when both readings exist).
pub fn check_temp_drift_ok(
    pre_temp_c: Option<f64>,
    post_temp_c: Option<f64>,
    max_drift_c: f64,
) -> bool {
    match (pre_temp_c, post_temp_c) {
        (Some(pre), Some(post)) => (post - pre).abs() <= max_drift_c,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_and_timing_stats_are_deterministic_and_accurate() {
        let samples = vec![
            1000, 1020, 1010, 995, 1005, 1015, 1030, 990, 1002, 1008, 1012, 1004, 1009, 1001, 1025,
            1018, 998, 1003, 1007, 1011, 1006, 1014, 999, 1013, 1000, 1022, 1005, 1008, 1016, 1004,
            1019,
        ];
        let input = TimingStatsInput {
            samples_ns: &samples,
            iters_per_run: 4,
            cpu_time_ns: 120_000,
            src_pixels: 1_000_000,
            dst_pixels: 1_000_000,
            src_bytes: 3_000_000,
            dst_bytes: 4_000_000,
            bootstrap_seed: 20261223,
        };
        let (t1, tp1) = compute_timing_stats(input).unwrap();
        let (t2, _tp2) = compute_timing_stats(input).unwrap();

        assert_eq!(t1, t2);
        assert_eq!(t1.runs, 31);
        assert_eq!(t1.min_ns, 990);
        assert!(t1.ci95_low_ns <= t1.median_ns && t1.median_ns <= t1.ci95_high_ns);
        assert!(t1.p95_ns >= t1.median_ns && t1.p99_ns >= t1.p95_ns);
        assert!(tp1.src_mp_s > 0.0);
        assert!(logical_gb_s(3_000_000, 4_000_000, t1.median_ns) > 1.0);
    }

    #[test]
    fn interleave_ab_is_deterministic_and_preserves_all_items() {
        let items = vec![
            ("t1", "in1", 1u32, "libimg-safe"),
            ("t1", "in1", 1u32, "image-rs"),
            ("t1", "in2", 1u32, "libimg-safe"),
            ("t1", "in2", 1u32, "image-rs"),
        ];
        let o1 = interleave_ab_indices(&items, 42, |x| {
            (x.0.to_string(), x.1.to_string(), x.2, x.3.to_string())
        });
        let o2 = interleave_ab_indices(&items, 42, |x| {
            (x.0.to_string(), x.1.to_string(), x.2, x.3.to_string())
        });
        assert_eq!(o1, o2);
        let mut sorted = o1.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3]);
    }

    #[test]
    fn thermal_guard_accepts_missing_or_within_bound_and_rejects_excess_drift() {
        assert!(check_temp_drift_ok(None, None, 5.0));
        assert!(check_temp_drift_ok(Some(50.0), Some(54.9), 5.0));
        assert!(!check_temp_drift_ok(Some(50.0), Some(56.0), 5.0));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn read_thread_cpu_time_ns_advances_monotonically() {
        let before = read_thread_cpu_time_ns();
        let mut acc = 0u64;
        for i in 0..100_000u64 {
            acc = acc.wrapping_add(std::hint::black_box(i));
        }
        std::hint::black_box(acc);
        let after = read_thread_cpu_time_ns();
        assert!(
            after > before,
            "expected thread CPU clock to advance: before={before}, after={after}"
        );
    }
}
