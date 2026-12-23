use libimg_bench_schema::EnergyMetrics;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const SUSTAINED_ENERGY_WINDOW: Duration = Duration::from_secs(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaplDomainReading {
    pub zone_id: String,
    pub name: String,
    pub energy_uj: u64,
    pub max_energy_range_uj: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RaplSnapshot {
    pub domains: BTreeMap<String, RaplDomainReading>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PerfCounters {
    pub cycles: Option<u64>,
    pub instructions: Option<u64>,
    pub llc_misses: Option<u64>,
    pub branch_misses: Option<u64>,
}

pub fn read_rapl_snapshot() -> Option<RaplSnapshot> {
    read_rapl_snapshot_from(Path::new("/sys/class/powercap"))
}

/// Read all readable RAPL `energy_uj` counters under `powercap_root` (including 1st-level subzones
/// such as `intel-rapl:0/intel-rapl:0:0` for `dram`).
/// Returns `None` cleanly (never fabricates) when rootless permissions or VM environments deny access.
pub fn read_rapl_snapshot_from(powercap_root: &Path) -> Option<RaplSnapshot> {
    let entries = fs::read_dir(powercap_root).ok()?;
    let mut domains = BTreeMap::new();

    for entry in entries.flatten() {
        let name = entry.file_name();
        let zone_id = name.to_string_lossy().to_string();
        if !zone_id.starts_with("intel-rapl:") {
            continue;
        }
        let path = entry.path();
        if let Some(reading) = read_single_rapl_zone(&zone_id, &path) {
            domains.insert(zone_id, reading);
        }
        // Scan nested subzones (e.g. intel-rapl:0/intel-rapl:0:0 for dram/core/uncore)
        if let Ok(sub_entries) = fs::read_dir(&path) {
            for sub in sub_entries.flatten() {
                let sub_id = sub.file_name().to_string_lossy().to_string();
                if !sub_id.starts_with("intel-rapl:") {
                    continue;
                }
                if let Some(sub_reading) = read_single_rapl_zone(&sub_id, &sub.path()) {
                    domains.insert(sub_id, sub_reading);
                }
            }
        }
    }

    (!domains.is_empty()).then_some(RaplSnapshot { domains })
}

fn read_single_rapl_zone(zone_id: &str, dir: &Path) -> Option<RaplDomainReading> {
    let energy_raw = fs::read_to_string(dir.join("energy_uj")).ok()?;
    let energy_uj = energy_raw.trim().parse::<u64>().ok()?;
    let name = fs::read_to_string(dir.join("name"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| zone_id.to_string());
    let max_energy_range_uj = fs::read_to_string(dir.join("max_energy_range_uj"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok());

    Some(RaplDomainReading {
        zone_id: zone_id.to_string(),
        name,
        energy_uj,
        max_energy_range_uj,
    })
}

pub fn rapl_delta_uj(before: &RaplDomainReading, after: &RaplDomainReading) -> u64 {
    if after.energy_uj >= before.energy_uj {
        after.energy_uj - before.energy_uj
    } else if let Some(max_range) = after.max_energy_range_uj.or(before.max_energy_range_uj)
        && max_range > before.energy_uj
    {
        (max_range - before.energy_uj).saturating_add(after.energy_uj)
    } else {
        0
    }
}

/// Measure RAPL energy across a sustained >= 1.0 s workload window, returning `None` if RAPL is
/// unavailable/unreadable (clean rootless fallback).
pub fn measure_rapl_energy<F>(
    _single_iter_est_ns: u64,
    median_ns: u64,
    mut run_once: F,
) -> anyhow::Result<Option<EnergyMetrics>>
where
    F: FnMut() -> anyhow::Result<()>,
{
    let Some(before) = read_rapl_snapshot() else {
        return Ok(None);
    };

    let mut iters_done = 0u64;
    let start = Instant::now();
    while iters_done == 0 || start.elapsed() < SUSTAINED_ENERGY_WINDOW {
        run_once()?;
        iters_done = iters_done.saturating_add(1);
        if iters_done >= 1_000_000 {
            break;
        }
    }

    let Some(after) = read_rapl_snapshot() else {
        return Ok(None);
    };
    Ok(compute_energy_metrics(
        &before,
        &after,
        iters_done.max(1),
        median_ns,
        None,
    ))
}

pub fn compute_energy_metrics(
    before: &RaplSnapshot,
    after: &RaplSnapshot,
    iters: u64,
    median_ns: u64,
    perf: Option<&PerfCounters>,
) -> Option<EnergyMetrics> {
    let mut pkg_total_uj = 0u64;
    let mut dram_total_uj = 0u64;
    let mut saw_pkg = false;
    let mut saw_dram = false;

    for (zone_id, b) in &before.domains {
        let Some(a) = after.domains.get(zone_id) else {
            continue;
        };
        let delta = rapl_delta_uj(b, a);
        let lower_name = b.name.to_ascii_lowercase();
        if lower_name.starts_with("package") {
            pkg_total_uj = pkg_total_uj.saturating_add(delta);
            saw_pkg = true;
        } else if lower_name.contains("dram") {
            dram_total_uj = dram_total_uj.saturating_add(delta);
            saw_dram = true;
        }
    }

    if !saw_pkg && !saw_dram {
        return None;
    }

    let n = iters.max(1);
    let pkg_uj = pkg_total_uj / n;
    let dram_uj = saw_dram.then_some(dram_total_uj / n);
    let total_energy_uj = pkg_uj.saturating_add(dram_uj.unwrap_or(0));
    let joules = (total_energy_uj as f64) / 1_000_000.0;
    let wall_s = (median_ns as f64) / 1_000_000_000.0;
    let edp_j_s = joules * wall_s;

    Some(EnergyMetrics {
        pkg_uj,
        dram_uj,
        gpu_uj: None,
        total_energy_uj,
        edp_j_s,
        cycles: perf.and_then(|p| p.cycles),
        instructions: perf.and_then(|p| p.instructions),
        llc_misses: perf.and_then(|p| p.llc_misses),
        branch_misses: perf.and_then(|p| p.branch_misses),
    })
}

/// Optional `perf stat` subprocess probe (cleanly returns `None` if `perf` is unavailable or
/// `perf_event_paranoid` forbids rootless counting).
pub fn try_perf_stat_subprocess(exe: &Path, args: &[String]) -> Option<PerfCounters> {
    let paranoid_ok = fs::read_to_string("/proc/sys/kernel/perf_event_paranoid")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .is_some_and(|p| p <= 1);
    if !paranoid_ok {
        return None;
    }
    let perf_path = PathBuf::from("/usr/bin/perf");
    if !perf_path.is_file() {
        return None;
    }
    let out = Command::new(perf_path)
        .args([
            "stat",
            "-x",
            ",",
            "-e",
            "cycles,instructions,LLC-load-misses,branch-misses",
            "--",
        ])
        .arg(exe)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .ok()?;

    if !out.status.success() {
        return None;
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    Some(parse_perf_stat_csv(&stderr))
}

pub fn parse_perf_stat_csv(raw: &str) -> PerfCounters {
    let mut c = PerfCounters::default();
    for line in raw.lines() {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 3 {
            continue;
        }
        let Ok(val) = cols[0].trim().parse::<u64>() else {
            continue;
        };
        let event = cols[2].trim();
        if event.contains("cycles") {
            c.cycles = Some(val);
        } else if event.contains("instructions") {
            c.instructions = Some(val);
        } else if event.contains("LLC-load-misses") {
            c.llc_misses = Some(val);
        } else if event.contains("branch-misses") {
            c.branch_misses = Some(val);
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn reads_rapl_sysfs_and_handles_counter_wraparound() {
        let dir = TempDir::new().unwrap();
        let pkg0 = dir.path().join("intel-rapl:0");
        let dram0 = dir.path().join("intel-rapl:0:0");
        fs::create_dir_all(&pkg0).unwrap();
        fs::create_dir_all(&dram0).unwrap();

        fs::write(pkg0.join("name"), "package-0\n").unwrap();
        fs::write(pkg0.join("max_energy_range_uj"), "1000000\n").unwrap();
        fs::write(pkg0.join("energy_uj"), "900000\n").unwrap();

        fs::write(dram0.join("name"), "dram\n").unwrap();
        fs::write(dram0.join("max_energy_range_uj"), "1000000\n").unwrap();
        fs::write(dram0.join("energy_uj"), "500000\n").unwrap();

        let before = read_rapl_snapshot_from(dir.path()).unwrap();

        // Simulate wraparound on package-0 (900_000 -> 100_000 mod 1_000_000 = 200_000 delta)
        fs::write(pkg0.join("energy_uj"), "100000\n").unwrap();
        fs::write(dram0.join("energy_uj"), "600000\n").unwrap();
        let after = read_rapl_snapshot_from(dir.path()).unwrap();

        let perf = parse_perf_stat_csv(
            "1000000,,cycles,100,100.0\n2000000,,instructions,100,100.0\n500,,LLC-load-misses,100,100.0\n",
        );
        let metrics = compute_energy_metrics(&before, &after, 10, 5_000_000, Some(&perf)).unwrap();
        assert_eq!(metrics.pkg_uj, 20_000);
        assert_eq!(metrics.dram_uj, Some(10_000));
        assert_eq!(metrics.total_energy_uj, 30_000);
        assert!((metrics.edp_j_s - (0.03 * 0.005)).abs() < 1e-9);
        assert_eq!(metrics.cycles, Some(1_000_000));
        assert_eq!(metrics.instructions, Some(2_000_000));
        assert_eq!(metrics.llc_misses, Some(500));
    }

    #[test]
    fn missing_powercap_returns_none_cleanly() {
        let dir = TempDir::new().unwrap();
        assert!(read_rapl_snapshot_from(dir.path()).is_none());
    }
}
