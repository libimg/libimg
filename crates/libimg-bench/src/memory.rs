use anyhow::{Context, Result, bail};
use libimg_bench_schema::MemoryMetrics;
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcMemSnapshot {
    pub vm_hwm_bytes: u64,
    pub vm_rss_bytes: u64,
    pub minor_page_faults: u64,
    pub major_page_faults: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct TlsAllocState {
    live_bytes: u64,
    peak_live_bytes: u64,
    total_alloc_bytes: u64,
    alloc_count: u64,
    free_count: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TlsAllocSnapshot {
    pub live_bytes: u64,
    pub peak_live_bytes: u64,
    pub total_alloc_bytes: u64,
    pub alloc_count: u64,
    pub free_count: u64,
}

static GLOBAL_PEAK_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static GLOBAL_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static TEST_ALLOC_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

#[cfg(test)]
thread_local! {
    static IN_EXCLUSIVE_ALLOC_TEST: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn with_test_shared_alloc<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(test)]
    {
        if IN_EXCLUSIVE_ALLOC_TEST.with(|c| c.get()) {
            return f();
        }
        let _guard = TEST_ALLOC_LOCK.read().unwrap_or_else(|e| e.into_inner());
        f()
    }
    #[cfg(not(test))]
    {
        f()
    }
}

thread_local! {
    static TLS_ALLOC: Cell<TlsAllocState> = const {
        Cell::new(TlsAllocState {
            live_bytes: 0,
            peak_live_bytes: 0,
            total_alloc_bytes: 0,
            alloc_count: 0,
            free_count: 0,
        })
    };
}

/// Reset lock-free thread-local + global live allocation counters before an isolated memory pass.
pub fn tls_alloc_reset() {
    with_test_shared_alloc(|| {
        GLOBAL_LIVE_BYTES.store(0, Ordering::Relaxed);
        GLOBAL_PEAK_LIVE_BYTES.store(0, Ordering::Relaxed);
    });
    TLS_ALLOC.with(|cell| {
        cell.set(TlsAllocState::default());
    });
}

/// Record an allocation in the lock-free thread-local tracker and update the global live watermark.
pub fn tls_record_alloc(bytes: u64) {
    TLS_ALLOC.with(|cell| {
        let mut st = cell.get();
        st.live_bytes = st.live_bytes.saturating_add(bytes);
        st.peak_live_bytes = st.peak_live_bytes.max(st.live_bytes);
        st.total_alloc_bytes = st.total_alloc_bytes.saturating_add(bytes);
        st.alloc_count = st.alloc_count.saturating_add(1);
        cell.set(st);
    });
    with_test_shared_alloc(|| {
        let live = GLOBAL_LIVE_BYTES
            .fetch_add(bytes, Ordering::Relaxed)
            .saturating_add(bytes);
        GLOBAL_PEAK_LIVE_BYTES.fetch_max(live, Ordering::Relaxed);
    });
}

/// Record a deallocation in the lock-free thread-local tracker.
pub fn tls_record_free(bytes: u64) {
    TLS_ALLOC.with(|cell| {
        let mut st = cell.get();
        st.live_bytes = st.live_bytes.saturating_sub(bytes);
        st.free_count = st.free_count.saturating_add(1);
        cell.set(st);
    });
    with_test_shared_alloc(|| {
        // Saturated atomic decrement via CAS loop to guard against underflow across threads
        // (avoids `fetch_update`, deprecated in Rust 1.101, while keeping MSRV 1.90).
        let mut cur = GLOBAL_LIVE_BYTES.load(Ordering::Relaxed);
        while let Err(actual) = GLOBAL_LIVE_BYTES.compare_exchange_weak(
            cur,
            cur.saturating_sub(bytes),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            cur = actual;
        }
    });
}

/// Snapshot thread-local allocation totals and global live peak.
pub fn tls_alloc_snapshot() -> TlsAllocSnapshot {
    let tls = TLS_ALLOC.with(|cell| cell.get());
    let (global_live, global_peak) = with_test_shared_alloc(|| {
        (
            GLOBAL_LIVE_BYTES.load(Ordering::Relaxed),
            GLOBAL_PEAK_LIVE_BYTES.load(Ordering::Relaxed),
        )
    });
    TlsAllocSnapshot {
        live_bytes: global_live.max(tls.live_bytes),
        peak_live_bytes: global_peak.max(tls.peak_live_bytes),
        total_alloc_bytes: tls.total_alloc_bytes,
        alloc_count: tls.alloc_count,
        free_count: tls.free_count,
    }
}

/// RAII tracked buffer wrapper that records allocations/frees in `TLS_ALLOC` with zero `unsafe`.
#[derive(Debug)]
pub struct TrackedBuf {
    data: Vec<u8>,
    tracked_bytes: u64,
}

impl TrackedBuf {
    pub fn from_vec(v: Vec<u8>) -> Self {
        let bytes = u64::try_from(v.capacity().max(v.len())).unwrap_or(u64::MAX);
        if bytes > 0 {
            tls_record_alloc(bytes);
        }
        Self {
            data: v,
            tracked_bytes: bytes,
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

impl Drop for TrackedBuf {
    fn drop(&mut self) {
        if self.tracked_bytes > 0 {
            tls_record_free(self.tracked_bytes);
        }
    }
}

/// RAII tracked wrapper for an owned `Vec<T>` that records its byte footprint in
/// `TLS_ALLOC` without copying into a `Vec<u8>` and with zero `unsafe`.
#[derive(Debug)]
pub struct TrackedVec<T> {
    data: Vec<T>,
    tracked_bytes: u64,
}

impl<T> TrackedVec<T> {
    pub fn from_vec(v: Vec<T>) -> Self {
        let elems = u64::try_from(v.capacity().max(v.len())).unwrap_or(u64::MAX);
        let bytes = elems.saturating_mul(core::mem::size_of::<T>() as u64);
        if bytes > 0 {
            tls_record_alloc(bytes);
        }
        Self {
            data: v,
            tracked_bytes: bytes,
        }
    }

    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    pub fn byte_len(&self) -> u64 {
        u64::try_from(self.data.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(core::mem::size_of::<T>() as u64)
    }
}

impl<T> Drop for TrackedVec<T> {
    fn drop(&mut self) {
        if self.tracked_bytes > 0 {
            tls_record_free(self.tracked_bytes);
        }
    }
}

/// Read `/proc/self/status` and `/proc/self/stat` for current process HWM, RSS, and page faults.
pub fn read_proc_self_mem() -> ProcMemSnapshot {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let stat = fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let (vm_hwm_bytes, vm_rss_bytes) = parse_proc_status_hwm_rss(&status);
    let (minor_page_faults, major_page_faults) = parse_proc_stat_faults(&stat);
    ProcMemSnapshot {
        vm_hwm_bytes,
        vm_rss_bytes,
        minor_page_faults,
        major_page_faults,
    }
}

pub fn parse_proc_status_hwm_rss(status: &str) -> (u64, u64) {
    let mut hwm = 0u64;
    let mut rss = 0u64;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = parse_proc_kb_field(rest);
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = parse_proc_kb_field(rest);
        }
    }
    (hwm, rss)
}

fn parse_proc_kb_field(rest: &str) -> u64 {
    let num = rest
        .split_whitespace()
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    num.saturating_mul(1024)
}

pub fn parse_proc_stat_faults(stat: &str) -> (u64, u64) {
    let Some(rparen) = stat.rfind(')') else {
        return (0, 0);
    };
    let rest: Vec<&str> = stat[rparen + 1..].split_whitespace().collect();
    // Fields after ')': 0=state, 1=ppid, ..., 7=minflt, 9=majflt
    let minflt = rest.get(7).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    let majflt = rest.get(9).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    (minflt, majflt)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryPassOutput {
    pub memory: MemoryMetrics,
    pub leaked_bytes: u64,
    pub crash_or_ub: bool,
    pub abort_latency_ns: Option<u64>,
    pub abort_peak_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bomb_gate: Option<crate::oracles::BombGateResult>,
}

#[derive(Debug, Clone)]
pub struct SubprocessOutcome {
    pub status: std::process::ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub mem: ProcMemSnapshot,
    pub wall_ns: u64,
}

const MAX_SUBPROCESS_PIPE_BYTES: u64 = 16 * 1024 * 1024;

fn spawn_bounded_reader(
    pipe: Option<impl std::io::Read + Send + 'static>,
) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(p) = pipe {
            let mut limited = std::io::Read::take(p, MAX_SUBPROCESS_PIPE_BYTES);
            let _ = std::io::Read::read_to_end(&mut limited, &mut buf);
        }
        buf
    })
}

/// Measure peak RSS (`VmHWM` / `ru_maxrss`) and page faults of an external subprocess.
/// Uses Linux GNU `/usr/bin/time` with `--` disambiguation when available, or `/proc/<pid>/status` polling.
pub fn run_subprocess_with_memory_probe(
    exe: &Path,
    args: &[String],
    envs: &[(String, String)],
    timeout: Duration,
) -> Result<SubprocessOutcome> {
    let time_bin = Path::new("/usr/bin/time");
    if cfg!(target_os = "linux") && time_bin.is_file() {
        let tmp = tempfile::NamedTempFile::new().context("creating temp time output file")?;
        let tmp_path = tmp.path().to_path_buf();
        let mut cmd = Command::new(time_bin);
        cmd.arg("-q")
            .arg("-f")
            .arg("LIBIMG_TIME:%M:%F:%R")
            .arg("-o")
            .arg(&tmp_path)
            .arg("--")
            .arg(exe)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in envs {
            cmd.env(k, v);
        }

        let start = Instant::now();
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning timed subprocess {}", exe.display()))?;
        let out_handle = spawn_bounded_reader(child.stdout.take());
        let err_handle = spawn_bounded_reader(child.stderr.take());

        let mut timed_out = false;
        let status = loop {
            if let Some(st) = child.try_wait()? {
                break st;
            }
            if start.elapsed() >= timeout {
                timed_out = true;
                let _ = child.kill();
                break child.wait()?;
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        let wall_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let stdout = out_handle.join().unwrap_or_default();
        let stderr = err_handle.join().unwrap_or_default();
        if timed_out {
            bail!(
                "subprocess {} exceeded timeout {} ms",
                exe.display(),
                timeout.as_millis()
            );
        }
        let time_raw = fs::read_to_string(&tmp_path).unwrap_or_default();
        let snap = parse_gnu_time_line(&time_raw);
        return Ok(SubprocessOutcome {
            status,
            stdout,
            stderr,
            mem: snap,
            wall_ns,
        });
    }

    // Fallback: direct spawn + /proc/<pid>/status polling (non-Linux or missing GNU time)
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let start = Instant::now();
    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning subprocess {}", exe.display()))?;
    let pid = child.id();
    let out_handle = spawn_bounded_reader(child.stdout.take());
    let err_handle = spawn_bounded_reader(child.stderr.take());

    let mut max_hwm = 0u64;
    let mut max_rss = 0u64;
    let mut last_faults = (0u64, 0u64);
    let mut timed_out = false;
    let status = loop {
        if let Ok(st_txt) = fs::read_to_string(format!("/proc/{pid}/status")) {
            let (h, r) = parse_proc_status_hwm_rss(&st_txt);
            max_hwm = max_hwm.max(h);
            max_rss = max_rss.max(r);
        }
        if let Ok(stat_txt) = fs::read_to_string(format!("/proc/{pid}/stat")) {
            last_faults = parse_proc_stat_faults(&stat_txt);
        }
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if start.elapsed() >= timeout {
            timed_out = true;
            let _ = child.kill();
            break child.wait()?;
        }
        std::thread::sleep(Duration::from_millis(1));
    };
    let wall_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    if timed_out {
        bail!(
            "subprocess {} exceeded timeout {} ms",
            exe.display(),
            timeout.as_millis()
        );
    }
    Ok(SubprocessOutcome {
        status,
        stdout,
        stderr,
        mem: ProcMemSnapshot {
            vm_hwm_bytes: max_hwm,
            vm_rss_bytes: max_rss,
            minor_page_faults: last_faults.0,
            major_page_faults: last_faults.1,
        },
        wall_ns,
    })
}

pub fn parse_gnu_time_line(raw: &str) -> ProcMemSnapshot {
    for line in raw.lines() {
        if let Some(rest) = line.trim().strip_prefix("LIBIMG_TIME:") {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() == 3 {
                let max_rss_kb = parts[0].parse::<u64>().unwrap_or(0);
                let majflt = parts[1].parse::<u64>().unwrap_or(0);
                let minflt = parts[2].parse::<u64>().unwrap_or(0);
                let bytes = max_rss_kb.saturating_mul(1024);
                return ProcMemSnapshot {
                    vm_hwm_bytes: bytes,
                    vm_rss_bytes: bytes,
                    minor_page_faults: minflt,
                    major_page_faults: majflt,
                };
            }
        }
    }
    ProcMemSnapshot::default()
}

/// Spawn a fresh isolated `libimg-bench worker --exec-mem-trial` child process so kernel `VmHWM`
/// is completely unpolluted by earlier benchmark trials (`P12`).
pub fn invoke_isolated_memory_child<Req: Serialize>(req: &Req) -> Result<MemoryPassOutput> {
    let exe = std::env::current_exe().context("resolving current executable for memory pass")?;
    let mut child = Command::new(&exe)
        .args(["worker", "--exec-mem-trial"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("spawning isolated memory child {}", exe.display()))?;

    let payload = serde_json::to_vec(req)?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&payload)?;
    }
    let out = child
        .wait_with_output()
        .context("waiting for isolated memory child")?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!(
            "isolated memory child failed ({}): {}",
            out.status,
            err.trim()
        );
    }
    let parsed: MemoryPassOutput = serde_json::from_slice(&out.stdout)
        .context("parsing MemoryPassOutput JSON from isolated child")?;
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_status_stat_and_gnu_time() {
        let status = "Name:\tlibimg\nVmPeak:\t12340 kB\nVmHWM:\t4096 kB\nVmRSS:\t2048 kB\n";
        assert_eq!(
            parse_proc_status_hwm_rss(status),
            (4096 * 1024, 2048 * 1024)
        );

        // Fields after ')': state(0) ppid(1) pgrp(2) session(3) tty_nr(4) tpgid(5) flags(6) minflt(7) cminflt(8) majflt(9)
        let stat = "1234 (proc (1)) R 1 2 3 4 5 6 120 0 3 0 10 20";
        assert_eq!(parse_proc_stat_faults(stat), (120, 3));

        let gt = "Command exited with non-zero status 1\nLIBIMG_TIME:8192:2:450\n";
        let snap = parse_gnu_time_line(gt);
        assert_eq!(snap.vm_hwm_bytes, 8192 * 1024);
        assert_eq!(snap.major_page_faults, 2);
        assert_eq!(snap.minor_page_faults, 450);
    }

    #[test]
    fn tls_alloc_tracker_tracks_peak_and_zero_leak_on_drop() {
        struct ExclusiveGuard<'a>(#[allow(dead_code)] std::sync::RwLockWriteGuard<'a, ()>);
        impl Drop for ExclusiveGuard<'_> {
            fn drop(&mut self) {
                IN_EXCLUSIVE_ALLOC_TEST.with(|c| c.set(false));
            }
        }
        let guard = ExclusiveGuard(TEST_ALLOC_LOCK.write().unwrap_or_else(|e| e.into_inner()));
        IN_EXCLUSIVE_ALLOC_TEST.with(|c| c.set(true));

        tls_alloc_reset();
        {
            let _a = TrackedBuf::from_vec(vec![1u8; 4096]);
            let _b = TrackedBuf::from_vec(vec![2u8; 2048]);
            let mid = tls_alloc_snapshot();
            assert_eq!(mid.live_bytes, 6144);
            assert_eq!(mid.peak_live_bytes, 6144);
            assert_eq!(mid.alloc_count, 2);
        }
        let end = tls_alloc_snapshot();
        assert_eq!(end.live_bytes, 0);
        assert_eq!(end.peak_live_bytes, 6144);
        assert_eq!(end.total_alloc_bytes, 6144);
        assert_eq!(end.free_count, 2);
        drop(guard);
    }
}
