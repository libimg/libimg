#!/usr/bin/env bash
# Self-contained, optional local Apple Silicon benchmark runner for libimg.
#
# Runs entirely locally on a macOS host (zero sshd, zero remote daemons, zero
# modifications to tracked data/benchmarks.sqlite). Builds `libimg-bench` in
# release mode, records `doctor`, an offline `simulate` reference report, and
# selected NEON + Metal benchmark suites into an isolated output directory,
# plus optional black-box timing probes for Apple `sips` (ImageIO) and LibRaw
# (`dcraw_emu`) when installed on the machine.
#
# Usage:
#   ./scripts/bench_apple_silicon.sh [--out DIR] [--target m2-max-38c] [--seed 20261227] [--full] [--dry-run]

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out_dir="${repo_root}/target/apple-silicon-bench/$(date -u +%Y%m%dT%H%M%SZ)"
cache_dir="${repo_root}/data/corpus_cache"
sim_target="m2-max-38c"
seed="20261227"
full_mode=0
dry_run=0

usage() {
    cat <<'EOF'
Usage: scripts/bench_apple_silicon.sh [options]

Options:
  --out DIR       Output directory for JSONL, SQLite, and reports
                  (default: target/apple-silicon-bench/<UTC-timestamp>)
  --cache DIR     Corpus cache directory (default: data/corpus_cache)
  --target ID     SimulationTarget preset for side-by-side roofline report
                  (any M1-M6 preset, e.g. m1, m2-max-30c, m2-max-38c, m3-ultra,
                   m4-max, m5-ultra, m6, m6-max-placeholder; default: m2-max-38c;
                   run `libimg-bench simulate --list-targets` for all 22)
  --seed N        Deterministic benchmark seed (default: 20261227)
  --full          Also procure full CC0 corpus and run decode/pipeline suites
  --dry-run       Print planned commands without building or running benchmarks
  -h, --help      Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)
            [[ $# -ge 2 ]] || { echo "error: --out requires a directory" >&2; exit 2; }
            out_dir="$2"
            shift 2
            ;;
        --cache)
            [[ $# -ge 2 ]] || { echo "error: --cache requires a directory" >&2; exit 2; }
            cache_dir="$2"
            shift 2
            ;;
        --target)
            [[ $# -ge 2 ]] || { echo "error: --target requires a preset ID" >&2; exit 2; }
            sim_target="$2"
            shift 2
            ;;
        --seed)
            [[ $# -ge 2 ]] || { echo "error: --seed requires an integer" >&2; exit 2; }
            seed="$2"
            shift 2
            ;;
        --full)
            full_mode=1
            shift
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

run_cmd() {
    if [[ "$dry_run" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

caller_pwd="$(pwd)"
if [[ "$out_dir" != /* ]]; then
    out_dir="${caller_pwd}/${out_dir}"
fi
if [[ "$cache_dir" != /* ]]; then
    cache_dir="${caller_pwd}/${cache_dir}"
fi

cd "$repo_root"
target_dir="${CARGO_TARGET_DIR:-${repo_root}/target}"
bench_bin="${target_dir}/release/libimg-bench"
db_path="${out_dir}/benchmarks.sqlite"
work_dir="${out_dir}/worker_tmp"

suites=(
    "configs/bench/suites/ci_fast_libimg_simd_paired.toml"
    "configs/bench/suites/ci_fast_libimg_opchain_pipeline.toml"
    "configs/bench/suites/ci_fast_libimg_raw_dng.toml"
    "configs/bench/suites/ci_fast_libimg_wgpu.toml"
)
slice="ci_fast"
if [[ "$full_mode" -eq 1 ]]; then
    slice="all"
    suites+=(
        "configs/bench/suites/ci_fast_libimg_streaming.toml"
        "configs/bench/suites/full_real_cc0_decode.toml"
        "configs/bench/suites/full_real_cc0_pipeline.toml"
    )
fi

if [[ "$dry_run" -eq 0 ]]; then
    mkdir -p "${out_dir}/jsonl" "$work_dir"
    {
        echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "git_sha=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "uname=$(uname -srm)"
        echo "rustc=$(rustc --version 2>/dev/null || echo missing)"
        if [[ "$(uname -s)" == "Darwin" ]] && [[ -x /usr/sbin/sysctl ]]; then
            /usr/sbin/sysctl -i \
                machdep.cpu.brand_string hw.ncpu hw.physicalcpu hw.memsize \
                hw.cachelinesize hw.perflevel0.name hw.perflevel0.logicalcpu \
                hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize \
                hw.perflevel1.name hw.perflevel1.logicalcpu \
                hw.perflevel2.name hw.perflevel2.logicalcpu \
                hw.perflevel3.name hw.perflevel3.logicalcpu \
                hw.optional.arm.FEAT_FP16 hw.optional.arm.FEAT_DotProd \
                hw.optional.arm.FEAT_I8MM hw.optional.arm.FEAT_SME || true
        fi
    } > "${out_dir}/host_info.txt"
fi

run_cmd cargo build --release --locked -p libimg-bench
run_cmd "$bench_bin" doctor --host local --quick --format json --out "${out_dir}/doctor.json"
run_cmd "$bench_bin" simulate --target "$sim_target" --format json --out "${out_dir}/simulate_${sim_target}.json"
run_cmd "$bench_bin" simulate --target "$sim_target" --format md --out "${out_dir}/simulate_${sim_target}.md"
run_cmd "$bench_bin" procure --slice "$slice" --cache-dir "$cache_dir" --out "${out_dir}/procure.json"

for suite in "${suites[@]}"; do
    name="$(basename "$suite" .toml)"
    run_cmd "$bench_bin" run \
        --trials "$suite" \
        --host local \
        --cache-dir "$cache_dir" \
        --work-dir "$work_dir" \
        --allow-missing \
        --seed "$seed" \
        --out "${out_dir}/jsonl/${name}.jsonl" \
        --db "$db_path"
done

run_cmd "$bench_bin" report \
    --db "$db_path" \
    --view leaderboard \
    --baseline image-rs-0.25 \
    --format md \
    --out "${out_dir}/report.md"

# Optional macOS-native external tool probes (informational, subprocess wall time).
if [[ "$(uname -s)" == "Darwin" ]] && command -v python3 >/dev/null 2>&1; then
    if command -v sips >/dev/null 2>&1 || command -v dcraw_emu >/dev/null 2>&1; then
        if [[ "$dry_run" -eq 1 ]]; then
            echo "[dry-run] optional macOS sips/ImageIO and LibRaw (dcraw_emu) probe -> ${out_dir}/macos_external.json"
        else
            python3 - "$cache_dir" "${out_dir}/macos_external.json" <<'PY'
import json, os, pathlib, shutil, statistics, subprocess, sys, tempfile, time

cache = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
results = {"note": "Optional subprocess wall-time probes (includes CLI startup and temp-file I/O).", "probes": []}

BENIGN_SUBDIRS = ("real", "synthetic")
PROBE_TIMEOUT_S = 60

def select_benign(ext, limit=3):
    # Strictly allowlist benign corpus subdirs (never bombs/, masks/, or sha256/).
    found = [
        p
        for sub in BENIGN_SUBDIRS
        if (cache / sub).is_dir()
        for p in sorted((cache / sub).glob(ext))
        if p.is_file()
    ]
    return found[:limit]

def time_cmd(cmd, warmup=2, n=7, timeout_s=PROBE_TIMEOUT_S):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    for _ in range(warmup):
        subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=True, env=env, timeout=timeout_s,
        )
    samples = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=True, env=env, timeout=timeout_s,
        )
        samples.append(time.perf_counter_ns() - t0)
    med = statistics.median(samples)
    mad = statistics.median([abs(x - med) for x in samples])
    return {"n": n, "median_ms": med / 1e6, "mad_ms": mad / 1e6, "samples_ns": samples}

def record_probe(tool, path, cmd):
    rel = str(path.relative_to(cache))
    try:
        stats = time_cmd(cmd)
        results["probes"].append({"tool": tool, "file": rel, **stats})
    except subprocess.TimeoutExpired:
        results["probes"].append({"tool": tool, "file": rel, "error": "timeout", "timeout_s": PROBE_TIMEOUT_S})
    except subprocess.CalledProcessError as exc:
        results["probes"].append({"tool": tool, "file": rel, "error_rc": exc.returncode})

with tempfile.TemporaryDirectory(prefix="libimg-macos-probe-") as td:
    sips = shutil.which("sips")
    if sips:
        for ext in ("*.png", "*.jpg"):
            for p in select_benign(ext):
                dst = os.path.join(td, "out.bmp")
                record_probe("sips_imageio", p, [sips, "-s", "format", "bmp", str(p), "--out", dst])
    dcraw = shutil.which("dcraw_emu")
    if dcraw:
        for p in select_benign("*.dng"):
            dst = os.path.join(td, "out.ppm")
            record_probe("libraw_dcraw_emu_q0", p, [dcraw, "-w", "-W", "-4", "-q", "0", "-Z", dst, str(p)])

out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
PY
        fi
    fi
fi

echo "Apple Silicon benchmark bundle ready: ${out_dir}"
