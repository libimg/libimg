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
#   ./scripts/bench_apple_silicon.sh [--out DIR] [--target auto|ID] [--seed 20261227]
#       [--raw] [--full] [--sota-only] [--no-sota] [--sota-categories LIST]
#       [--sota-runs N] [--offline] [--dry-run]

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out_dir="${repo_root}/target/apple-silicon-bench/$(date -u +%Y%m%dT%H%M%SZ)"
cache_dir="${repo_root}/data/corpus_cache"
sim_target="auto"
seed="20261227"
raw_mode=0
full_mode=0
sota_mode=1
sota_only=0
sota_categories=""
sota_runs=""
offline_mode=0
dry_run=0

# Representative 16-asset real CC0 RAW subset covering DNG + all 14 vendor RAW families
# (DNG, CR2, CR3, NEF, ARW, ORF, RW2, RAF, PEF, SRW, RWL, 3FR, MOS, ERF, MRW).
RAW_FAMILY_ASSETS="real_s1_sigma_fp_dng,real_s1_canon_5d3_dng,real_s2_canon_40d_cr2,real_s2_canon_r6_cr3,real_s2_nikon_d3_nef,real_s2_sony_a7s_arw,real_s2_olympus_em1m2_orf,real_s2_panasonic_lx7_rw2,real_s2_fuji_xt2_raf,real_s2_pentax_k10d_pef,real_s2_samsung_nx210_srw,real_s2_leica_dlux109_rwl,real_s3_hasselblad_h3d_3fr,real_s2_leaf_aptus22_mos,real_s2_epson_rd1_erf,real_s2_minolta_dynax5d_mrw"

usage() {
    cat <<'EOF'
Usage: scripts/bench_apple_silicon.sh [options]

Options:
  --out DIR       Output directory for JSONL, JSON, SQLite, and reports
                  (default: target/apple-silicon-bench/<UTC-timestamp>;
                   refuses to overwrite tracked data/benchmarks.sqlite)
  --cache DIR     Corpus cache directory (default: data/corpus_cache)
  --target ID     SimulationTarget preset for side-by-side roofline report, or
                  `auto` to detect Apple M1-M6 from macOS sysctl (default: auto;
                  falls back to m2-max-38c on non-macOS or unknown chips;
                  e.g. m1, m2-max-30c, m2-max-38c, m3-ultra, m4-max, m5-ultra,
                  m6, m6-max-placeholder; run `libimg-bench simulate --list-targets`
                  for all 22)
  --seed N        Deterministic non-negative integer benchmark seed (default: 20261227)
  --raw           Also procure the 16-asset DNG + 14-family real CC0 RAW subset
                  (DNG/CR2/CR3/NEF/ARW/ORF/RW2/RAF/PEF/SRW/RWL/3FR/MOS/ERF/MRW)
                  and run multi-family RAW + SmartRAW CPU NEON vs Metal GPU suites
  --full          Also procure full CC0 corpus and run streaming, decode,
                  pipeline, and 14-family RAW + SmartRAW suites (implies --raw)
  --sota-only     Run only doctor, simulate, and `libimg-bench sota` (emitting
                  target_capabilities.json + jsonl/sota_results.jsonl + SQLite),
                  skipping legacy TrialSpec suites
  --no-sota       Skip the unified `libimg-bench sota` NEON + Metal JSONL pass
  --sota-categories LIST
                  Comma-separated SOTA categories (default:
                  codecs,jxl,raw,color_science,wgpu_tiled,burst_hdr)
  --sota-runs N   Override timed runs per SOTA workload (positive integer)
  --offline       Skip `procure` network calls and pass `--skip-real-assets` to
                  `libimg-bench sota` (pure self-contained synthetic run)
  --dry-run       Print planned commands without building or running benchmarks
  -h, --help      Show this help text
EOF
}

detect_sim_target() {
    local brand=""
    if [[ "$(uname -s)" == "Darwin" ]] && [[ -x /usr/sbin/sysctl ]]; then
        brand="$(/usr/sbin/sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
    fi
    local lower
    lower="$(printf '%s' "$brand" | tr '[:upper:]' '[:lower:]')"
    case "$lower" in
        *"apple m6 max"*|*"apple m6 ultra"*|*"apple m6 pro"*) echo "m6-max-placeholder" ;;
        *"apple m6"*) echo "m6" ;;
        *"apple m5 ultra"*) echo "m5-ultra" ;;
        *"apple m5 max"*) echo "m5-max" ;;
        *"apple m5 pro"*) echo "m5-pro" ;;
        *"apple m5"*) echo "m5" ;;
        *"apple m4 max"*) echo "m4-max" ;;
        *"apple m4 pro"*) echo "m4-pro" ;;
        *"apple m4"*) echo "m4" ;;
        *"apple m3 ultra"*) echo "m3-ultra" ;;
        *"apple m3 max"*) echo "m3-max" ;;
        *"apple m3 pro"*) echo "m3-pro" ;;
        *"apple m3"*) echo "m3" ;;
        *"apple m2 ultra"*) echo "m2-ultra" ;;
        *"apple m2 max"*)
            local cores=""
            if [[ -x /usr/sbin/system_profiler ]]; then
                cores="$(/usr/sbin/system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores:/ {print $2; exit}' || true)"
            fi
            if [[ "$cores" == "30" ]]; then
                echo "m2-max-30c"
            else
                echo "m2-max-38c"
            fi
            ;;
        *"apple m2 pro"*) echo "m2-pro" ;;
        *"apple m2"*) echo "m2" ;;
        *"apple m1 ultra"*) echo "m1-ultra" ;;
        *"apple m1 max"*) echo "m1-max" ;;
        *"apple m1 pro"*) echo "m1-pro" ;;
        *"apple m1"*) echo "m1" ;;
        *) echo "m2-max-38c" ;;
    esac
}

canonical_path() {
    local p="$1"
    if command -v python3 >/dev/null 2>&1; then
        python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$p"
    else
        local dir base
        dir="$(dirname "$p")"
        base="$(basename "$p")"
        if [[ -d "$dir" ]]; then
            printf '%s/%s\n' "$(cd "$dir" && pwd -P)" "$base"
        else
            printf '%s\n' "$p"
        fi
    fi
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
            [[ $# -ge 2 ]] || { echo "error: --target requires a preset ID or 'auto'" >&2; exit 2; }
            sim_target="$2"
            shift 2
            ;;
        --seed)
            [[ $# -ge 2 ]] || { echo "error: --seed requires an integer" >&2; exit 2; }
            seed="$2"
            shift 2
            ;;
        --raw)
            raw_mode=1
            shift
            ;;
        --full)
            full_mode=1
            raw_mode=1
            shift
            ;;
        --sota-only)
            sota_only=1
            shift
            ;;
        --no-sota)
            sota_mode=0
            shift
            ;;
        --sota-categories)
            [[ $# -ge 2 ]] || { echo "error: --sota-categories requires a list" >&2; exit 2; }
            sota_categories="$2"
            shift 2
            ;;
        --sota-runs)
            [[ $# -ge 2 ]] || { echo "error: --sota-runs requires a positive integer" >&2; exit 2; }
            sota_runs="$2"
            shift 2
            ;;
        --offline)
            offline_mode=1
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

if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    echo "error: --seed must be a non-negative integer, got '$seed'" >&2
    exit 2
fi
if [[ "$sota_only" -eq 1 && "$sota_mode" -eq 0 ]]; then
    echo "error: --sota-only and --no-sota are mutually exclusive" >&2
    exit 2
fi
if [[ -n "$sota_runs" && ! "$sota_runs" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: --sota-runs must be a positive integer, got '$sota_runs'" >&2
    exit 2
fi
if [[ -n "$sota_categories" && ! "$sota_categories" =~ ^[a-z0-9_,]+$ ]]; then
    echo "error: invalid --sota-categories '$sota_categories'" >&2
    exit 2
fi

if [[ "$sim_target" == "auto" ]]; then
    sim_target="$(detect_sim_target)"
fi
if [[ ! "$sim_target" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "error: invalid --target identifier '$sim_target'" >&2
    exit 2
fi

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
ext_json_path="${out_dir}/macos_external.json"
ext_db_path="${out_dir}/macos_external.sqlite"
work_dir="${out_dir}/worker_tmp"

tracked_db_real="$(canonical_path "${repo_root}/data/benchmarks.sqlite")"
out_db_real="$(canonical_path "$db_path")"
ext_db_real="$(canonical_path "$ext_db_path")"
if [[ "$out_db_real" == "$tracked_db_real" || "$ext_db_real" == "$tracked_db_real" ]]; then
    echo "error: refusing to write to tracked ${tracked_db_real}; choose an isolated --out directory" >&2
    exit 2
fi

suites=(
    "configs/bench/suites/ci_fast_libimg_simd_paired.toml"
    "configs/bench/suites/ci_fast_libimg_opchain_pipeline.toml"
    "configs/bench/suites/ci_fast_libimg_raw_dng.toml"
    "configs/bench/suites/ci_fast_libimg_wgpu.toml"
    "configs/bench/suites/ci_fast_libimg_smartraw.toml"
)
slice="ci_fast"
if [[ "$raw_mode" -eq 1 ]]; then
    suites+=(
        "configs/bench/suites/full_real_cc0_raw_families.toml"
        "configs/bench/suites/full_real_cc0_smartraw.toml"
    )
fi
if [[ "$full_mode" -eq 1 ]]; then
    slice="all"
    suites+=(
        "configs/bench/suites/ci_fast_libimg_streaming.toml"
        "configs/bench/suites/full_real_cc0_decode.toml"
        "configs/bench/suites/full_real_cc0_pipeline.toml"
    )
fi

for suite in "${suites[@]}"; do
    if [[ ! -f "$suite" ]]; then
        echo "error: missing suite config '$suite'" >&2
        exit 2
    fi
done

if [[ "$dry_run" -eq 0 ]]; then
    mkdir -p "${out_dir}/jsonl" "$work_dir"
    {
        echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "git_sha=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "uname=$(uname -srm)"
        echo "rustc=$(rustc --version 2>/dev/null || echo missing)"
        echo "sim_target=${sim_target}"
        if [[ "$(uname -s)" == "Darwin" ]] && [[ -x /usr/sbin/sysctl ]]; then
            /usr/sbin/sysctl -i \
                machdep.cpu.brand_string hw.ncpu hw.physicalcpu hw.memsize \
                hw.cachelinesize hw.perflevel0.name hw.perflevel0.logicalcpu \
                hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize \
                hw.perflevel1.name hw.perflevel1.logicalcpu \
                hw.perflevel2.name hw.perflevel2.logicalcpu \
                hw.perflevel3.name hw.perflevel3.logicalcpu \
                hw.optional.arm.FEAT_FP16 hw.optional.arm.FEAT_DotProd \
                hw.optional.arm.FEAT_I8MM hw.optional.arm.FEAT_BF16 \
                hw.optional.arm.FEAT_LSE hw.optional.arm.FEAT_SME \
                hw.optional.arm.FEAT_SME2 || true
        fi
        if [[ "$(uname -s)" == "Darwin" ]] && [[ -x /usr/sbin/system_profiler ]]; then
            /usr/sbin/system_profiler SPDisplaysDataType 2>/dev/null \
                | grep -E 'Chipset Model:|Total Number of Cores:|Metal Support:|Vendor:' || true
        fi
    } > "${out_dir}/host_info.txt"
fi

cargo_build_args=(build --release --locked -p libimg-bench --features simd,wgpu)
if [[ "$offline_mode" -eq 1 ]]; then
    cargo_build_args+=(--offline)
fi
run_cmd cargo "${cargo_build_args[@]}"
run_cmd "$bench_bin" doctor --host local --quick --format json --out "${out_dir}/doctor.json"
run_cmd "$bench_bin" simulate --target "$sim_target" --format json --out "${out_dir}/simulate_${sim_target}.json"
run_cmd "$bench_bin" simulate --target "$sim_target" --format md --out "${out_dir}/simulate_${sim_target}.md"
if [[ "$offline_mode" -eq 0 ]]; then
    run_cmd "$bench_bin" procure --slice "$slice" --cache-dir "$cache_dir" --out "${out_dir}/procure.json"
    if [[ "$raw_mode" -eq 1 && "$full_mode" -eq 0 ]]; then
        run_cmd "$bench_bin" procure \
            --slice full \
            --asset "$RAW_FAMILY_ASSETS" \
            --cache-dir "$cache_dir" \
            --out "${out_dir}/procure_raw_families.json"
    fi
fi

if [[ "$sota_only" -eq 0 ]]; then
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
    run_cmd "$bench_bin" report \
        --db "$db_path" \
        --view leaderboard \
        --baseline image-rs-0.25 \
        --format json \
        --out "${out_dir}/report.json"
fi

if [[ "$sota_mode" -eq 1 ]]; then
    sota_jsonl="${out_dir}/jsonl/sota_results.jsonl"
    sota_caps="${out_dir}/target_capabilities.json"
    sota_summary="${out_dir}/sota_summary.json"
    sota_args=(
        sota
        --config "configs/bench/suites/m20_sota.toml"
        --cache-dir "$cache_dir"
        --gpu-backend auto
        --allow-missing
        --caps-out "$sota_caps"
        --out "$sota_jsonl"
        --db "$db_path"
        --notes "bench_apple_silicon.sh local zero-sshd (sim_target=${sim_target}, seed=${seed})"
    )
    if [[ "$(uname -s)" == "Darwin" ]] && [[ -x /usr/sbin/sysctl ]]; then
        pcores="$(/usr/sbin/sysctl -n hw.perflevel0.logicalcpu 2>/dev/null || true)"
        if [[ "$pcores" =~ ^[1-9][0-9]*$ ]]; then
            sota_args+=(--mt-threads "$pcores")
        fi
    fi
    if [[ -n "$sota_categories" ]]; then
        sota_args+=(--categories "$sota_categories")
    fi
    if [[ -n "$sota_runs" ]]; then
        sota_args+=(--runs "$sota_runs")
    fi
    if [[ "$offline_mode" -eq 1 ]]; then
        sota_args+=(--skip-real-assets)
    fi
    if [[ "$dry_run" -eq 1 ]]; then
        run_cmd "$bench_bin" "${sota_args[@]}"
        echo "[dry-run] sota summary -> ${sota_summary}"
    else
        "$bench_bin" "${sota_args[@]}" > "$sota_summary"
    fi
fi

# Optional macOS-native external tool probes (informational, subprocess wall time).
if [[ "$dry_run" -eq 1 ]]; then
    echo "[dry-run] optional macOS sips/ImageIO and LibRaw (dcraw_emu) 14-family+DNG probe (png/jpg/dng/cr2/cr3/nef/arw/orf/rw2/raf/pef/srw/rwl/3fr/mos/erf/mrw; Darwin only) -> ${ext_json_path} + ${ext_db_path}"
elif [[ "$(uname -s)" == "Darwin" ]] && command -v python3 >/dev/null 2>&1; then
    if command -v sips >/dev/null 2>&1 || command -v dcraw_emu >/dev/null 2>&1; then
        python3 - "$cache_dir" "$ext_json_path" "$ext_db_path" <<'PY'
import json, os, pathlib, shutil, sqlite3, statistics, subprocess, sys, tempfile, time

cache = pathlib.Path(sys.argv[1]).resolve()
out_path = pathlib.Path(sys.argv[2])
db_path = pathlib.Path(sys.argv[3])
results = {
    "schema": "libimg.macos_external_probe.v2",
    "note": "Optional subprocess wall-time probes (includes CLI startup and temp-file I/O).",
    "tools": {},
    "probes": [],
}

BENIGN_SUBDIRS = ("real", "synthetic")
RAW_EXTS = (
    "*.dng", "*.cr2", "*.cr3", "*.nef", "*.arw", "*.orf", "*.rw2", "*.raf",
    "*.pef", "*.srw", "*.rwl", "*.3fr", "*.mos", "*.erf", "*.mrw",
)
SIPS_EXTS = ("*.png", "*.jpg") + RAW_EXTS
PROBE_TIMEOUT_S = 60

def select_benign(ext, limit=3):
    # Strictly allowlist benign corpus subdirs (never bombs/, masks/, sha256/, or symlinks).
    found = [
        p
        for sub in BENIGN_SUBDIRS
        if (cache / sub).is_dir() and not (cache / sub).is_symlink()
        for p in sorted((cache / sub).glob(ext))
        if p.is_file() and not p.is_symlink()
    ]
    return found[:limit]

def probe_version(cmd):
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        text = (cp.stdout or cp.stderr or "").strip()
        return text.splitlines()[0][:200] if text else None
    except (OSError, subprocess.TimeoutExpired):
        return None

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
    return {
        "n": n,
        "median_ms": med / 1e6,
        "mad_ms": mad / 1e6,
        "min_ms": min(samples) / 1e6,
        "max_ms": max(samples) / 1e6,
        "samples_ns": samples,
    }

def record_probe(tool, path, cmd):
    rel = str(path.relative_to(cache))
    fam = path.suffix.lstrip(".").lower()
    byte_len = path.stat().st_size
    base = {"tool": tool, "format_family": fam, "file": rel, "byte_len": byte_len}
    try:
        stats = time_cmd(cmd)
        results["probes"].append({**base, **stats})
    except subprocess.TimeoutExpired:
        results["probes"].append({**base, "error": "timeout", "timeout_s": PROBE_TIMEOUT_S})
    except subprocess.CalledProcessError as exc:
        results["probes"].append({**base, "error_rc": exc.returncode})

with tempfile.TemporaryDirectory(prefix="libimg-macos-probe-") as td:
    sips = shutil.which("sips")
    if sips:
        results["tools"]["sips"] = probe_version([sips, "--version"])
        for ext in SIPS_EXTS:
            for p in select_benign(ext):
                dst = os.path.join(td, "out.bmp")
                record_probe("sips_imageio", p, [sips, "-s", "format", "bmp", str(p), "--out", dst])
    dcraw = shutil.which("dcraw_emu")
    if dcraw:
        results["tools"]["dcraw_emu"] = probe_version([dcraw])
        for ext in RAW_EXTS:
            for p in select_benign(ext):
                dst = os.path.join(td, "out.ppm")
                record_probe("libraw_dcraw_emu_q0", p, [dcraw, "-w", "-W", "-4", "-q", "0", "-Z", dst, str(p)])

out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

# Persist external probes into a separate isolated SQLite DB so `benchmarks.sqlite`
# retains the exact `libimg-bench-schema` DDL untouched.
con = sqlite3.connect(str(db_path))
try:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS external_probes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tool TEXT NOT NULL,
            format_family TEXT NOT NULL,
            file TEXT NOT NULL,
            byte_len INTEGER NOT NULL,
            n INTEGER,
            median_ms REAL,
            mad_ms REAL,
            min_ms REAL,
            max_ms REAL,
            error TEXT,
            error_rc INTEGER,
            samples_ns_json TEXT
        )
        """
    )
    con.executemany(
        """
        INSERT INTO external_probes (
            tool, format_family, file, byte_len, n, median_ms, mad_ms,
            min_ms, max_ms, error, error_rc, samples_ns_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["tool"],
                r["format_family"],
                r["file"],
                r["byte_len"],
                r.get("n"),
                r.get("median_ms"),
                r.get("mad_ms"),
                r.get("min_ms"),
                r.get("max_ms"),
                r.get("error"),
                r.get("error_rc"),
                json.dumps(r["samples_ns"]) if "samples_ns" in r else None,
            )
            for r in results["probes"]
        ],
    )
    con.commit()
finally:
    con.close()
PY
    fi
fi

echo "Apple Silicon benchmark bundle ready: ${out_dir}"
