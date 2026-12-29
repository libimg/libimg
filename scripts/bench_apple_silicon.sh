#!/usr/bin/env bash
# Self-contained, optional local Apple Silicon benchmark runner for libimg.
#
# Runs entirely locally on a macOS host (zero sshd, zero remote daemons, zero
# modifications to tracked data/benchmarks.sqlite). Compatible with macOS's
# bundled bash 3.2. Builds `libimg-bench` in release mode (or reuses
# `--bench-bin`), records structured topology/ISA/Metal telemetry, `doctor`, an
# offline `simulate` reference report, selected NEON + Metal benchmark suites,
# optional 1..N thread-scaling `sota` passes, and optional black-box timing
# probes for Apple `sips` (ImageIO) and LibRaw (`dcraw_emu`) when installed,
# then verifies the isolated SQLite schema/integrity and writes
# `bundle_manifest.json`.
#
# Usage:
#   ./scripts/bench_apple_silicon.sh [--out DIR] [--cache DIR] [--target auto|ID]
#       [--seed 20261227] [--run-id ID] [--bench-bin PATH] [--raw] [--full]
#       [--sota-only] [--no-sota] [--sota-categories LIST] [--sota-runs N]
#       [--sota-warmup N] [--thread-scaling auto|LIST] [--probe-runs N]
#       [--offline] [--dry-run]
#
# Deterministic offline testing hook (read-only files, never executes binaries
# from the fixture dir):
#   LIBIMG_APPLE_FIXTURE_DIR=DIR  Read `sysctl.txt`, optional `spdisplays.txt`,
#                                 and optional `sw_vers.txt` as a synthetic
#                                 Darwin host; if `enable_external_probes` is
#                                 present, also allow the sips/dcraw_emu probe
#                                 phase on non-Darwin hosts.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
caller_pwd="$(pwd)"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
utc_iso="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
out_dir="${repo_root}/target/apple-silicon-bench/${stamp}"
cache_dir="${repo_root}/data/corpus_cache"
sim_target="auto"
sim_target_source="explicit"
seed="20261227"
run_id="run-apple-${stamp}"
bench_bin_override=""
raw_mode=0
full_mode=0
sota_mode=1
sota_only=0
sota_categories=""
sota_runs=""
sota_warmup=""
thread_scaling=""
probe_runs="7"
offline_mode=0
dry_run=0

# Representative 16-asset real CC0 RAW subset covering DNG + all 14 vendor RAW families
# (DNG, CR2, CR3, NEF, ARW, ORF, RW2, RAF, PEF, SRW, RWL, 3FR, MOS, ERF, MRW).
RAW_FAMILY_ASSETS="real_s1_sigma_fp_dng,real_s1_canon_5d3_dng,real_s2_canon_40d_cr2,real_s2_canon_r6_cr3,real_s2_nikon_d3_nef,real_s2_sony_a7s_arw,real_s2_olympus_em1m2_orf,real_s2_panasonic_lx7_rw2,real_s2_fuji_xt2_raf,real_s2_pentax_k10d_pef,real_s2_samsung_nx210_srw,real_s2_leica_dlux109_rwl,real_s3_hasselblad_h3d_3fr,real_s2_leaf_aptus22_mos,real_s2_epson_rd1_erf,real_s2_minolta_dynax5d_mrw"

# Canonical `libimg_hal::SimulationTarget::ALL` IDs (22 presets; `m2-max` aliases `m2-max-38c`).
VALID_TARGETS="m1 m1-pro m1-max m1-ultra m2 m2-pro m2-max-30c m2-max-38c m2-ultra m3 m3-pro m3-max m3-ultra m4 m4-pro m4-max m5 m5-pro m5-max m5-ultra m6 m6-max-placeholder"

# Runnable `libimg-bench sota` categories (wasm_bundle/wasm_simd128 are ingest-only).
VALID_SOTA_CATEGORIES="codecs jxl raw color_science wgpu_tiled burst_hdr"
DEFAULT_SCALING_CATEGORIES="codecs,jxl,raw,burst_hdr"
SOTA_CONFIG="configs/bench/suites/m20_sota.toml"

usage() {
    cat <<'EOF'
Usage: scripts/bench_apple_silicon.sh [options]

Options:
  --out DIR       Output directory for JSONL, JSON, SQLite, and reports
                  (default: target/apple-silicon-bench/<UTC-timestamp>;
                   refuses to overwrite tracked data/benchmarks.sqlite)
  --cache DIR     Corpus cache directory (default: data/corpus_cache)
  --target ID     SimulationTarget preset for side-by-side roofline report, or
                  `auto` to detect Apple M1-M6+ from macOS sysctl (default: auto;
                  falls back to m2-max-38c on non-macOS or non-Apple chips;
                  `m2-max` aliases `m2-max-38c`; run
                  `libimg-bench simulate --list-targets` for all 22)
  --seed N        Deterministic u64 benchmark seed (default: 20261227)
  --run-id ID     Explicit base run_id for `libimg-bench sota` and companion
                  probes (default: run-apple-<UTC-timestamp>)
  --bench-bin P   Reuse a prebuilt `libimg-bench` executable (skips cargo build)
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
                  Comma-separated runnable SOTA categories (default:
                  codecs,jxl,raw,color_science,wgpu_tiled,burst_hdr)
  --sota-runs N   Override timed runs per SOTA workload (positive u32)
  --sota-warmup N Override warmup iterations per SOTA workload (non-negative u32)
  --thread-scaling SPEC
                  Also run a 1..N thread-scaling `libimg-bench sota` sweep
                  sharing the primary `host_env_sha256` (`auto` derives the
                  powers-of-2 + P-core + preferred + logical ladder matching
                  `TargetCapabilities::thread_scaling_ladder`, or pass a
                  comma-separated list of unique positive integers, e.g.
                  `1,2,4,6,8,12`). Incompatible with `--no-sota`.
  --probe-runs N  Timed runs per optional sips/dcraw_emu probe (default: 7)
  --offline       Skip `procure` network calls and pass `--skip-real-assets` to
                  `libimg-bench sota` (pure self-contained synthetic run)
  --dry-run       Validate options and print planned commands without creating
                  files, building, or running benchmarks
  -h, --help      Show this help text
EOF
}

die() {
    echo "error: $*" >&2
    exit 2
}

require_val() {
    local flag="$1"
    local argc="$2"
    local val="${3-}"
    if [[ "$argc" -lt 2 || -z "$val" ]]; then
        die "${flag} requires a non-empty value"
    fi
}

# Pure-bash unsigned decimal bound check (bash 3.2 safe, avoids 64-bit signed overflow).
uint_le() {
    local raw="$1"
    local max_str="$2"
    local stripped="${raw#"${raw%%[!0]*}"}"
    if [[ -z "$stripped" ]]; then
        stripped="0"
    fi
    if [[ "${#stripped}" -lt "${#max_str}" ]]; then
        return 0
    fi
    if [[ "${#stripped}" -gt "${#max_str}" ]]; then
        return 1
    fi
    [[ ! "$stripped" > "$max_str" ]]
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

abs_from_caller() {
    local p="$1"
    if [[ "$p" == /* ]]; then
        printf '%s\n' "$p"
    else
        printf '%s/%s\n' "$caller_pwd" "$p"
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)
            require_val "$1" "$#" "${2-}"
            out_dir="$2"
            shift 2
            ;;
        --cache)
            require_val "$1" "$#" "${2-}"
            cache_dir="$2"
            shift 2
            ;;
        --target)
            require_val "$1" "$#" "${2-}"
            sim_target="$2"
            shift 2
            ;;
        --seed)
            require_val "$1" "$#" "${2-}"
            seed="$2"
            shift 2
            ;;
        --run-id)
            require_val "$1" "$#" "${2-}"
            run_id="$2"
            shift 2
            ;;
        --bench-bin)
            require_val "$1" "$#" "${2-}"
            bench_bin_override="$2"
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
            require_val "$1" "$#" "${2-}"
            sota_categories="$2"
            shift 2
            ;;
        --sota-runs)
            require_val "$1" "$#" "${2-}"
            sota_runs="$2"
            shift 2
            ;;
        --sota-warmup)
            require_val "$1" "$#" "${2-}"
            sota_warmup="$2"
            shift 2
            ;;
        --thread-scaling)
            require_val "$1" "$#" "${2-}"
            thread_scaling="$2"
            shift 2
            ;;
        --probe-runs)
            require_val "$1" "$#" "${2-}"
            probe_runs="$2"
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

if [[ ! "$seed" =~ ^[0-9]+$ ]] || ! uint_le "$seed" "18446744073709551615"; then
    die "--seed must be an unsigned 64-bit integer (0..18446744073709551615), got '$seed'"
fi
if [[ ! "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]]; then
    die "invalid --run-id '$run_id' (expected [A-Za-z0-9][A-Za-z0-9._-]{0,127})"
fi
if [[ "$sota_only" -eq 1 && "$sota_mode" -eq 0 ]]; then
    die "--sota-only and --no-sota are mutually exclusive"
fi
if [[ -n "$thread_scaling" && "$sota_mode" -eq 0 ]]; then
    die "--thread-scaling and --no-sota are mutually exclusive"
fi
if [[ -n "$sota_runs" ]]; then
    if [[ ! "$sota_runs" =~ ^[1-9][0-9]*$ ]] || ! uint_le "$sota_runs" "4294967295"; then
        die "--sota-runs must be a positive u32 integer, got '$sota_runs'"
    fi
fi
if [[ -n "$sota_warmup" ]]; then
    if [[ ! "$sota_warmup" =~ ^[0-9]+$ ]] || ! uint_le "$sota_warmup" "4294967295"; then
        die "--sota-warmup must be a non-negative u32 integer, got '$sota_warmup'"
    fi
fi
if [[ ! "$probe_runs" =~ ^[1-9][0-9]*$ ]] || ! uint_le "$probe_runs" "1000"; then
    die "--probe-runs must be an integer in 1..1000, got '$probe_runs'"
fi

if [[ -n "$sota_categories" ]]; then
    if [[ ! "$sota_categories" =~ ^[a-z0-9_,]+$ ]]; then
        die "invalid --sota-categories '$sota_categories'"
    fi
    if [[ "$sota_categories" == ,* || "$sota_categories" == *, || "$sota_categories" == *,,* ]]; then
        die "invalid --sota-categories '$sota_categories' (empty category entry)"
    fi
    seen_cats=" "
    old_ifs="$IFS"
    IFS=','
    for cat in $sota_categories; do
        case "$cat" in
            wasm_bundle|wasm_simd128)
                IFS="$old_ifs"
                die "category '$cat' is ingest-only (use 'libimg-bench ingest', not --sota-categories)"
                ;;
        esac
        if [[ " $VALID_SOTA_CATEGORIES " != *" $cat "* ]]; then
            IFS="$old_ifs"
            die "unknown SOTA category '$cat' (expected subset of: ${VALID_SOTA_CATEGORIES})"
        fi
        if [[ "$seen_cats" == *" $cat "* ]]; then
            IFS="$old_ifs"
            die "duplicate SOTA category '$cat' in --sota-categories"
        fi
        seen_cats="${seen_cats}${cat} "
    done
    IFS="$old_ifs"
fi

# Resolve all caller-relative paths before `cd "$repo_root"`.
out_dir="$(abs_from_caller "$out_dir")"
cache_dir="$(abs_from_caller "$cache_dir")"
if [[ -n "${CARGO_TARGET_DIR-}" ]]; then
    target_dir="$(abs_from_caller "$CARGO_TARGET_DIR")"
else
    target_dir="${repo_root}/target"
fi
if [[ -n "$bench_bin_override" ]]; then
    bench_bin="$(abs_from_caller "$bench_bin_override")"
    if [[ "$dry_run" -eq 0 && ( ! -f "$bench_bin" || ! -x "$bench_bin" ) ]]; then
        die "--bench-bin '$bench_bin' does not exist, is not a regular file, or is not executable"
    fi
else
    bench_bin="${target_dir}/release/libimg-bench"
fi

fixture_dir="${LIBIMG_APPLE_FIXTURE_DIR-}"
if [[ -n "$fixture_dir" ]]; then
    fixture_dir="$(abs_from_caller "$fixture_dir")"
    if [[ ! -d "$fixture_dir" || ! -f "${fixture_dir}/sysctl.txt" ]]; then
        die "LIBIMG_APPLE_FIXTURE_DIR '$fixture_dir' must be a directory containing sysctl.txt"
    fi
fi

# Capture Darwin (or read-only synthetic fixture) sysctl & SPDisplays snapshots once.
host_uname_s="$(uname -s)"
is_darwin_probe=0
allow_ext_probe=0
sysctl_dump=""
spdisplays_dump=""
sw_vers_dump=""

if [[ -n "$fixture_dir" ]]; then
    is_darwin_probe=1
    sysctl_dump="$(cat "${fixture_dir}/sysctl.txt")"
    if [[ -f "${fixture_dir}/spdisplays.txt" ]]; then
        spdisplays_dump="$(cat "${fixture_dir}/spdisplays.txt")"
    fi
    if [[ -f "${fixture_dir}/sw_vers.txt" ]]; then
        sw_vers_dump="$(cat "${fixture_dir}/sw_vers.txt")"
    fi
    if [[ -f "${fixture_dir}/enable_external_probes" ]]; then
        allow_ext_probe=1
    fi
elif [[ "$host_uname_s" == "Darwin" ]]; then
    is_darwin_probe=1
    allow_ext_probe=1
    if [[ -x /usr/sbin/sysctl ]]; then
        sysctl_keys=(
            machdep.cpu.brand_string sysctl.proc_translated
            hw.ncpu hw.logicalcpu hw.physicalcpu hw.memsize
            hw.cachelinesize hw.pagesize hw.l1dcachesize hw.l2cachesize
            hw.nperflevels
        )
        for lvl in 0 1 2 3 4 5 6 7; do
            sysctl_keys+=(
                "hw.perflevel${lvl}.name"
                "hw.perflevel${lvl}.logicalcpu"
                "hw.perflevel${lvl}.physicalcpu"
                "hw.perflevel${lvl}.l1dcachesize"
                "hw.perflevel${lvl}.l2cachesize"
                "hw.perflevel${lvl}.cpusperl2"
            )
        done
        sysctl_keys+=(
            hw.optional.arm.FEAT_FP16 hw.optional.arm.FEAT_DotProd
            hw.optional.arm.FEAT_I8MM hw.optional.arm.FEAT_BF16
            hw.optional.arm.FEAT_LSE hw.optional.arm.FEAT_SME
            hw.optional.arm.FEAT_SME2 hw.optional.arm.FEAT_CRC32
            hw.optional.arm.FEAT_SVE2 hw.optional.arm.FEAT_SHA3
            hw.optional.arm.FEAT_FRINTTS hw.optional.arm.FEAT_FCMA
        )
        sysctl_dump="$(/usr/sbin/sysctl -i "${sysctl_keys[@]}" 2>/dev/null || true)"
    fi
    if [[ -x /usr/sbin/system_profiler ]]; then
        spdisplays_dump="$(/usr/sbin/system_profiler SPDisplaysDataType 2>/dev/null || true)"
    fi
    if [[ -x /usr/bin/sw_vers ]]; then
        sw_vers_dump="$(/usr/bin/sw_vers 2>/dev/null || true)"
    fi
fi

sysctl_get() {
    local want="$1"
    printf '%s\n' "$sysctl_dump" | awk -v k="$want" '
        {
            pos = index($0, ":")
            if (pos == 0) next
            key = substr($0, 1, pos - 1)
            gsub(/^[ \t]+|[ \t]+$/, "", key)
            if (key == k) {
                val = substr($0, pos + 1)
                gsub(/^[ \t]+|[ \t\r]+$/, "", val)
                out = val
            }
        }
        END { if (out != "") print out }
    '
}

first_gpu_cores() {
    printf '%s\n' "$spdisplays_dump" | awk -F':' '
        /Total Number of Cores:/ {
            v = $2
            gsub(/^[ \t]+|[ \t\r]+$/, "", v)
            if (v ~ /^[1-9][0-9]*$/) { print v; exit }
        }
    '
}

# Strict ASCII token-boundary Apple M-series matcher mirroring
# `libimg_hal::SimulationTarget::match_apple_brand` (so "Apple M10" -> gen 10, never M1).
detect_sim_target() {
    local brand="$1"
    local gpu_cores="$2"
    local norm
    norm="$(printf '%s' "$brand" | LC_ALL=C tr '[:upper:]' '[:lower:]' | LC_ALL=C tr -cs 'a-z0-9' ' ')"
    local toks=()
    local t
    for t in $norm; do
        toks+=("$t")
    done
    local n="${#toks[@]}"
    local i=0
    while [[ "$i" -lt "$n" ]]; do
        if [[ "${toks[$i]}" == "apple" && $((i + 1)) -lt "$n" ]]; then
            local model="${toks[$((i + 1))]}"
            if [[ "$model" =~ ^m([1-9][0-9]*)$ ]]; then
                local gen_num="${BASH_REMATCH[1]}"
                if ! uint_le "$gen_num" "4294967295"; then
                    i=$((i + 1))
                    continue
                fi
                local tier=""
                if [[ $((i + 2)) -lt "$n" ]]; then
                    tier="${toks[$((i + 2))]}"
                fi
                case "$gen_num" in
                    1)
                        case "$tier" in
                            ultra) echo "m1-ultra" ;;
                            max) echo "m1-max" ;;
                            pro) echo "m1-pro" ;;
                            *) echo "m1" ;;
                        esac
                        return 0
                        ;;
                    2)
                        case "$tier" in
                            ultra) echo "m2-ultra" ;;
                            max)
                                if [[ "$gpu_cores" == "30" ]]; then
                                    echo "m2-max-30c"
                                else
                                    echo "m2-max-38c"
                                fi
                                ;;
                            pro) echo "m2-pro" ;;
                            *) echo "m2" ;;
                        esac
                        return 0
                        ;;
                    3)
                        case "$tier" in
                            ultra) echo "m3-ultra" ;;
                            max) echo "m3-max" ;;
                            pro) echo "m3-pro" ;;
                            *) echo "m3" ;;
                        esac
                        return 0
                        ;;
                    4)
                        case "$tier" in
                            max|ultra)
                                if [[ "$tier" == "ultra" ]]; then
                                    echo "note: mapping unmodeled 'Apple M4 Ultra' to closest offline preset 'm4-max'" >&2
                                fi
                                echo "m4-max"
                                ;;
                            pro) echo "m4-pro" ;;
                            *) echo "m4" ;;
                        esac
                        return 0
                        ;;
                    5)
                        case "$tier" in
                            ultra) echo "m5-ultra" ;;
                            max) echo "m5-max" ;;
                            pro) echo "m5-pro" ;;
                            *) echo "m5" ;;
                        esac
                        return 0
                        ;;
                    *)
                        local chosen="m6"
                        case "$tier" in
                            pro|max|ultra) chosen="m6-max-placeholder" ;;
                        esac
                        if [[ "$gen_num" -gt 6 ]]; then
                            echo "note: mapping future 'Apple M${gen_num}' to closest offline preset '${chosen}'" >&2
                        fi
                        echo "$chosen"
                        return 0
                        ;;
                esac
            fi
        fi
        i=$((i + 1))
    done
    echo "m2-max-38c"
    return 1
}

# Parse Darwin sysctl topology (logical physical p_cores e_cores preferred_mt)
# mirroring `libimg_hal::profile::parse_macos_sysctl` (folds Super/Performance/Prime
# across up to 8 perflevels, so M6 2S+4P+6E -> 6P+6E and M5 Ultra 12S+24P -> 36P+0E).
parse_darwin_topology() {
    printf '%s\n' "$sysctl_dump" | awk '
        function trim(s) { gsub(/^[ \t]+|[ \t\r]+$/, "", s); return s }
        function posint(s) { return (s ~ /^[0-9]+$/ && (s + 0) > 0) ? (s + 0) : 0 }
        {
            pos = index($0, ":")
            if (pos == 0) next
            k = trim(substr($0, 1, pos - 1))
            v = trim(substr($0, pos + 1))
            if (k == "hw.logicalcpu") logical = posint(v)
            else if (k == "hw.ncpu") ncpu = posint(v)
            else if (k == "hw.physicalcpu") physical = posint(v)
            else if (k == "hw.nperflevels") nperf = posint(v)
            else if (k ~ /^hw\.perflevel[0-7]\./) {
                rest = substr(k, 13)
                dot = index(rest, ".")
                idx = substr(rest, 1, dot - 1) + 0
                fld = substr(rest, dot + 1)
                if (fld == "logicalcpu" && v ~ /^[0-9]+$/) plog[idx] = v + 0
                else if (fld == "physicalcpu" && v ~ /^[0-9]+$/) pphy[idx] = v + 0
                else if (fld == "name") {
                    lv = tolower(v)
                    if (index(lv, "efficiency") > 0) { has_eff[idx] = 1; is_eff[idx] = 1 }
                    else if (index(lv, "performance") > 0 || index(lv, "super") > 0 || index(lv, "prime") > 0) {
                        has_eff[idx] = 1; is_eff[idx] = 0
                    }
                }
            }
        }
        END {
            active = (nperf > 0) ? ((nperf < 8) ? nperf : 8) : 8
            pc = 0; ec = 0
            for (i = 0; i < active; i++) {
                cnt = (plog[i] > 0) ? plog[i] : pphy[i]
                if (cnt <= 0) continue
                eff = has_eff[i] ? is_eff[i] : (i > 0 ? 1 : 0)
                if (eff) ec += cnt; else pc += cnt
            }
            psum = pc + ec
            if (logical <= 0) logical = (psum > 0) ? psum : ncpu
            if (logical <= 0) { print "0 0 0 0 0"; exit }
            if (physical <= 0 || physical > logical) physical = logical
            if (pc > 0 && psum == logical) { fp = pc; fe = ec }
            else if (pc > 0 && pc <= logical) { fp = pc; fe = logical - pc }
            else { fp = logical; fe = 0 }
            if (fp > 0 && fe > 0) {
                pref = (fp >= 4) ? fp : (fp + int(fe / 2))
                if (pref < 1) pref = 1
                if (pref > logical) pref = logical
            } else {
                pref = logical
            }
            printf "%d %d %d %d %d\n", logical, physical, fp, fe, pref
        }
    '
}

# Build `1..=logical` scaling ladder mirroring `TargetCapabilities::thread_scaling_ladder`.
build_thread_ladder() {
    local logical="$1"
    local p_cores="$2"
    local e_cores="$3"
    local pref="$4"
    if [[ "$logical" -lt 1 ]]; then
        logical=1
    fi
    {
        local t=1
        while [[ "$t" -le "$logical" ]]; do
            echo "$t"
            t=$((t * 2))
        done
        if [[ "$p_cores" -gt 0 && "$e_cores" -gt 0 && "$p_cores" -le "$logical" ]]; then
            echo "$p_cores"
        fi
        if [[ "$pref" -ge 1 && "$pref" -le "$logical" ]]; then
            echo "$pref"
        fi
        echo "$logical"
    } | sort -nu | awk 'NR > 1 { printf "," } { printf "%s", $1 } END { printf "\n" }'
}

cpu_brand=""
gpu_cores=""
rosetta_translated=0
topo_logical=0
topo_physical=0
topo_p=0
topo_e=0
topo_pref_mt=0

if [[ "$is_darwin_probe" -eq 1 ]]; then
    cpu_brand="$(sysctl_get "machdep.cpu.brand_string")"
    gpu_cores="$(first_gpu_cores)"
    if [[ "$(sysctl_get "sysctl.proc_translated")" == "1" ]]; then
        rosetta_translated=1
        echo "warning: running under Rosetta 2 translation (sysctl.proc_translated=1); NEON/Metal results will not reflect native arm64" >&2
    fi
    read -r topo_logical topo_physical topo_p topo_e topo_pref_mt < <(parse_darwin_topology)
fi

sim_target_norm="$(printf '%s' "$sim_target" | LC_ALL=C tr '[:upper:]' '[:lower:]')"
if [[ "$sim_target_norm" == "auto" ]]; then
    if [[ "$is_darwin_probe" -eq 1 && -n "$cpu_brand" ]]; then
        if sim_target="$(detect_sim_target "$cpu_brand" "$gpu_cores")"; then
            sim_target_source="auto_sysctl"
        else
            sim_target_source="auto_fallback"
        fi
    else
        sim_target="m2-max-38c"
        sim_target_source="auto_fallback"
    fi
else
    if [[ "$sim_target_norm" == "m2-max" ]]; then
        sim_target_norm="m2-max-38c"
    fi
    if [[ ! "$sim_target_norm" =~ ^[a-z0-9-]+$ ]] || [[ " $VALID_TARGETS " != *" $sim_target_norm "* ]]; then
        die "unknown --target '$sim_target' (expected 'auto', 'm2-max', or one of: ${VALID_TARGETS})"
    fi
    sim_target="$sim_target_norm"
fi

# Resolve optional 1..N thread-scaling ladder.
auto_ladder_logical="$topo_logical"
auto_ladder_p="$topo_p"
auto_ladder_e="$topo_e"
auto_ladder_pref="$topo_pref_mt"
if [[ "$auto_ladder_logical" -lt 1 ]]; then
    if command -v nproc >/dev/null 2>&1; then
        auto_ladder_logical="$(nproc 2>/dev/null || echo 1)"
    else
        auto_ladder_logical=1
    fi
    [[ "$auto_ladder_logical" =~ ^[1-9][0-9]*$ ]] || auto_ladder_logical=1
    auto_ladder_p="$auto_ladder_logical"
    auto_ladder_e=0
    auto_ladder_pref="$auto_ladder_logical"
fi
auto_ladder="$(build_thread_ladder "$auto_ladder_logical" "$auto_ladder_p" "$auto_ladder_e" "$auto_ladder_pref")"

scaling_threads=()
scaling_ladder_csv=""
if [[ -n "$thread_scaling" ]]; then
    if [[ "$thread_scaling" == "auto" ]]; then
        scaling_ladder_csv="$auto_ladder"
    else
        if [[ ! "$thread_scaling" =~ ^[0-9,]+$ ]]; then
            die "invalid --thread-scaling '$thread_scaling' (expected 'auto' or comma-separated positive integers)"
        fi
        if [[ "$thread_scaling" == ,* || "$thread_scaling" == *, || "$thread_scaling" == *,,* ]]; then
            die "invalid --thread-scaling '$thread_scaling' (empty entry)"
        fi
        seen_thr=" "
        old_ifs="$IFS"
        IFS=','
        for thr in $thread_scaling; do
            if [[ ! "$thr" =~ ^[1-9][0-9]*$ ]] || ! uint_le "$thr" "4294967295"; then
                IFS="$old_ifs"
                die "invalid thread count '$thr' in --thread-scaling (expected positive u32)"
            fi
            if [[ "$seen_thr" == *" $thr "* ]]; then
                IFS="$old_ifs"
                die "duplicate thread count '$thr' in --thread-scaling"
            fi
            seen_thr="${seen_thr}${thr} "
        done
        IFS="$old_ifs"
        scaling_ladder_csv="$(printf '%s\n' "$thread_scaling" | tr ',' '\n' | sort -nu | awk 'NR > 1 { printf "," } { printf "%s", $1 } END { printf "\n" }')"
    fi
    old_ifs="$IFS"
    IFS=','
    for thr in $scaling_ladder_csv; do
        scaling_threads+=("$thr")
    done
    IFS="$old_ifs"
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

cd "$repo_root"
db_path="${out_dir}/benchmarks.sqlite"
ext_json_path="${out_dir}/macos_external.json"
ext_db_path="${out_dir}/macos_external.sqlite"
host_telemetry_path="${out_dir}/host_telemetry.json"
host_env_path="${out_dir}/host_env.json"
manifest_path="${out_dir}/bundle_manifest.json"
work_dir="${out_dir}/worker_tmp"

repo_root_real="$(canonical_path "$repo_root")"
tracked_data_real="$(canonical_path "${repo_root}/data")"
tracked_db_real="$(canonical_path "${repo_root}/data/benchmarks.sqlite")"
out_dir_real="$(canonical_path "$out_dir")"
out_db_real="$(canonical_path "$db_path")"
ext_db_real="$(canonical_path "$ext_db_path")"
if [[ "$out_dir_real" == "$repo_root_real" \
    || "$out_dir_real" == "$tracked_data_real" \
    || "$out_db_real" == "$tracked_db_real" \
    || "$ext_db_real" == "$tracked_db_real" ]]; then
    die "refusing to write to repository root or tracked ${tracked_db_real}; choose an isolated --out directory"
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

if [[ "$sota_only" -eq 0 ]]; then
    for suite in "${suites[@]}"; do
        if [[ ! -f "$suite" ]]; then
            die "missing suite config '$suite'"
        fi
    done
fi
if [[ "$sota_mode" -eq 1 && ! -f "$SOTA_CONFIG" ]]; then
    die "missing SOTA suite config '$SOTA_CONFIG'"
fi

git_sha="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
git_dirty="false"
if [[ -n "$(git status --porcelain 2>/dev/null || true)" ]]; then
    git_dirty="true"
fi

if [[ "$dry_run" -eq 1 ]]; then
    echo "[dry-run] plan: run_id=${run_id} sim_target=${sim_target} (${sim_target_source}) topology=${topo_logical}L/${topo_p}P/${topo_e}E pref_mt=${topo_pref_mt} rosetta=${rosetta_translated} auto_ladder=${auto_ladder}"
    echo "[dry-run] host telemetry -> ${out_dir}/host_info.txt + ${host_telemetry_path}"
else
    mkdir -p "${out_dir}/jsonl" "$work_dir"
    {
        echo "utc=${utc_iso}"
        echo "run_id=${run_id}"
        echo "git_sha=${git_sha}"
        echo "git_dirty=${git_dirty}"
        echo "uname=$(uname -srm)"
        echo "rustc=$(rustc --version 2>/dev/null || echo missing)"
        echo "sim_target=${sim_target}"
        echo "sim_target_source=${sim_target_source}"
        echo "rosetta_translated=${rosetta_translated}"
        echo "topology_folded=${topo_logical}L/${topo_physical}phys/${topo_p}P/${topo_e}E"
        echo "preferred_mt_threads=${topo_pref_mt}"
        echo "auto_thread_ladder=${auto_ladder}"
        if [[ -n "$sw_vers_dump" ]]; then
            printf '%s\n' "$sw_vers_dump"
        fi
        if [[ -n "$sysctl_dump" ]]; then
            printf '%s\n' "$sysctl_dump"
        fi
        if [[ -n "$spdisplays_dump" ]]; then
            printf '%s\n' "$spdisplays_dump" \
                | grep -E 'Chipset Model:|Total Number of Cores:|Metal Support:|Metal Family:|Vendor:' || true
        fi
        if [[ -z "$fixture_dir" && "$host_uname_s" == "Darwin" && -x /usr/bin/pmset ]]; then
            /usr/bin/pmset -g batt 2>/dev/null | head -n 2 || true
        fi
    } > "${out_dir}/host_info.txt"

    if command -v python3 >/dev/null 2>&1; then
        LIBIMG_AS_SYSCTL="$sysctl_dump" \
        LIBIMG_AS_SPDISPLAYS="$spdisplays_dump" \
        LIBIMG_AS_SWVERS="$sw_vers_dump" \
        python3 - "$host_telemetry_path" "$utc_iso" "$run_id" "$git_sha" "$git_dirty" \
            "$sim_target" "$sim_target_source" "$rosetta_translated" \
            "$topo_logical" "$topo_physical" "$topo_p" "$topo_e" "$topo_pref_mt" \
            "$auto_ladder" "$is_darwin_probe" <<'PY'
import json, os, pathlib, platform, sys

(
    out_p, utc_iso, run_id, git_sha, git_dirty,
    sim_target, sim_target_source, rosetta,
    t_log, t_phys, t_p, t_e, t_pref,
    auto_ladder, is_darwin_probe,
) = sys.argv[1:]

def parse_kv(text):
    kv = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        kv[k.strip()] = v.strip()
    return kv

def opt_pos_int(kv, key):
    raw = kv.get(key, "")
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return None

def flag_bool(kv, key):
    raw = kv.get(key, "")
    return raw.isdigit() and int(raw) > 0

kv = parse_kv(os.environ.get("LIBIMG_AS_SYSCTL", ""))
sw = parse_kv(os.environ.get("LIBIMG_AS_SWVERS", ""))
nperf = opt_pos_int(kv, "hw.nperflevels")
active = min(nperf, 8) if nperf is not None else 8
perflevels = []
p_l1d = None
p_l2 = None
for idx in range(active):
    pfx = f"hw.perflevel{idx}."
    name = kv.get(pfx + "name")
    lcpu = opt_pos_int(kv, pfx + "logicalcpu")
    pcpu = opt_pos_int(kv, pfx + "physicalcpu")
    l1d = opt_pos_int(kv, pfx + "l1dcachesize")
    l2 = opt_pos_int(kv, pfx + "l2cachesize")
    cpl2 = opt_pos_int(kv, pfx + "cpusperl2")
    cnt = lcpu or pcpu or 0
    if name is None and cnt == 0 and l1d is None and l2 is None:
        continue
    lname = (name or "").lower()
    if "efficiency" in lname:
        role = "efficiency"
    elif any(tok in lname for tok in ("performance", "super", "prime")):
        role = "performance"
    else:
        role = "efficiency" if idx > 0 else "performance"
    if cnt > 0 and role == "performance":
        if p_l1d is None:
            p_l1d = l1d
        if p_l2 is None:
            p_l2 = l2
    perflevels.append({
        "index": idx,
        "name": name,
        "role": role,
        "logical_cores": lcpu,
        "physical_cores": pcpu,
        "l1d_cache_bytes": l1d,
        "l2_cache_bytes": l2,
        "cpus_per_l2": cpl2,
    })

isa_keys = (
    ("fp16", "FEAT_FP16"),
    ("dotprod", "FEAT_DotProd"),
    ("i8mm", "FEAT_I8MM"),
    ("bf16", "FEAT_BF16"),
    ("lse", "FEAT_LSE"),
    ("sme", "FEAT_SME"),
    ("sme2", "FEAT_SME2"),
    ("crc32", "FEAT_CRC32"),
    ("sve2", "FEAT_SVE2"),
    ("sha3", "FEAT_SHA3"),
    ("frintts", "FEAT_FRINTTS"),
    ("fcma", "FEAT_FCMA"),
)
isa = {name: flag_bool(kv, f"hw.optional.arm.{feat}") for name, feat in isa_keys}
if isa["sme2"]:
    isa["sme"] = True

gpus = []
cur_gpu = None
for line in os.environ.get("LIBIMG_AS_SPDISPLAYS", "").splitlines():
    if ":" not in line:
        continue
    k, v = (s.strip() for s in line.split(":", 1))
    if k == "Chipset Model":
        if cur_gpu is not None:
            gpus.append(cur_gpu)
        cur_gpu = {
            "chipset_model": v,
            "vendor": None,
            "core_count": None,
            "metal_support": None,
        }
    elif cur_gpu is not None:
        if k == "Vendor":
            cur_gpu["vendor"] = v
        elif k == "Total Number of Cores" and v.isdigit() and int(v) > 0:
            cur_gpu["core_count"] = int(v)
        elif k in ("Metal Support", "Metal Family"):
            cur_gpu["metal_support"] = v
if cur_gpu is not None:
    gpus.append(cur_gpu)

p_int, e_int = int(t_p), int(t_e)
doc = {
    "schema": "libimg.apple_silicon.host_telemetry.v1",
    "recorded_at_utc": utc_iso,
    "run_id": run_id,
    "git_sha": git_sha,
    "git_dirty": git_dirty == "true",
    "sim_target": sim_target,
    "sim_target_source": sim_target_source,
    "darwin_probed": is_darwin_probe == "1",
    "rosetta_translated": rosetta == "1",
    "os": {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "product_name": sw.get("ProductName"),
        "product_version": sw.get("ProductVersion"),
        "build_version": sw.get("BuildVersion"),
    },
    "cpu_brand": kv.get("machdep.cpu.brand_string"),
    "topology": {
        "logical_cores": int(t_log),
        "physical_cores": int(t_phys),
        "performance_cores": p_int,
        "efficiency_cores": e_int,
        "is_hybrid": p_int > 0 and e_int > 0,
        "preferred_mt_threads": int(t_pref),
        "thread_scaling_ladder": [int(x) for x in auto_ladder.split(",") if x],
        "cacheline_bytes": opt_pos_int(kv, "hw.cachelinesize"),
        "pagesize_bytes": opt_pos_int(kv, "hw.pagesize"),
        "l1d_cache_bytes": p_l1d or opt_pos_int(kv, "hw.perflevel0.l1dcachesize") or opt_pos_int(kv, "hw.l1dcachesize"),
        "l2_cache_bytes": p_l2 or opt_pos_int(kv, "hw.perflevel0.l2cachesize") or opt_pos_int(kv, "hw.l2cachesize"),
        "system_memory_bytes": opt_pos_int(kv, "hw.memsize"),
        "nperflevels": nperf,
        "perflevels": perflevels,
    },
    "isa": isa,
    "metal_gpus": gpus,
}
pathlib.Path(out_p).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
PY
    fi
fi

if [[ -z "$bench_bin_override" ]]; then
    cargo_build_args=(build --release --locked --target-dir "$target_dir" -p libimg-bench --features simd,wgpu)
    if [[ "$offline_mode" -eq 1 ]]; then
        cargo_build_args+=(--offline)
    fi
    run_cmd cargo "${cargo_build_args[@]}"
else
    if [[ "$dry_run" -eq 1 ]]; then
        echo "[dry-run] reusing prebuilt --bench-bin ${bench_bin}"
    fi
fi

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

sota_caps="${out_dir}/target_capabilities.json"
sota_jsonl="${out_dir}/jsonl/sota_results.jsonl"
sota_summary="${out_dir}/sota_summary.json"
scaling_run_ids_csv=""

if [[ "$sota_mode" -eq 1 ]]; then
    if [[ -n "${scaling_threads[0]+x}" && "$dry_run" -eq 0 ]] && ! command -v python3 >/dev/null 2>&1; then
        die "--thread-scaling requires python3 to extract the primary HostEnv record"
    fi
    sota_args=(
        sota
        --config "$SOTA_CONFIG"
        --cache-dir "$cache_dir"
        --run-id "$run_id"
        --gpu-backend auto
        --allow-missing
        --caps-out "$sota_caps"
        --out "$sota_jsonl"
        --db "$db_path"
        --notes "bench_apple_silicon.sh local zero-sshd (sim_target=${sim_target}, seed=${seed})"
    )
    if [[ "$topo_pref_mt" -ge 1 ]]; then
        sota_args+=(--mt-threads "$topo_pref_mt")
    fi
    if [[ -n "$sota_categories" ]]; then
        sota_args+=(--categories "$sota_categories")
    fi
    if [[ -n "$sota_runs" ]]; then
        sota_args+=(--runs "$sota_runs")
    fi
    if [[ -n "$sota_warmup" ]]; then
        sota_args+=(--warmup "$sota_warmup")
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

    # Optional 1..N thread-scaling sweep reusing the primary Metal-probed HostEnv record.
    if [[ -n "${scaling_threads[0]+x}" ]]; then
        scale_cats="${sota_categories:-$DEFAULT_SCALING_CATEGORIES}"
        if [[ "$dry_run" -eq 1 ]]; then
            echo "[dry-run] extract primary HostEnv record from ${sota_jsonl} -> ${host_env_path}"
        else
            python3 - "$sota_jsonl" "$host_env_path" <<'PY'
import json, pathlib, sys
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
for line in src.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    rec = json.loads(line)
    if rec.get("kind") == "host_env" or rec.get("record_type") == "host_env":
        dst.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        sys.exit(0)
sys.stderr.write(f"error: no host_env BenchRecord found in {src}\n")
sys.exit(1)
PY
        fi
        for thr in "${scaling_threads[@]}"; do
            s_run_id="${run_id}-t${thr}"
            if [[ -z "$scaling_run_ids_csv" ]]; then
                scaling_run_ids_csv="$s_run_id"
            else
                scaling_run_ids_csv="${scaling_run_ids_csv},${s_run_id}"
            fi
            s_jsonl="${out_dir}/jsonl/sota_scaling_t${thr}.jsonl"
            s_summary="${out_dir}/sota_scaling_t${thr}.json"
            scale_args=(
                sota
                --config "$SOTA_CONFIG"
                --cache-dir "$cache_dir"
                --run-id "$s_run_id"
                --host-env-json "$host_env_path"
                --gpu-backend auto
                --allow-missing
                --mt-threads "$thr"
                --categories "$scale_cats"
                --out "$s_jsonl"
                --db "$db_path"
                --notes "bench_apple_silicon.sh thread-scaling mt_threads=${thr} (sim_target=${sim_target}, seed=${seed})"
            )
            if [[ -n "$sota_runs" ]]; then
                scale_args+=(--runs "$sota_runs")
            fi
            if [[ -n "$sota_warmup" ]]; then
                scale_args+=(--warmup "$sota_warmup")
            fi
            if [[ "$offline_mode" -eq 1 ]]; then
                scale_args+=(--skip-real-assets)
            fi
            if [[ "$dry_run" -eq 1 ]]; then
                run_cmd "$bench_bin" "${scale_args[@]}"
                echo "[dry-run] sota scaling summary (${thr}T) -> ${s_summary}"
            else
                "$bench_bin" "${scale_args[@]}" > "$s_summary"
            fi
        done
    fi
fi

# Optional macOS-native external tool probes (informational, subprocess wall time).
if [[ "$dry_run" -eq 1 ]]; then
    echo "[dry-run] optional macOS sips/ImageIO and LibRaw (dcraw_emu) 14-family+DNG probe (runs=${probe_runs}, case-insensitive; Darwin only) -> ${ext_json_path} + ${ext_db_path}"
    echo "[dry-run] verify SQLite schema/integrity (${db_path}) -> ${manifest_path}"
elif [[ "$allow_ext_probe" -eq 1 ]] && command -v python3 >/dev/null 2>&1; then
    if command -v sips >/dev/null 2>&1 || command -v dcraw_emu >/dev/null 2>&1; then
        python3 - "$cache_dir" "$ext_json_path" "$ext_db_path" "$run_id" "$utc_iso" "$probe_runs" "$sota_caps" <<'PY'
import hashlib, json, os, pathlib, shutil, sqlite3, statistics, subprocess, sys, tempfile, time

cache = pathlib.Path(sys.argv[1]).resolve()
out_path = pathlib.Path(sys.argv[2])
db_path = pathlib.Path(sys.argv[3])
run_id = sys.argv[4]
recorded_at_utc = sys.argv[5]
probe_runs = int(sys.argv[6])
caps_path = pathlib.Path(sys.argv[7])
probe_warmup = 2 if probe_runs >= 2 else 1

host_env_sha256 = None
if caps_path.is_file():
    try:
        host_env_sha256 = json.loads(caps_path.read_text(encoding="utf-8")).get("host_env_sha256")
    except (OSError, ValueError):
        host_env_sha256 = None

SCHEMA_ID = "libimg.macos_external_probe.v3"
results = {
    "schema": SCHEMA_ID,
    "run_id": run_id,
    "host_env_sha256": host_env_sha256,
    "recorded_at_utc": recorded_at_utc,
    "methodology": "cli_subprocess",
    "threads": 1,
    "note": "Optional subprocess wall-time probes (includes CLI startup and temp-file I/O).",
    "tools": {},
    "probes": [],
}

BENIGN_SUBDIRS = ("real", "synthetic")
RAW_EXTS = (
    "dng", "cr2", "cr3", "nef", "arw", "orf", "rw2", "raf",
    "pef", "srw", "rwl", "3fr", "mos", "erf", "mrw",
)
SIPS_EXTS = ("png", "jpg", "jpeg", "webp", "tif", "tiff", "jxl", "avif") + RAW_EXTS
PROBE_TIMEOUT_S = 60

def select_benign(ext, limit=3):
    # Strictly allowlist benign corpus subdirs (never bombs/, masks/, sha256/, or symlinks),
    # matching extensions case-insensitively for case-sensitive APFS volumes.
    want = "." + ext
    found = []
    for sub in BENIGN_SUBDIRS:
        d = cache / sub
        if not d.is_dir() or d.is_symlink():
            continue
        entries = sorted(
            (
                p for p in d.iterdir()
                if p.suffix.lower() == want and p.is_file() and not p.is_symlink()
            ),
            key=lambda p: p.name,
        )
        found.extend(entries)
    return found[:limit]

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def probe_version(cmd):
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        text = (cp.stdout or cp.stderr or "").strip()
        return text.splitlines()[0][:200] if text else None
    except (OSError, subprocess.TimeoutExpired):
        return None

def run_once(cmd, dst_path, env, timeout_s):
    dst_path.unlink(missing_ok=True)
    t0 = time.perf_counter_ns()
    subprocess.run(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        check=True, env=env, timeout=timeout_s,
    )
    dt = time.perf_counter_ns() - t0
    if not dst_path.is_file():
        raise RuntimeError("empty_output")
    out_bytes = dst_path.stat().st_size
    if out_bytes <= 0:
        raise RuntimeError("empty_output")
    return dt, out_bytes

def time_cmd(cmd, dst_path, warmup=probe_warmup, n=probe_runs, timeout_s=PROBE_TIMEOUT_S):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    for _ in range(warmup):
        run_once(cmd, dst_path, env, timeout_s)
    samples = []
    out_bytes = 0
    for _ in range(n):
        dt, out_bytes = run_once(cmd, dst_path, env, timeout_s)
        samples.append(dt)
    med = int(round(statistics.median(samples)))
    mad = int(round(statistics.median([abs(x - med) for x in samples])))
    mn = min(samples)
    mx = max(samples)
    return {
        "runs": n,
        "output_bytes": out_bytes,
        "median_ns": med,
        "mad_ns": mad,
        "min_ns": mn,
        "max_ns": mx,
        "median_ms": med / 1e6,
        "mad_ms": mad / 1e6,
        "min_ms": mn / 1e6,
        "max_ms": mx / 1e6,
        "samples_ns": samples,
    }

def record_probe(engine_id, engine_version, path, dst_path, cmd):
    rel = str(path.relative_to(cache))
    fam = path.suffix.lstrip(".").lower()
    if fam == "jpeg":
        fam = "jpg"
    elif fam == "tif":
        fam = "tiff"
    base = {
        "run_id": run_id,
        "host_env_sha256": host_env_sha256,
        "recorded_at_utc": recorded_at_utc,
        "engine_id": engine_id,
        "engine_version": engine_version or "unknown",
        "methodology": "cli_subprocess",
        "threads": 1,
        "format_family": fam,
        "file": rel,
        "input_bytes": path.stat().st_size,
        "input_sha256": sha256_file(path),
    }
    try:
        stats = time_cmd(cmd, dst_path)
        results["probes"].append({**base, **stats})
    except subprocess.TimeoutExpired:
        results["probes"].append({**base, "error": "timeout", "timeout_s": PROBE_TIMEOUT_S})
    except subprocess.CalledProcessError as exc:
        results["probes"].append({**base, "error": "nonzero_exit", "error_rc": exc.returncode})
    except RuntimeError as exc:
        results["probes"].append({**base, "error": str(exc)})
    except OSError as exc:
        results["probes"].append({**base, "error": f"os_error:{exc.errno}"})

with tempfile.TemporaryDirectory(prefix="libimg-macos-probe-") as td:
    sips = shutil.which("sips")
    if sips:
        sips_ver = probe_version([sips, "--version"])
        results["tools"]["sips"] = sips_ver
        for ext in SIPS_EXTS:
            for p in select_benign(ext):
                dst = pathlib.Path(td) / "out.bmp"
                record_probe("sips_imageio", sips_ver, p, dst, [sips, "-s", "format", "bmp", str(p), "--out", str(dst)])
    dcraw = shutil.which("dcraw_emu")
    if dcraw:
        dcraw_ver = probe_version([dcraw])
        results["tools"]["dcraw_emu"] = dcraw_ver
        for ext in RAW_EXTS:
            for p in select_benign(ext):
                dst = pathlib.Path(td) / "out.ppm"
                record_probe("libraw_dcraw_emu_q0", dcraw_ver, p, dst, [dcraw, "-w", "-W", "-4", "-q", "0", "-Z", str(dst), str(p)])

out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

# Persist external probes into a separate isolated SQLite DB so `benchmarks.sqlite`
# retains the exact `libimg-bench-schema` DDL untouched.
strict_kw = " STRICT" if sqlite3.sqlite_version_info >= (3, 37, 0) else ""
con = sqlite3.connect(str(db_path))
try:
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS schema_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ){strict_kw}
        """
    )
    con.execute(
        "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema', ?)",
        (SCHEMA_ID,),
    )
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS external_probes (
            run_id TEXT NOT NULL,
            host_env_sha256 TEXT,
            recorded_at_utc TEXT NOT NULL,
            engine_id TEXT NOT NULL,
            engine_version TEXT NOT NULL,
            methodology TEXT NOT NULL CHECK (methodology = 'cli_subprocess'),
            threads INTEGER NOT NULL CHECK (threads >= 1),
            format_family TEXT NOT NULL,
            file TEXT NOT NULL,
            input_bytes INTEGER NOT NULL CHECK (input_bytes >= 0),
            input_sha256 TEXT NOT NULL,
            output_bytes INTEGER CHECK (output_bytes IS NULL OR output_bytes > 0),
            runs INTEGER CHECK (runs IS NULL OR runs >= 1),
            median_ns INTEGER CHECK (median_ns IS NULL OR median_ns >= 0),
            mad_ns INTEGER CHECK (mad_ns IS NULL OR mad_ns >= 0),
            min_ns INTEGER CHECK (min_ns IS NULL OR min_ns >= 0),
            max_ns INTEGER CHECK (max_ns IS NULL OR max_ns >= 0),
            median_ms REAL,
            mad_ms REAL,
            min_ms REAL,
            max_ms REAL,
            timeout_s INTEGER,
            error TEXT,
            error_rc INTEGER,
            samples_ns_json TEXT,
            PRIMARY KEY (run_id, engine_id, file)
        ){strict_kw}
        """
    )
    con.executemany(
        """
        INSERT OR REPLACE INTO external_probes (
            run_id, host_env_sha256, recorded_at_utc, engine_id, engine_version,
            methodology, threads, format_family, file, input_bytes, input_sha256,
            output_bytes, runs, median_ns, mad_ns, min_ns, max_ns,
            median_ms, mad_ms, min_ms, max_ms, timeout_s, error, error_rc,
            samples_ns_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["run_id"],
                r.get("host_env_sha256"),
                r["recorded_at_utc"],
                r["engine_id"],
                r["engine_version"],
                r["methodology"],
                r["threads"],
                r["format_family"],
                r["file"],
                r["input_bytes"],
                r["input_sha256"],
                r.get("output_bytes"),
                r.get("runs"),
                r.get("median_ns"),
                r.get("mad_ns"),
                r.get("min_ns"),
                r.get("max_ns"),
                r.get("median_ms"),
                r.get("mad_ms"),
                r.get("min_ms"),
                r.get("max_ms"),
                r.get("timeout_s"),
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

# Verify isolated SQLite schema/integrity against `libimg-bench-schema` and emit bundle manifest.
if [[ "$dry_run" -eq 0 ]] && command -v python3 >/dev/null 2>&1; then
    python3 - "$db_path" "$ext_db_path" "$sota_caps" "$manifest_path" \
        "$utc_iso" "$run_id" "$git_sha" "$sim_target" "$seed" \
        "$sota_mode" "$scaling_ladder_csv" "$scaling_run_ids_csv" <<'PY'
import json, pathlib, sqlite3, sys

(
    db_s, ext_db_s, caps_s, man_s,
    utc_iso, run_id, git_sha, sim_target, seed,
    sota_mode, scaling_csv, scaling_ids_csv,
) = sys.argv[1:]

db_path = pathlib.Path(db_s)
if not db_path.is_file():
    sys.stderr.write(f"error: expected isolated SQLite DB at {db_path}\n")
    sys.exit(1)

required_tables = ("machines", "runs", "results", "sota_results")
required_views = ("v_leaderboard", "v_sota_latest")
required_sota_cols = {
    "run_id", "host_env_sha256", "category", "workload_id", "engine_id",
    "methodology", "threads", "runs", "median_ns", "min_ns", "mad_ns",
}

con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
try:
    ic = con.execute("PRAGMA integrity_check").fetchone()
    if not ic or ic[0] != "ok":
        sys.stderr.write(f"error: {db_path} integrity_check failed: {ic}\n")
        sys.exit(1)
    objs = {
        (t, n)
        for t, n in con.execute("SELECT type, name FROM sqlite_master WHERE type IN ('table', 'view')")
    }
    missing_t = [t for t in required_tables if ("table", t) not in objs]
    missing_v = [v for v in required_views if ("view", v) not in objs]
    if missing_t or missing_v:
        sys.stderr.write(f"error: {db_path} missing schema tables={missing_t} views={missing_v}\n")
        sys.exit(1)
    sota_cols = {r[1] for r in con.execute("PRAGMA table_info(sota_results)")}
    missing_c = sorted(required_sota_cols - sota_cols)
    if missing_c:
        sys.stderr.write(f"error: {db_path} sota_results missing columns={missing_c}\n")
        sys.exit(1)
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in required_tables}
    sota_run_ids = [r[0] for r in con.execute("SELECT DISTINCT run_id FROM sota_results ORDER BY run_id")]
finally:
    con.close()

ext_info = None
ext_path = pathlib.Path(ext_db_s)
if ext_path.is_file():
    econ = sqlite3.connect(f"{ext_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        eic = econ.execute("PRAGMA integrity_check").fetchone()
        if not eic or eic[0] != "ok":
            sys.stderr.write(f"error: {ext_path} integrity_check failed: {eic}\n")
            sys.exit(1)
        ecount = econ.execute("SELECT COUNT(*) FROM external_probes").fetchone()[0]
        eschema = econ.execute("SELECT value FROM schema_meta WHERE key='schema'").fetchone()
        ext_info = {
            "path": ext_path.name,
            "schema": eschema[0] if eschema else None,
            "integrity_check": "ok",
            "external_probes": ecount,
        }
    finally:
        econ.close()

host_env_sha256 = None
caps_path = pathlib.Path(caps_s)
if caps_path.is_file():
    host_env_sha256 = json.loads(caps_path.read_text(encoding="utf-8")).get("host_env_sha256")

manifest = {
    "schema": "libimg.apple_silicon.bundle_manifest.v1",
    "recorded_at_utc": utc_iso,
    "run_id": run_id,
    "git_sha": git_sha,
    "sim_target": sim_target,
    "seed": int(seed),
    "sota_enabled": sota_mode == "1",
    "host_env_sha256": host_env_sha256,
    "thread_scaling": {
        "threads": [int(x) for x in scaling_csv.split(",") if x],
        "run_ids": [x for x in scaling_ids_csv.split(",") if x],
    },
    "benchmarks_sqlite": {
        "path": db_path.name,
        "integrity_check": "ok",
        "row_counts": counts,
        "sota_run_ids": sota_run_ids,
    },
    "external_sqlite": ext_info,
}
pathlib.Path(man_s).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY
fi

echo "Apple Silicon benchmark bundle ready: ${out_dir}"
