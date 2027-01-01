#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Unified programmatic coverage, fuzz, mutation, and variants harness for libimg.
# Measures and ratchets Library, CLI, UI/Browser, Fuzz, Mutants, and Variants
# surfaces against .config/coverage-ratchet.toml (target = 100.0%).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RUN_FAST=0
RUN_CODE=0
RUN_CLI=0
RUN_UI=0
RUN_FUZZ=0
RUN_MUTANTS=0
MUTANTS_FULL=0
MUTANTS_DIFF=""
MUTANTS_SLICE=""
MUTANTS_JOBS=""
RUN_VARIANTS=0
RUN_ALL=0
JSON_OUT=0
CHECK_RATCHET=0
SELF_TEST=0
OUT_PATH=""
SUMMARY_MD=""
TARGET_DIR=""
TOOLCHAIN=""
RATCHET_PATH=".config/coverage-ratchet.toml"
BASELINE_PATH="baselines/coverage-baseline.json"
MERGE_FILES=()

print_usage() {
  cat <<'EOF'
Usage:
  scripts/coverage.sh [--fast] [--code] [--cli] [--ui] [--fuzz]
                      [--mutants | --mutants-full | --mutants-diff PATH]
                      [--variants] [--all]
                      [--merge JSON ...]
                      [--json] [--check] [--out PATH] [--summary-md PATH]
                      [--target-dir DIR] [--toolchain TC] [--mutants-jobs N]
                      [--ratchet PATH] [--baseline PATH]
                      [--self-test] [-h | --help]

Runs deterministic coverage and assurance measurements for libimg from the
repository root without modifying tracked files or polluting ./target.
When no pillar flag is supplied, defaults to --fast.

Pillars:
  --fast                Zero-compilation gate: script syntax, ratchet &
                        .config/mutants.toml validation, baseline consistency,
                        fuzz & variants inventory, and static declarative
                        CLI/UI/WASM manifest coverage.
  --code                Rust workspace line/function/region coverage via
                        cargo-llvm-cov across all workspace crates (matching
                        the CI workspace + opt-in ai/wgpu test matrix).
  --cli                 Build and introspect `img` (--help tree + `img mcp`
                        tools/list + live output-mode smoke) and `libimg-bench`
                        (--features ai --help tree); measure exercised vs total
                        subcommands, flags, output modes, env vars, and tools.
  --ui                  Export /bench/ from data/benchmarks.sqlite, extract the
                        landing page & /api/ redirect from pages.yml, build
                        libimg-wasm (when wasm-bindgen is available), serve on
                        an ephemeral 127.0.0.1 HTTP server, and drive headless
                        Chrome CDP (--remote-debugging-pipe) with V8 precise
                        coverage and real interactive DOM crawling across
                        routes, controls, light/dark themes, and 1440x900 +
                        390x844 viewports. Exits non-zero on any console error,
                        uncaught JS exception, or HTTP >= 400.
  --fuzz                Inventory fuzz/fuzz_targets/* & fuzz/corpus/*, list
                        uncovered untrusted-input boundaries (incl. Issue #3),
                        run deterministic corpus replay (test-subset fuzz-replay)
                        + in-crate fuzz smoke, and cargo-check fuzz/Cargo.toml.
  --mutants             Run cargo-mutants (--config .config/mutants.toml) on
                        the scoped core module slice in coverage-ratchet.toml.
  --mutants-full        Run cargo-mutants across the full workspace (excluding
                        globs configured in .config/mutants.toml).
  --mutants-diff PATH   Run cargo-mutants --in-diff PATH (for PR diff checks).
  --mutants-slice NAME  Run a named [mutants.slices.<NAME>] entry (or "all" for
                        core_slice plus every configured expanded slice).
  --variants            Inventory and run all proptest suites, format/SIMD/wgpu
                        matrix tests, and feature-flag + cross-ISA cargo checks
                        (scalar, x86_64 AVX2, aarch64 NEON, wasm32 SIMD128, wgpu).
  --all                 Run --fast + --code + --cli + --ui + --fuzz + --mutants
                        + --variants.
  --merge JSON          Merge one or more prior libimg.coverage@v1 JSON reports
                        (repeatable) into a single report (supports --check,
                        --out, --json, and --summary-md).

Options:
  --json                Emit a single JSON object (libimg.coverage@v1) to stdout.
  --check               Enforce floors in .config/coverage-ratchet.toml for all
                        executed/merged pillars (fails closed on missing tools).
  --out PATH            Write the JSON report to PATH.
  --summary-md PATH     Write a Markdown summary table to PATH (also appends to
                        $GITHUB_STEP_SUMMARY automatically when set).
  --target-dir DIR      Optional persistent Cargo target directory (outside the
                        repo recommended). Defaults to an isolated temporary
                        directory deleted automatically on exit.
  --toolchain TC        Optional rustup toolchain (e.g. 1.101.0).
  --mutants-jobs N      Parallel cargo-mutants jobs (default: min(4, nproc)).
  --ratchet PATH        Ratchet TOML path (default: .config/coverage-ratchet.toml).
  --baseline PATH       Baseline JSON path (default: baselines/coverage-baseline.json).
  --self-test           Run built-in unit tests for parsers, V8 merging, and
                        ratchet logic.
  -h, --help            Show this help message and exit.

Exit codes:
  0  All executed pillars and ratchet checks passed.
  1  One or more checks, ratchet floors, UI error gates, or tools failed.
  2  Invalid CLI usage or missing Python 3.11+.
EOF
}

require_value() {
  local flag="$1"
  local remaining="$2"
  if [[ "${remaining}" -lt 2 || -z "${3:-}" ]]; then
    echo "error: ${flag} requires a non-empty value" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast) RUN_FAST=1; shift ;;
    --code) RUN_CODE=1; shift ;;
    --cli) RUN_CLI=1; shift ;;
    --ui) RUN_UI=1; shift ;;
    --fuzz) RUN_FUZZ=1; shift ;;
    --mutants) RUN_MUTANTS=1; shift ;;
    --mutants-full) RUN_MUTANTS=1; MUTANTS_FULL=1; shift ;;
    --mutants-diff)
      require_value "$1" "$#" "${2:-}"
      RUN_MUTANTS=1
      MUTANTS_DIFF="$2"
      shift 2
      ;;
    --mutants-slice)
      require_value "$1" "$#" "${2:-}"
      RUN_MUTANTS=1
      MUTANTS_SLICE="$2"
      shift 2
      ;;
    --mutants-jobs)
      require_value "$1" "$#" "${2:-}"
      if [[ ! "$2" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: --mutants-jobs must be a positive integer (got '$2')" >&2
        exit 2
      fi
      MUTANTS_JOBS="$2"
      shift 2
      ;;
    --variants) RUN_VARIANTS=1; shift ;;
    --all) RUN_ALL=1; shift ;;
    --merge)
      require_value "$1" "$#" "${2:-}"
      MERGE_FILES+=("$2")
      shift 2
      ;;
    --json) JSON_OUT=1; shift ;;
    --check) CHECK_RATCHET=1; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    --out) require_value "$1" "$#" "${2:-}"; OUT_PATH="$2"; shift 2 ;;
    --summary-md) require_value "$1" "$#" "${2:-}"; SUMMARY_MD="$2"; shift 2 ;;
    --target-dir) require_value "$1" "$#" "${2:-}"; TARGET_DIR="$2"; shift 2 ;;
    --toolchain)
      require_value "$1" "$#" "${2:-}"
      if [[ ! "$2" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
        echo "error: invalid --toolchain '$2'" >&2
        exit 2
      fi
      TOOLCHAIN="$2"
      shift 2
      ;;
    --ratchet) require_value "$1" "$#" "${2:-}"; RATCHET_PATH="$2"; shift 2 ;;
    --baseline) require_value "$1" "$#" "${2:-}"; BASELINE_PATH="$2"; shift 2 ;;
    -h|--help) print_usage; exit 0 ;;
    *)
      echo "error: unknown option '$1' (run with --help for usage)" >&2
      exit 2
      ;;
  esac
done

mut_modes="${MUTANTS_FULL}"
if [[ -n "${MUTANTS_DIFF}" ]]; then mut_modes=$(( mut_modes + 1 )); fi
if [[ -n "${MUTANTS_SLICE}" ]]; then mut_modes=$(( mut_modes + 1 )); fi
if [[ "${mut_modes}" -gt 1 ]]; then
  echo "error: --mutants-full, --mutants-diff, and --mutants-slice are mutually exclusive" >&2
  exit 2
fi

if [[ "${RUN_ALL}" -eq 1 ]]; then
  RUN_FAST=1
  RUN_CODE=1
  RUN_CLI=1
  RUN_UI=1
  RUN_FUZZ=1
  RUN_MUTANTS=1
  RUN_VARIANTS=1
fi

if [[ "${SELF_TEST}" -eq 0 && "${#MERGE_FILES[@]}" -eq 0 && \
      "${RUN_FAST}" -eq 0 && "${RUN_CODE}" -eq 0 && "${RUN_CLI}" -eq 0 && \
      "${RUN_UI}" -eq 0 && "${RUN_FUZZ}" -eq 0 && "${RUN_MUTANTS}" -eq 0 && \
      "${RUN_VARIANTS}" -eq 0 ]]; then
  RUN_FAST=1
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "error: required interpreter '${PYTHON_BIN}' not found on PATH" >&2
  exit 2
fi

SCRATCH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/libimg-coverage.XXXXXX")"
cleanup() {
  rm -rf -- "${SCRATCH_DIR}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

EFFECTIVE_TARGET_DIR="${TARGET_DIR:-${SCRATCH_DIR}/target}"

"${PYTHON_BIN}" - \
  "${REPO_ROOT}" \
  "${SCRATCH_DIR}" \
  "${EFFECTIVE_TARGET_DIR}" \
  "${RUN_FAST}" \
  "${RUN_CODE}" \
  "${RUN_CLI}" \
  "${RUN_UI}" \
  "${RUN_FUZZ}" \
  "${RUN_MUTANTS}" \
  "${MUTANTS_FULL}" \
  "${MUTANTS_DIFF}" \
  "${MUTANTS_SLICE}" \
  "${MUTANTS_JOBS}" \
  "${RUN_VARIANTS}" \
  "${JSON_OUT}" \
  "${CHECK_RATCHET}" \
  "${SELF_TEST}" \
  "${OUT_PATH}" \
  "${SUMMARY_MD}" \
  "${TOOLCHAIN}" \
  "${RATCHET_PATH}" \
  "${BASELINE_PATH}" \
  ${MERGE_FILES[@]+"${MERGE_FILES[@]}"} <<'PY'
from __future__ import annotations

import base64
import datetime as dt
import functools
import http.server
import json
import os
import pathlib
import pty
import re
import select
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.parse

if sys.version_info < (3, 11):
    print(f"error: Python 3.11+ is required (found {sys.version.split()[0]})", file=sys.stderr)
    sys.exit(2)

import tomllib

REPORT_SCHEMA = "libimg.coverage@v1"
RATCHET_SCHEMA = "libimg.coverage-ratchet@v1"

CLI_CRATES = frozenset({"libimg-agent", "libimg-bench"})
TEST_SUPPORT_CRATES = frozenset({"libimg-test"})

# Exact CI test profiles used for --code (never --workspace --all-features because
# libimg-py/extension-module intentionally omits linking libpython).
CODE_TEST_PROFILES: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("workspace", ("--workspace",), False),
    ("libimg-ai-all-features", ("-p", "libimg-ai", "--all-features"), True),
    ("libimg-ai-wgpu-simd-parallel", ("-p", "libimg", "--features", "ai,wgpu,simd,parallel"), True),
    ("libimg-bench-ai", ("-p", "libimg-bench", "--features", "ai"), True),
)

# Declarative untrusted-input fuzz boundary registry. Coverage is verified
# programmatically against fuzz/fuzz_targets/*.rs and fuzz/src/*.rs tokens.
FUZZ_BOUNDARIES: tuple[dict[str, Any], ...] = (
    {
        "id": "codec_probe_preflight",
        "crate": "libimg-codec",
        "surface": "Container sniffing & B1-B10 prefix/source preflight",
        "markers": ("sniff_container", "check_container_preflight"),
        "issue": None,
        "notes": "Covered by fuzz_probe.",
    },
    {
        "id": "codec_decode_full",
        "crate": "libimg-codec",
        "surface": "decode_auto + multi-frame GIF/ICO/TIFF/WebP decoders",
        "markers": ("decode_auto", "decode_gif_frames"),
        "issue": None,
        "notes": "Covered by fuzz_decode.",
    },
    {
        "id": "codec_decode_streaming",
        "crate": "libimg-codec",
        "surface": "Chunked/interrupted sequential & seekable row decoders",
        "markers": ("open_stream_decoder", "open_seekable_stream_decoder"),
        "issue": None,
        "notes": "Covered by fuzz_decode_source.",
    },
    {
        "id": "raw_dng_and_camera_raw",
        "crate": "libimg-raw",
        "surface": "DNG/camera RAW preflight, ROI decode, Bayer/X-Trans unpack, CameraProfile TOML",
        "markers": ("decode_dng_source", "decode_camera_raw_source"),
        "issue": None,
        "notes": "Covered by fuzz_dng_parse.",
    },
    {
        "id": "pipeline_dag_and_mcp",
        "crate": "libimg-agent",
        "surface": "DagDocument JSON/TOML, dry_run_bytes, Pipeline ops, MCP stdio JSON-RPC",
        "markers": ("run_mcp_stdio", "dry_run_bytes"),
        "issue": None,
        "notes": "Covered by fuzz_pipeline_and_agent.",
    },
    {
        "id": "ai_safetensors_and_manifest",
        "crate": "libimg-ai",
        "surface": "SafeTensorsFile::from_bytes, TensorView dequant, ModelManifest JSON",
        "markers": ("SafeTensorsFile", "ModelManifest"),
        "issue": 3,
        "notes": "Covered by fuzz_ai_and_ops (GitHub Issue #3): header/expansion bombs under tight ResourceBudget.",
    },
    {
        "id": "ai_clip_bpe_tokenizer",
        "crate": "libimg-ai",
        "surface": "ClipBpeTokenizer::from_json_vocab_and_merges_str, encode/decode",
        "markers": ("ClipBpeTokenizer", "from_json_vocab_and_merges_str"),
        "issue": 3,
        "notes": "Covered by fuzz_ai_and_ops (GitHub Issue #3): BPE heap-threshold & UTF-8 boundaries.",
    },
    {
        "id": "ops_lut_parsers",
        "crate": "libimg-ops",
        "surface": "parse_cube_lut, parse_cube_comments, parse_3dl_lut, parse_3dl_shaped_lut, parse_csp_lut",
        "markers": ("parse_cube_lut", "parse_3dl_lut", "parse_csp_lut"),
        "issue": 3,
        "notes": "Covered by fuzz_lut_and_color (GitHub Issue #3): .cube/.3dl/.csp shaper & dimension bombs.",
    },
    {
        "id": "ops_icc_profile",
        "crate": "libimg-ops",
        "surface": "ColorProfile::from_icc (direct binary ICC v2/v4 parser & LUT transform)",
        "markers": ("from_icc",),
        "issue": None,
        "notes": "Covered by fuzz_icc_xmp_dcp.",
    },
    {
        "id": "core_xmp_and_sidecar",
        "crate": "libimg-core",
        "surface": "XmpDocument::parse, merge_xmp_disjoint, sidecar hierarchical keywords",
        "markers": ("XmpDocument", "merge_xmp_disjoint"),
        "issue": None,
        "notes": "Covered by fuzz_icc_xmp_dcp.",
    },
    {
        "id": "raw_dcp_and_opcodes",
        "crate": "libimg-raw",
        "surface": "DngCameraProfile::from_dcp_bytes, LensCorrectionProfile TOML, parse_opcode_list",
        "markers": ("from_dcp_bytes", "parse_opcode_list"),
        "issue": None,
        "notes": "Covered by fuzz_icc_xmp_dcp.",
    },
    {
        "id": "io_zip_eip_index",
        "crate": "libimg-io",
        "surface": "inspect_zip_bytes / inspect_zip_source (ZIP/EIP archive index)",
        "markers": ("inspect_zip_bytes", "inspect_zip_source"),
        "issue": None,
        "notes": "Covered by fuzz_zip_style_store (plus deterministic libimg-io fuzz_coalesce test).",
    },
    {
        "id": "agent_style_profile",
        "crate": "libimg-agent",
        "surface": "StyleProfile TOML/JSON & CLI geometry parsers (crop/homography/aspect)",
        "markers": ("StyleProfile", "parse_homography_cli"),
        "issue": None,
        "notes": "Covered by fuzz_zip_style_store.",
    },
    {
        "id": "store_multirep_tiles",
        "crate": "libimg-store",
        "surface": "Multi-rep tile store, pool eviction, ROI/proxy invariants",
        "markers": ("libimg_store",),
        "issue": None,
        "notes": "Covered by fuzz_zip_style_store (plus deterministic in-crate tests/fuzz_store.rs).",
    },
    {
        "id": "wasm_json_and_api",
        "crate": "libimg-wasm",
        "surface": "WasmResourceBudget JSON, apply_op_chain_rgba8_raw JSON, wasm32 API boundary",
        "markers": ("libimg_wasm",),
        "issue": None,
        "notes": "Covered by fuzz_wasm_ffi_py.",
    },
    {
        "id": "ffi_c_abi",
        "crate": "libimg-ffi",
        "surface": "C ABI boundary (null/length/JSON/UTF-8 validation)",
        "markers": ("libimg_ffi",),
        "issue": None,
        "notes": "Covered by fuzz_wasm_ffi_py via safe libimg_ffi::boundary validators (fuzz/ stays unsafe-free) plus extern \"C\" replay in fuzz_ffi_regressions.",
    },
    {
        "id": "py_pyo3_boundary",
        "crate": "libimg-py",
        "surface": "PyO3 / PEP 3118 buffer-protocol conversion boundary",
        "markers": ("libimg_py",),
        "issue": None,
        "notes": "Covered by fuzz_wasm_ffi_py via safe PyO3 module registration & memoryview buffer-protocol export.",
    },
)

IN_CRATE_FUZZ_TESTS: tuple[tuple[str, str], ...] = (
    ("libimg-codec", "adversarial_fuzz"),
    ("libimg-io", "fuzz_coalesce"),
    ("libimg-store", "fuzz_store"),
)

# Feature-flag & cross-ISA compile/test matrix for --variants.
VARIANT_CHECKS: tuple[dict[str, Any], ...] = (
    {"id": "libimg:no-default", "kind": "feature", "args": ("check", "--locked", "-p", "libimg", "--no-default-features")},
    {"id": "libimg:default", "kind": "feature", "args": ("check", "--locked", "-p", "libimg")},
    {"id": "libimg:ai", "kind": "feature", "args": ("check", "--locked", "-p", "libimg", "--features", "ai")},
    {"id": "libimg:wgpu", "kind": "feature", "args": ("check", "--locked", "-p", "libimg", "--features", "wgpu")},
    {"id": "libimg:all-features", "kind": "feature", "args": ("check", "--locked", "-p", "libimg", "--all-features")},
    {"id": "libimg-ai:no-default", "kind": "feature", "args": ("check", "--locked", "-p", "libimg-ai", "--no-default-features")},
    {"id": "libimg-ai:all-features", "kind": "feature", "args": ("check", "--locked", "-p", "libimg-ai", "--all-features")},
    {"id": "libimg-codec:no-default", "kind": "feature", "args": ("check", "--locked", "-p", "libimg-codec", "--no-default-features")},
    {"id": "libimg-hal:no-default", "kind": "feature", "args": ("check", "--locked", "-p", "libimg-hal", "--no-default-features")},
    {"id": "libimg-hal:all-features", "kind": "feature", "args": ("check", "--locked", "-p", "libimg-hal", "--all-features")},
    {"id": "libimg-bench:no-default", "kind": "feature", "args": ("check", "--locked", "-p", "libimg-bench", "--no-default-features")},
    {"id": "libimg-bench:all-features", "kind": "feature", "args": ("check", "--locked", "-p", "libimg-bench", "--all-features")},
    {"id": "libimg-py:extension-module", "kind": "feature", "args": ("check", "--locked", "-p", "libimg-py", "--features", "extension-module")},
    {
        "id": "libimg-wasm:minimal",
        "kind": "target",
        "target": "wasm32-unknown-unknown",
        "args": ("check", "--locked", "-p", "libimg-wasm", "--target", "wasm32-unknown-unknown", "--no-default-features", "--features", "minimal"),
    },
    {
        "id": "libimg-wasm:web_default",
        "kind": "target",
        "target": "wasm32-unknown-unknown",
        "args": ("check", "--locked", "-p", "libimg-wasm", "--target", "wasm32-unknown-unknown", "--no-default-features", "--features", "web_default"),
    },
    {
        "id": "libimg-wasm:full_raw_hdr",
        "kind": "target",
        "target": "wasm32-unknown-unknown",
        "args": ("check", "--locked", "-p", "libimg-wasm", "--target", "wasm32-unknown-unknown", "--no-default-features", "--features", "full_raw_hdr"),
    },
    {
        "id": "libimg-simd:aarch64-neon",
        "kind": "isa",
        "target": "aarch64-unknown-linux-gnu",
        "args": ("check", "--locked", "-p", "libimg-simd", "--target", "aarch64-unknown-linux-gnu"),
    },
    {
        "id": "libimg-simd:wasm32-simd128",
        "kind": "isa",
        "target": "wasm32-unknown-unknown",
        "rustflags": "-Ctarget-feature=+simd128",
        "args": ("check", "--locked", "-p", "libimg-simd", "--target", "wasm32-unknown-unknown"),
    },
    {
        "id": "libimg-simd:wasm32-wasip1-simd128-run",
        "kind": "isa_test",
        "target": "wasm32-wasip1",
        "runner_tool": "wasmtime",
        "rustflags": "-Ctarget-feature=+simd128",
        "env": {"CARGO_TARGET_WASM32_WASIP1_RUNNER": "wasmtime run --env PROPTEST_CASES=32"},
        "args": ("test", "--locked", "-p", "libimg-simd", "--target", "wasm32-wasip1", "--test", "simd_parity"),
    },
    {
        "id": "libimg-io:wasm32-wasip1-deflate-run",
        "kind": "isa_test",
        "target": "wasm32-wasip1",
        "runner_tool": "wasmtime",
        "env": {"CARGO_TARGET_WASM32_WASIP1_RUNNER": "wasmtime run"},
        "args": ("test", "--locked", "-p", "libimg-io", "--target", "wasm32-wasip1", "--lib", "--test", "deflate_rfc_e2e"),
    },
    {
        "id": "libimg-codec:format_edge_matrix",
        "kind": "matrix_test",
        "args": ("test", "--locked", "-p", "libimg-codec", "--test", "format_edge_matrix"),
    },
    {
        "id": "libimg-wgpu:wgpu_graph_and_shaders",
        "kind": "isa_test",
        "args": ("test", "--locked", "-p", "libimg-wgpu", "--test", "wgpu_graph_and_shaders"),
    },
)

PRIMARY_DASHBOARD_ROUTES = ("overview", "leaderboard", "color", "wasm", "cut", "compare", "safety")
DETAIL_DASHBOARD_ROUTES = ("trial", "run", "library")
UI_VIEWPORTS = (
    {"name": "1440x900", "width": 1440, "height": 900, "mobile": False},
    {"name": "390x844", "width": 390, "height": 844, "mobile": True},
)
UI_THEMES = ("light", "dark")

IMG_ENV_VARS = (
    "IMG_AGENT",
    "LIBIMG_AGENT",
    "IMG_FORMAT",
    "LIBIMG_FORMAT",
    "IMG_CONFIG",
    "IMG_MAX_MEM",
    "IMG_MAX_BYTES_READ",
    "IMG_MAX_WIDTH",
    "IMG_MAX_HEIGHT",
    "IMG_TIMEOUT_MS",
    "LIBIMG_RELEASE_BASE_URL",
    "LIBIMG_GIT_URL",
    "NO_COLOR",
    "TERM",
)

INLINE_FAVICON = (
    '<link rel="icon" type="image/svg+xml" '
    'href="data:image/svg+xml,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' viewBox=\'0 0 1 1\'/%3E" />'
)


def log(msg: str) -> None:
    print(f"[coverage] {msg}", file=sys.stderr, flush=True)


def pct(covered: int, total: int) -> float:
    if total <= 0:
        return 100.0
    return round((covered * 100.0) / total, 2)


def metric_obj(covered: int, total: int) -> dict[str, Any]:
    return {"covered": int(covered), "total": int(total), "percent": pct(covered, total)}


def tail_lines(text: str, limit: int = 20) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[-limit:])


def sanitize_text(text: str, root: pathlib.Path, extra_paths: tuple[pathlib.Path, ...] = ()) -> str:
    out = text
    for p in (root, *extra_paths):
        s = str(p)
        if s and s != "/":
            out = out.replace(s + "/", "").replace(s, ".")
    home = os.environ.get("HOME", "")
    if home and home != "/":
        out = out.replace(home, "$HOME")
    return out


def cargo_prefix(toolchain: str) -> list[str]:
    return ["cargo", f"+{toolchain}"] if toolchain else ["cargo"]


def rustc_prefix(toolchain: str) -> list[str]:
    return ["rustc", f"+{toolchain}"] if toolchain else ["rustc"]


def base_cargo_env(target_dir: pathlib.Path) -> dict[str, str]:
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    env.setdefault("PYO3_PYTHON", sys.executable)
    return env


def run_cmd(
    cmd: list[str],
    cwd: pathlib.Path,
    *,
    env: dict[str, str] | None = None,
    input_bytes: bytes | None = None,
    timeout: int | None = None,
) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        return (
            proc.returncode,
            proc.stdout.decode("utf-8", errors="replace"),
            proc.stderr.decode("utf-8", errors="replace"),
        )
    except FileNotFoundError as exc:
        return 127, "", str(exc)
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode("utf-8", errors="replace")
        err = (exc.stderr or b"").decode("utf-8", errors="replace")
        return 124, out, f"{err}\ntimeout after {timeout}s"


def parse_libtest_counts(output: str) -> dict[str, int]:
    passed = failed = ignored = 0
    for m in re.finditer(
        r"test result:\s*(?:ok|FAILED)\.\s*(\d+)\s+passed;\s*(\d+)\s+failed;\s*(\d+)\s+ignored;",
        output,
    ):
        passed += int(m.group(1))
        failed += int(m.group(2))
        ignored += int(m.group(3))
    return {"passed": passed, "failed": failed, "ignored": ignored}


def find_chrome() -> str | None:
    env_bin = os.environ.get("CHROME_BIN", "").strip()
    if env_bin:
        return env_bin if pathlib.Path(env_bin).is_file() or shutil.which(env_bin) else None
    for name in ("google-chrome", "chromium", "chromium-browser", "/usr/bin/google-chrome"):
        found = shutil.which(name)
        if found:
            return found
    return None


def detect_tools(root: pathlib.Path, toolchain: str) -> dict[str, Any]:
    rc, rustc_out, _ = run_cmd([*rustc_prefix(toolchain), "--version"], root, timeout=15)
    rustc_ver = rustc_out.strip() if rc == 0 else None

    installed_targets: list[str] = []
    installed_components: list[str] = []
    if shutil.which("rustup"):
        tc_args = ["--toolchain", toolchain] if toolchain else []
        rc_t, out_t, _ = run_cmd(["rustup", "target", "list", "--installed", *tc_args], root, timeout=15)
        if rc_t == 0:
            installed_targets = sorted(ln.strip() for ln in out_t.splitlines() if ln.strip())
        rc_c, out_c, _ = run_cmd(["rustup", "component", "list", "--installed", *tc_args], root, timeout=15)
        if rc_c == 0:
            installed_components = sorted(ln.strip() for ln in out_c.splitlines() if ln.strip())

    has_llvm_tools = any(c.startswith("llvm-tools") for c in installed_components)
    if not has_llvm_tools:
        rc_s, sysroot, _ = run_cmd([*rustc_prefix(toolchain), "--print", "sysroot"], root, timeout=15)
        if rc_s == 0 and sysroot.strip():
            has_llvm_tools = any(pathlib.Path(sysroot.strip()).glob("lib/rustlib/*/bin/llvm-cov*"))

    def _ver(cmd: list[str], present: bool) -> str | None:
        if not present:
            return None
        r, o, _ = run_cmd(cmd, root, timeout=15)
        return o.strip().splitlines()[0] if r == 0 and o.strip() else None

    has_llvm_cov = shutil.which("cargo-llvm-cov") is not None
    has_mutants = shutil.which("cargo-mutants") is not None
    has_fuzz = shutil.which("cargo-fuzz") is not None
    has_wb = shutil.which("wasm-bindgen") is not None
    chrome = find_chrome()
    return {
        "toolchain": toolchain or "active",
        "rustc": rustc_ver,
        "llvm_tools_preview": has_llvm_tools,
        "cargo_llvm_cov": _ver(["cargo", "llvm-cov", "--version"], has_llvm_cov),
        "cargo_mutants": _ver(["cargo", "mutants", "--version"], has_mutants),
        "cargo_fuzz": _ver(["cargo", "fuzz", "--version"], has_fuzz),
        "wasm_bindgen": _ver(["wasm-bindgen", "--version"], has_wb),
        "chrome": _ver([chrome, "--version"], chrome is not None) if chrome else None,
        "installed_targets": installed_targets,
    }


def load_workspace_members(root: pathlib.Path) -> dict[str, pathlib.Path]:
    ws = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    members: dict[str, pathlib.Path] = {}
    for rel in ws["workspace"]["members"]:
        mdir = root / rel
        pkg = tomllib.loads((mdir / "Cargo.toml").read_text(encoding="utf-8"))["package"]["name"]
        members[pkg] = mdir
    return dict(sorted(members.items()))


def crate_group(name: str) -> str:
    if name in CLI_CRATES:
        return "cli"
    if name in TEST_SUPPORT_CRATES:
        return "test_support"
    return "library"


# ---------------------------------------------------------------------------
# Lightweight Rust lexical helpers (comment stripping & balanced delimiters)
# ---------------------------------------------------------------------------

def strip_rust_comments(src: str) -> str:
    """Replace // and nested /* */ comments with spaces while preserving strings & newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        # Raw string r#"..."# or br#"..."#
        if ch == "r" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_") or (
            src[i - 1] == "b" and (i == 1 or not (src[i - 2].isalnum() or src[i - 2] == "_"))
        )):
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                hashes = "#" * (j - i - 1)
                end_pat = '"' + hashes
                k = src.find(end_pat, j + 1)
                if k == -1:
                    out.append(src[i:])
                    break
                out.append(src[i : k + len(end_pat)])
                i = k + len(end_pat)
                continue
        if ch == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                elif src[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            out.append(src[i:j])
            i = j
            continue
        if ch == "'" and i + 2 < n:
            if src[i + 1] == "\\":
                k = src.find("'", i + 2)
                if k != -1 and k - i <= 12 and "\n" not in src[i:k]:
                    out.append(src[i : k + 1])
                    i = k + 1
                    continue
            elif src[i + 2] == "'":
                out.append(src[i : i + 3])
                i += 3
                continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            if j == -1:
                out.append(" " * (n - i))
                break
            out.append(" " * (j - i))
            i = j
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if src[j : j + 2] == "/*":
                    depth += 1
                    j += 2
                elif src[j : j + 2] == "*/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            out.append("".join("\n" if c == "\n" else " " for c in src[i:j]))
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "r" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_") or src[i - 1] == "b"):
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                end_pat = '"' + ("#" * (j - i - 1))
                k = src.find(end_pat, j + 1)
                if k == -1:
                    return -1
                i = k + len(end_pat)
                continue
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "'" and i + 2 < n:
            if src[i + 1] == "\\":
                k = src.find("'", i + 2)
                if k != -1 and k - i <= 12 and "\n" not in src[i:k]:
                    i = k + 1
                    continue
            elif src[i + 2] == "'":
                i += 3
                continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def split_top_level(src: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    start = 0
    i = 0
    n = len(src)
    pairs = {"(": ")", "[": "]", "{": "}"}
    angle = 0
    while i < n:
        ch = src[i]
        if ch in pairs:
            end = find_matching(src, i, ch, pairs[ch])
            if end == -1:
                break
            i = end + 1
            continue
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == sep and angle == 0:
            parts.append(src[start:i])
            start = i + 1
        i += 1
    if start < n:
        parts.append(src[start:])
    return parts


def extract_string_literals(src: str) -> list[str]:
    out: list[str] = []
    for m in re.finditer(r'r(#*)"(.*?)"\1|"((?:\\.|[^"\\])*)"', src, re.S):
        if m.group(2) is not None:
            out.append(m.group(2))
        else:
            out.append(m.group(3).replace('\\"', '"').replace("\\\\", "\\"))
    return out


def to_kebab(ident: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", ident)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1-\2", s)
    return s.replace("_", "-").lower()


# ---------------------------------------------------------------------------
# Pillar 1: Rust code coverage (cargo-llvm-cov)
# ---------------------------------------------------------------------------

def aggregate_llvm_cov(
    payload: dict[str, Any],
    root: pathlib.Path,
    members: dict[str, pathlib.Path],
) -> dict[str, Any]:
    data_list = payload.get("data") or []
    if not data_list:
        raise ValueError("llvm-cov JSON missing data[0]")
    files = data_list[0].get("files") or []
    root_resolved = root.resolve()

    by_crate: dict[str, dict[str, Any]] = {}
    for name, mdir in members.items():
        all_src = sorted(
            p.relative_to(root_resolved).as_posix()
            for p in (mdir / "src").rglob("*.rs")
        )
        by_crate[name] = {
            "group": crate_group(name),
            "lines": [0, 0],
            "functions": [0, 0],
            "regions": [0, 0],
            "all_src": set(all_src),
            "seen_src": set(),
            "files": [],
        }

    dir_to_crate = {
        (mdir / "src").resolve().relative_to(root_resolved).as_posix() + "/": name
        for name, mdir in members.items()
    }
    excluded_external = 0
    excluded_non_src = 0

    for entry in files:
        raw_fn = entry.get("filename", "")
        fpath = pathlib.Path(raw_fn)
        try:
            rel = (fpath if fpath.is_absolute() else root_resolved / fpath).resolve().relative_to(root_resolved).as_posix()
        except ValueError:
            excluded_external += 1
            continue
        crate_name = None
        for prefix, cname in dir_to_crate.items():
            if rel.startswith(prefix):
                crate_name = cname
                break
        if crate_name is None:
            excluded_non_src += 1
            continue
        summ = entry.get("summary") or {}
        bucket = by_crate[crate_name]
        bucket["seen_src"].add(rel)
        for key in ("lines", "functions", "regions"):
            s = summ.get(key) or {}
            bucket[key][0] += int(s.get("covered", 0))
            bucket[key][1] += int(s.get("count", 0))
        ls = summ.get("lines") or {}
        fs = summ.get("functions") or {}
        rs = summ.get("regions") or {}
        bucket["files"].append(
            {
                "file": rel,
                "lines": metric_obj(int(ls.get("covered", 0)), int(ls.get("count", 0))),
                "functions": metric_obj(int(fs.get("covered", 0)), int(fs.get("count", 0))),
                "regions": metric_obj(int(rs.get("covered", 0)), int(rs.get("count", 0))),
            }
        )

    def _sum_group(names: list[str]) -> dict[str, Any]:
        return {
            "crate_count": len(names),
            "lines": metric_obj(sum(by_crate[n]["lines"][0] for n in names), sum(by_crate[n]["lines"][1] for n in names)),
            "functions": metric_obj(sum(by_crate[n]["functions"][0] for n in names), sum(by_crate[n]["functions"][1] for n in names)),
            "regions": metric_obj(sum(by_crate[n]["regions"][0] for n in names), sum(by_crate[n]["regions"][1] for n in names)),
        }

    crates_out: dict[str, Any] = {}
    for name in sorted(by_crate):
        b = by_crate[name]
        uninst = sorted(b["all_src"] - b["seen_src"])
        lowest = sorted(
            (f for f in b["files"] if f["lines"]["total"] > 0),
            key=lambda f: (f["lines"]["percent"], -f["lines"]["total"], f["file"]),
        )[:5]
        crates_out[name] = {
            "group": b["group"],
            "lines": metric_obj(*b["lines"]),
            "functions": metric_obj(*b["functions"]),
            "regions": metric_obj(*b["regions"]),
            "instrumented_files": len(b["seen_src"]),
            "total_src_files": len(b["all_src"]),
            "uninstrumented_src_files": uninst,
            "lowest_files": lowest,
        }

    all_names = sorted(by_crate)
    lib_names = [n for n in all_names if crate_group(n) == "library"]
    cli_names = [n for n in all_names if crate_group(n) == "cli"]
    prod_names = lib_names + cli_names
    return {
        "workspace_total": _sum_group(all_names),
        "production_total": _sum_group(prod_names),
        "library_total": _sum_group(lib_names),
        "cli_total": _sum_group(cli_names),
        "excluded_external_files": excluded_external,
        "excluded_non_src_files": excluded_non_src,
        "crates": crates_out,
    }


def run_code_pillar(
    root: pathlib.Path,
    scratch: pathlib.Path,
    target_dir: pathlib.Path,
    toolchain: str,
    tools: dict[str, Any],
    members: dict[str, pathlib.Path],
) -> dict[str, Any]:
    if not tools["cargo_llvm_cov"] or not tools["llvm_tools_preview"]:
        missing = []
        if not tools["llvm_tools_preview"]:
            missing.append("llvm-tools-preview (rustup component add llvm-tools-preview)")
        if not tools["cargo_llvm_cov"]:
            missing.append("cargo-llvm-cov (cargo install --locked cargo-llvm-cov)")
        return {
            "status": "skip",
            "mode": "live",
            "reason": "missing required tool(s): " + ", ".join(missing),
        }

    env = base_cargo_env(target_dir)
    # Omit DWARF debuginfo (~83% of instrumented test-binary size) while keeping
    # symbols and __llvm_cov* sections intact (do not set strip = "symbols").
    env.setdefault("CARGO_PROFILE_DEV_DEBUG", "0")
    env.setdefault("CARGO_PROFILE_TEST_DEBUG", "0")
    env.setdefault("CARGO_INCREMENTAL", "0")
    # Pin proptest RNG seed so coverage measurements stay reproducible across runs.
    env.setdefault("PROPTEST_RNG_SEED", "42")
    cp = cargo_prefix(toolchain)
    receipts: list[dict[str, Any]] = []
    t0 = time.monotonic()

    clean_cmd = [*cp, "llvm-cov", "clean", "--workspace"]
    log("code: cleaning prior llvm-cov workspace artifacts")
    rc, out, err = run_cmd(clean_cmd, root, env=env)
    receipts.append({"step": "clean", "command": shlex.join(clean_cmd), "exit_code": rc})
    if rc != 0:
        return {
            "status": "fail",
            "mode": "live",
            "reason": f"cargo llvm-cov clean failed (rc={rc})",
            "receipts": receipts,
            "stderr_tail": sanitize_text(tail_lines(err or out), root, (scratch, target_dir)),
        }

    any_failed = False
    failures: list[str] = []
    for label, prof_args, req_wgpu in CODE_TEST_PROFILES:
        cmd = [*cp, "llvm-cov", "--locked", "--no-cfg-coverage", *prof_args, "--no-fail-fast", "--no-report"]
        penv = dict(env)
        if req_wgpu:
            penv["LIBIMG_REQUIRE_WGPU"] = "1"
        log(f"code: running profile {label}")
        pt0 = time.monotonic()
        rc, out, err = run_cmd(cmd, root, env=penv)
        counts = parse_libtest_counts(out)
        rec: dict[str, Any] = {
            "step": label,
            "command": ("LIBIMG_REQUIRE_WGPU=1 " if req_wgpu else "") + shlex.join(cmd),
            "exit_code": rc,
            "duration_s": round(time.monotonic() - pt0, 1),
            "tests": counts,
        }
        if rc != 0:
            any_failed = True
            failures.append(f"{label} (rc={rc})")
            out_lines = out.splitlines()
            excerpt: list[str] = []
            for idx, ln in enumerate(out_lines):
                if "FAILED" in ln or "panicked at" in ln or (ln.startswith("---- ") and ln.endswith(" stdout ----")):
                    excerpt.append(ln)
                    if "panicked at" in ln and idx + 1 < len(out_lines):
                        excerpt.append(out_lines[idx + 1])
                    if len(excerpt) >= 40:
                        break
            if excerpt:
                rec["failed_excerpt"] = sanitize_text("\n".join(excerpt), root, (scratch, target_dir))
            rec["tail"] = sanitize_text(tail_lines(out + "\n" + err, 30), root, (scratch, target_dir))
        receipts.append(rec)

    report_path = scratch / "llvm-cov-summary.json"
    rep_cmd = [*cp, "llvm-cov", "report", "--json", "--summary-only", "--output-path", str(report_path)]
    log("code: exporting llvm-cov JSON summary")
    rc, out, err = run_cmd(rep_cmd, root, env=env)
    receipts.append(
        {
            "step": "report",
            "command": shlex.join([*cp, "llvm-cov", "report", "--json", "--summary-only", "--output-path", "<scratch>/llvm-cov-summary.json"]),
            "exit_code": rc,
        }
    )
    if rc != 0 or not report_path.is_file():
        return {
            "status": "fail",
            "mode": "live",
            "reason": f"cargo llvm-cov report failed (rc={rc})",
            "receipts": receipts,
            "stderr_tail": sanitize_text(tail_lines(err or out), root, (scratch, target_dir)),
        }

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    agg = aggregate_llvm_cov(payload, root, members)
    return {
        "status": "fail" if any_failed else "pass",
        "mode": "live",
        "rustc": tools["rustc"],
        "cargo_llvm_cov": tools["cargo_llvm_cov"],
        "duration_s": round(time.monotonic() - t0, 1),
        "failures": failures,
        "notes": (
            "Aggregates crates/<name>/src/**/*.rs only (excludes external crates and tests/). "
            "libimg-py/extension-module is excluded from test linking and checked in --variants. "
            "Files compiled out by host #[cfg(target_arch)] or opt-in features are listed in uninstrumented_src_files."
        ),
        "receipts": receipts,
        **agg,
    }


# ---------------------------------------------------------------------------
# Pillar 2: CLI & MCP declarative surface coverage (img + libimg-bench)
# ---------------------------------------------------------------------------

def _parse_attrs_and_body(item: str) -> tuple[list[str], str]:
    s = item.strip()
    attrs: list[str] = []
    while s.startswith("#["):
        end = find_matching(s, 1, "[", "]")
        if end == -1:
            break
        attrs.append(s[2:end].strip())
        s = s[end + 1 :].strip()
    return attrs, s


def _parse_clap_field_flags(
    body: str,
    structs: dict[str, str],
    seen: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    for raw in split_top_level(body, ","):
        if not raw.strip():
            continue
        attrs, rest = _parse_attrs_and_body(raw)
        if not rest or ":" not in rest:
            continue
        fname, ftype = (p.strip() for p in rest.split(":", 1))
        fname = re.sub(r"^pub(?:\([^)]*\))?\s+", "", fname).strip()
        if any(re.match(r"command\s*\(\s*subcommand\b", a) for a in attrs):
            continue
        if any(re.match(r"command\s*\(\s*flatten\b", a) for a in attrs):
            tname = re.sub(r"^(?:Box<|Option<)|>$", "", ftype).strip()
            if tname in structs and tname not in seen:
                flags.extend(_parse_clap_field_flags(structs[tname], structs, seen | {tname}))
            continue
        arg_attrs = [a for a in attrs if re.match(r"arg\s*\(", a)]
        if not arg_attrs:
            continue
        inner = ", ".join(a[a.find("(") + 1 : a.rfind(")")] for a in arg_attrs)
        long_name: str | None = None
        short_name: str | None = None
        aliases: list[str] = []
        hidden = False
        is_global = False
        for tok in split_top_level(inner, ","):
            t = tok.strip()
            if t == "long":
                long_name = "--" + fname.replace("_", "-")
            elif m := re.match(r'^long\s*=\s*"([^"]+)"$', t):
                long_name = "--" + m.group(1)
            elif t == "short":
                short_name = "-" + fname[0]
            elif m := re.match(r"^short\s*=\s*'([^'])'$", t):
                short_name = "-" + m.group(1)
            elif m := re.match(r'^(?:visible_)?alias\s*=\s*"([^"]+)"$', t):
                aliases.append("--" + m.group(1))
            elif re.match(r"^hide\s*=\s*true$", t):
                hidden = True
            elif re.match(r"^global\s*=\s*true$", t):
                is_global = True
        if long_name or short_name:
            flags.append(
                {
                    "long": long_name or short_name,
                    "short": short_name,
                    "aliases": sorted(set(aliases)),
                    "hidden": hidden,
                    "global": is_global,
                }
            )
    return flags


def parse_clap_source(src: str, root_struct: str, cmd_enum: str) -> dict[str, Any]:
    clean = strip_rust_comments(src)
    structs: dict[str, str] = {}
    enums: dict[str, str] = {}
    for m in re.finditer(r"\b(struct|enum)\s+([A-Za-z_]\w*)\s*\{", clean):
        kind, name = m.group(1), m.group(2)
        open_idx = m.end() - 1
        close_idx = find_matching(clean, open_idx, "{", "}")
        if close_idx == -1:
            continue
        body = clean[open_idx + 1 : close_idx]
        if kind == "struct":
            structs[name] = body
        else:
            enums[name] = body

    if root_struct not in structs or cmd_enum not in enums:
        raise ValueError(f"missing clap {root_struct} or {cmd_enum}")

    global_flags = _parse_clap_field_flags(structs[root_struct], structs, frozenset({root_struct}))
    subcommands: dict[str, dict[str, Any]] = {}
    for raw in split_top_level(enums[cmd_enum], ","):
        if not raw.strip():
            continue
        attrs, rest = _parse_attrs_and_body(raw)
        if not rest:
            continue
        vm = re.match(r"^([A-Za-z_]\w*)(.*)$", rest, re.S)
        if not vm:
            continue
        vname, tail = vm.group(1), vm.group(2).strip()
        cmd_name = to_kebab(vname)
        aliases: list[str] = []
        feature_gate: str | None = None
        for a in attrs:
            if a.startswith("command("):
                inner = a[a.find("(") + 1 : a.rfind(")")]
                for tok in split_top_level(inner, ","):
                    t = tok.strip()
                    if nm := re.match(r'^name\s*=\s*"([^"]+)"$', t):
                        cmd_name = nm.group(1)
                    elif am := re.match(r'^(?:visible_)?alias\s*=\s*"([^"]+)"$', t):
                        aliases.append(am.group(1))
            elif fm := re.match(r'^cfg\s*\(\s*feature\s*=\s*"([^"]+)"\s*\)$', a):
                feature_gate = fm.group(1)
        sflags: list[dict[str, Any]] = []
        has_nested_subcmd = False
        if tail.startswith("{") and tail.endswith("}"):
            inner_body = tail[1:-1]
            if re.search(r"#\[\s*command\s*\(\s*subcommand\b", inner_body):
                has_nested_subcmd = True
            sflags = _parse_clap_field_flags(inner_body, structs)
        elif tail.startswith("(") and tail.endswith(")"):
            tname = tail[1:-1].strip()
            if tname.startswith("Box<") and tname.endswith(">"):
                tname = tname[4:-1].strip()
            if tname in structs:
                sflags = _parse_clap_field_flags(structs[tname], structs, frozenset({tname}))
        subcommands[cmd_name] = {
            "aliases": sorted(set(aliases)),
            "feature": feature_gate,
            "has_nested_subcommand": has_nested_subcmd,
            "flags": sflags,
        }
    return {"global_flags": global_flags, "subcommands": subcommands}


def parse_mcp_tools_static(src: str) -> list[str]:
    clean = strip_rust_comments(src)
    m = re.search(r"fn\s+tool_descriptors\s*\([^)]*\)[^{]*\{", clean)
    if not m:
        raise ValueError("missing fn tool_descriptors in mcp.rs")
    end = find_matching(clean, m.end() - 1, "{", "}")
    body = clean[m.end() : end]
    return sorted(set(re.findall(r'ToolDescriptor\s*\{\s*name:\s*"([^"]+)"', body)))


def parse_help_flags(help_text: str, *, keep_version: bool = False) -> set[str]:
    flags: set[str] = set()
    ignored = ("--help",) if keep_version else ("--help", "--version")
    for line in help_text.splitlines():
        m = re.match(r"^\s{2,}(?:-[A-Za-z0-9],\s+)?(--[a-z0-9][a-z0-9-]*)\b", line)
        if m and m.group(1) not in ignored:
            flags.add(m.group(1))
    return flags


def parse_help_subcommands(help_text: str, is_img_root: bool = False) -> set[str]:
    cmds: set[str] = set()
    in_section = False
    img_sections = {"Inspect:", "Transform:", "Style:", "Pipeline & Agent:", "Maintenance:"}
    for line in help_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not line.startswith(" "):
            if is_img_root:
                in_section = stripped in img_sections
            else:
                in_section = stripped == "Commands:"
            continue
        if in_section:
            m = re.match(r"^\s{2}([a-z][a-z0-9-]*)(?:,\s*[a-z][a-z0-9-]*)?\s{2,}", line)
            if m and m.group(1) != "help":
                cmds.add(m.group(1))
    return cmds


def _extract_cli_invocations(test_src: str, extra_helpers: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """Extract Command::new / helper CLI invocations (args + env) from Rust test code."""
    clean = strip_rust_comments(test_src)
    invocations: list[dict[str, Any]] = []
    ignored_bins = {"bash", "sh", "node", "python", "python3", "git", "cargo", "rustc", "script"}

    # Detect local helper functions wrapping Command::new with .args(param)
    helper_names = set(extra_helpers)
    for hm in re.finditer(r"\bfn\s+([a-z_]\w*)\s*\(\s*([a-z_]\w*)\s*:\s*&\[&str\]\s*\)[^{]*\{", clean):
        hend = find_matching(clean, hm.end() - 1, "{", "}")
        if hend != -1 and "Command::new" in clean[hm.end() : hend]:
            helper_names.add(hm.group(1))

    # 1. Method-chain invocations starting at Command::new(...) or img_cmd()
    start_re = re.compile(r"(?:(?:std::process::)?Command::new\s*\(|(?<!fn\s)\bimg_cmd\s*\()")
    for m in start_re.finditer(clean):
        open_p = m.end() - 1
        close_p = find_matching(clean, open_p, "(", ")")
        if close_p == -1:
            continue
        if "Command::new" in m.group(0):
            target = clean[open_p + 1 : close_p].strip()
            lit = re.match(r'^"([^"]+)"$', target)
            if lit and lit.group(1) in ignored_bins:
                continue
        # Walk chained .method(...) calls
        pos = close_p + 1
        args: list[str] = []
        envs: dict[str, str] = {}
        while True:
            mm = re.match(r"\s*\.\s*([a-z_]\w*)\s*\(", clean[pos:])
            if not mm:
                break
            mname = mm.group(1)
            mp_open = pos + mm.end() - 1
            mp_close = find_matching(clean, mp_open, "(", ")")
            if mp_close == -1:
                break
            mbody = clean[mp_open + 1 : mp_close]
            if mname in ("arg", "args"):
                args.extend(extract_string_literals(mbody))
            elif mname == "env":
                parts = split_top_level(mbody, ",")
                if len(parts) >= 2:
                    kl = extract_string_literals(parts[0])
                    vl = extract_string_literals(parts[1])
                    if kl:
                        envs[kl[0]] = vl[0] if vl else "<expr>"
            pos = mp_close + 1
        # If assigned to `let mut <var> = ...;`, collect subsequent `<var>.arg(s)/env(...)`
        prefix = clean[max(0, m.start() - 80) : m.start()]
        vm = re.search(r"\blet\s+mut\s+([a-z_]\w*)\s*=\s*$", prefix)
        if vm:
            vname = vm.group(1)
            window = clean[pos : pos + 2500]
            stop = re.search(rf"\b{re.escape(vname)}\s*\.\s*(?:output|status|spawn)\s*\(", window)
            if stop:
                window = window[: stop.start()]
            for cm in re.finditer(rf"\b{re.escape(vname)}\s*\.\s*(arg|args|env)\s*\(", window):
                co = cm.end() - 1
                cc = find_matching(window, co, "(", ")")
                if cc == -1:
                    continue
                cb = window[co + 1 : cc]
                if cm.group(1) in ("arg", "args"):
                    args.extend(extract_string_literals(cb))
                else:
                    parts = split_top_level(cb, ",")
                    if len(parts) >= 2:
                        kl = extract_string_literals(parts[0])
                        vl = extract_string_literals(parts[1])
                        if kl:
                            envs[kl[0]] = vl[0] if vl else "<expr>"
        if args or envs:
            invocations.append({"args": args, "envs": envs, "source": "command"})

    # 2. Helper calls like run_cli(&[...]) / run_cli_raw(&[...])
    for hname in sorted(helper_names):
        for m in re.finditer(rf"(?<!fn\s)\b{re.escape(hname)}\s*\(", clean):
            op = m.end() - 1
            cp = find_matching(clean, op, "(", ")")
            if cp == -1:
                continue
            body = clean[op + 1 : cp]
            args = extract_string_literals(body)
            if hname == "run_cli":
                args = ["--json", *args]
            if args:
                invocations.append({"args": args, "envs": {}, "source": hname})

    # 3. `for (args, ...) in [(&[...][..], ...)]` loops feeding `.args(args)`
    for m in re.finditer(r"\bfor\s+\(\s*args\s*,[^)]*\)\s+in\s+\[", clean):
        ob = m.end() - 1
        cb = find_matching(clean, ob, "[", "]")
        if cb == -1:
            continue
        for tup in split_top_level(clean[ob + 1 : cb], ","):
            ts = tup.strip()
            if ts.startswith("(") and ts.endswith(")"):
                first = split_top_level(ts[1:-1], ",")[0]
                lits = extract_string_literals(first)
                if lits:
                    invocations.append({"args": lits, "envs": {}, "source": "for_args"})

    # 4. `for (k, ...) in [("IMG_...", ...)] { ... .env(k, ...) ... }` table-driven env tests.
    for m in re.finditer(r"\bfor\s+\(([^)]+)\)\s+in\s+\[", clean):
        vars_in_pat = [v.strip() for v in m.group(1).split(",")]
        ob = m.end() - 1
        cb = find_matching(clean, ob, "[", "]")
        if cb == -1:
            continue
        brace = clean.find("{", cb + 1)
        if brace == -1 or brace - cb > 16:
            continue
        bend = find_matching(clean, brace, "{", "}")
        if bend == -1:
            continue
        loop_body = clean[brace + 1 : bend]
        env_idxs = [
            idx
            for idx, vn in enumerate(vars_in_pat)
            if re.match(r"^[a-z_]\w*$", vn) and re.search(rf"\.env\s*\(\s*{re.escape(vn)}\s*,", loop_body)
        ]
        if not env_idxs:
            continue
        for tup in split_top_level(clean[ob + 1 : cb], ","):
            ts = tup.strip()
            if ts.startswith("(") and ts.endswith(")"):
                elems = split_top_level(ts[1:-1], ",")
                envs: dict[str, str] = {}
                for idx in env_idxs:
                    if idx < len(elems):
                        lits = extract_string_literals(elems[idx])
                        if lits:
                            envs[lits[0]] = "<table-expr>"
                if envs:
                    invocations.append({"args": [], "envs": envs, "source": "for_env"})

    return invocations


def _score_cli_surface(
    spec: dict[str, Any],
    invocations: list[dict[str, Any]],
) -> dict[str, Any]:
    subcmds = spec["subcommands"]
    alias_to_cmd: dict[str, str] = {}
    for cname, info in subcmds.items():
        alias_to_cmd[cname] = cname
        for al in info["aliases"]:
            alias_to_cmd[al] = cname

    global_flags = spec["global_flags"]
    global_token_map: dict[str, str] = {}
    for fl in global_flags:
        global_token_map[fl["long"]] = fl["long"]
        if fl["short"]:
            global_token_map[fl["short"]] = fl["long"]
        for al in fl["aliases"]:
            global_token_map[al] = fl["long"]

    seen_subcmds: set[str] = set()
    seen_aliases: set[str] = set()
    seen_global: set[str] = set()
    seen_sub_flags: dict[str, set[str]] = {c: set() for c in subcmds}

    for inv in invocations:
        tokens = inv["args"]
        norm_tokens = [t.split("=", 1)[0] if t.startswith("--") and "=" in t else t for t in tokens]
        for nt in norm_tokens:
            if nt in global_token_map:
                seen_global.add(global_token_map[nt])

        # Identify invoked subcommand (and nested target after `bench`).
        matched_cmds: list[str] = []
        for nt in norm_tokens:
            if nt in alias_to_cmd:
                canon = alias_to_cmd[nt]
                if nt != canon:
                    seen_aliases.add(nt)
                matched_cmds.append(canon)
                if canon == "bench" and subcmds[canon]["has_nested_subcommand"]:
                    continue
                break

        for cname in matched_cmds:
            seen_subcmds.add(cname)
            fmap: dict[str, str] = {}
            for fl in subcmds[cname]["flags"]:
                fmap[fl["long"]] = fl["long"]
                if fl["short"]:
                    fmap[fl["short"]] = fl["long"]
                for al in fl["aliases"]:
                    fmap[al] = fl["long"]
            for nt in norm_tokens:
                if nt in fmap:
                    seen_sub_flags[cname].add(fmap[nt])

    all_sub_names = sorted(subcmds)
    unexercised_subcmds = [c for c in all_sub_names if c not in seen_subcmds]

    all_global_names = sorted(fl["long"] for fl in global_flags)
    unexercised_global = [f for f in all_global_names if f not in seen_global]

    # Per-(subcommand, flag) pairs + global flags (exact total flag surface).
    total_flag_entries = len(all_global_names)
    covered_flag_entries = len(seen_global)
    unexercised_flags: list[str] = [f"global:{f}" for f in unexercised_global]
    per_subcmd: dict[str, Any] = {}
    unique_flags_all: set[str] = set(all_global_names)
    unique_flags_seen: set[str] = set(seen_global)
    hidden_flags: list[str] = []

    for cname in all_sub_names:
        fls = subcmds[cname]["flags"]
        fnames = sorted(fl["long"] for fl in fls)
        for fl in fls:
            if fl["hidden"]:
                hidden_flags.append(f"{cname}:{fl['long']}")
        hit = sorted(seen_sub_flags[cname])
        miss = [f for f in fnames if f not in seen_sub_flags[cname]]
        total_flag_entries += len(fnames)
        covered_flag_entries += len(hit)
        unique_flags_all.update(fnames)
        unique_flags_seen.update(hit)
        unexercised_flags.extend(f"{cname}:{f}" for f in miss)
        per_subcmd[cname] = {
            "exercised": cname in seen_subcmds,
            "aliases": subcmds[cname]["aliases"],
            "feature": subcmds[cname]["feature"],
            "flags": metric_obj(len(hit), len(fnames)),
            "unexercised_flags": miss,
        }

    all_aliases = sorted(al for info in subcmds.values() for al in info["aliases"])
    return {
        "invocation_count": len(invocations),
        "subcommands": metric_obj(len(seen_subcmds), len(all_sub_names)),
        "unexercised_subcommands": unexercised_subcmds,
        "subcommand_aliases": metric_obj(len(seen_aliases), len(all_aliases)),
        "global_flags": metric_obj(len(seen_global), len(all_global_names)),
        "flags": metric_obj(covered_flag_entries, total_flag_entries),
        "unique_flags": metric_obj(len(unique_flags_seen), len(unique_flags_all)),
        "hidden_flags": sorted(hidden_flags),
        "unexercised_flags": unexercised_flags,
        "per_subcommand": per_subcmd,
    }


def _score_img_modes_and_mcp(
    root: pathlib.Path,
    invocations: list[dict[str, Any]],
    mcp_tools: list[str],
    mcp_schemas: dict[str, list[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    test_texts = [
        strip_rust_comments(p.read_text(encoding="utf-8"))
        for p in sorted((root / "crates/libimg-agent/tests").glob("*.rs"))
    ]
    all_tests = "\n".join(test_texts)
    main_clean = strip_rust_comments((root / "crates/libimg-agent/src/main.rs").read_text(encoding="utf-8"))
    cfg_test_idx = main_clean.find("#[cfg(test)]")
    main_tests = main_clean[cfg_test_idx:] if cfg_test_idx != -1 else ""

    def _has_flag(flag: str) -> bool:
        return any(
            (a == flag or a.startswith(flag + "="))
            for inv in invocations
            for a in inv["args"]
        )

    def _has_format_val(val: str) -> bool:
        for inv in invocations:
            args = inv["args"]
            for i, a in enumerate(args):
                if a == f"--format={val}":
                    return True
                if a == "--format" and i + 1 < len(args) and args[i + 1] == val:
                    return True
        return False

    def _has_env(key: str, val: str | None = None) -> bool:
        for inv in invocations:
            if key in inv["envs"]:
                if val is None or inv["envs"][key] == val:
                    return True
        return False

    has_human_non_tty = any(
        inv["args"]
        and "mcp" not in inv["args"]
        and not any(a in ("--json", "--ndjson", "--agent", "--format", "--help", "--version") for a in inv["args"])
        and inv["envs"].get("IMG_AGENT") not in ("1", "true")
        and inv["envs"].get("LIBIMG_AGENT") not in ("1", "true")
        and "IMG_FORMAT" not in inv["envs"]
        for inv in invocations
    )
    has_tty_unit = "stdout_tty: true" in main_tests
    has_tty_pty_e2e = bool(re.search(r"\b(?:openpty|posix_openpt|ptmx)\b|Command::new\(\s*\"script\"\s*\)", all_tests))

    mode_map = {
        "human_non_tty": has_human_non_tty,
        "human_tty_unit": has_tty_unit,
        "human_tty_pty_e2e": has_tty_pty_e2e,
        "human_no_color_flag": _has_flag("--no-color"),
        "human_no_color_env": _has_env("NO_COLOR"),
        "human_term_dumb_env": _has_env("TERM", "dumb"),
        "agent_flag": _has_flag("--agent"),
        "agent_env_img": _has_env("IMG_AGENT", "1"),
        "agent_env_legacy": _has_env("LIBIMG_AGENT", "1"),
        "json_flag": _has_flag("--json"),
        "ndjson_flag": _has_flag("--ndjson"),
        "format_flag_human": _has_format_val("human"),
        "format_flag_json": _has_format_val("json"),
        "format_flag_ndjson": _has_format_val("ndjson"),
        "format_env_img": _has_env("IMG_FORMAT"),
        "format_env_legacy": _has_env("LIBIMG_FORMAT"),
        "mcp_stdio": any("mcp" in inv["args"] for inv in invocations),
    }
    modes_out = {
        "summary": metric_obj(sum(1 for v in mode_map.values() if v), len(mode_map)),
        "modes": mode_map,
        "unexercised": sorted(k for k, v in mode_map.items() if not v),
    }

    env_map = {k: _has_env(k) for k in IMG_ENV_VARS}
    env_out = {
        "summary": metric_obj(sum(1 for v in env_map.values() if v), len(env_map)),
        "vars": env_map,
        "unexercised": sorted(k for k, v in env_map.items() if not v),
    }

    # MCP tools/call coverage (both JSON-RPC `"name": "<tool>"` near `tools/call` and `mcp_call(..., "<tool>", ...)`).
    called_tools: set[str] = set()
    for m in re.finditer(r'\bmcp_call\s*\([^,]+,\s*"([a-z_]+)"', all_tests):
        called_tools.add(m.group(1))
    for m in re.finditer(r'"tools/call"', all_tests):
        win = all_tests[m.start() : m.start() + 260]
        nm = re.search(r'"name"\s*:\s*"([a-z_]+)"', win)
        if nm:
            called_tools.add(nm.group(1))
    hit_tools = sorted(t for t in mcp_tools if t in called_tools)
    miss_tools = sorted(t for t in mcp_tools if t not in called_tools)
    mcp_out: dict[str, Any] = {
        "tools": metric_obj(len(hit_tools), len(mcp_tools)),
        "tool_names": mcp_tools,
        "unexercised_tools": miss_tools,
    }
    if mcp_schemas is not None:
        total_props = 0
        hit_props = 0
        miss_props: list[str] = []
        for tname in mcp_tools:
            props = mcp_schemas.get(tname, [])
            for prop in props:
                total_props += 1
                if re.search(rf'"{re.escape(prop)}"\s*:', all_tests):
                    hit_props += 1
                else:
                    miss_props.append(f"{tname}.{prop}")
        mcp_out["input_schema_properties"] = metric_obj(hit_props, total_props)
        mcp_out["unexercised_properties"] = miss_props
    return modes_out, env_out, mcp_out


def build_cli_binaries(
    root: pathlib.Path,
    target_dir: pathlib.Path,
    toolchain: str,
    *,
    need_img: bool,
    need_bench: bool,
    bench_ai: bool,
) -> tuple[pathlib.Path | None, pathlib.Path | None, list[dict[str, Any]]]:
    env = base_cargo_env(target_dir)
    cp = cargo_prefix(toolchain)
    receipts: list[dict[str, Any]] = []
    img_bin: pathlib.Path | None = None
    bench_bin: pathlib.Path | None = None
    if need_img:
        cmd = [*cp, "build", "--locked", "-p", "libimg-agent", "--bin", "img"]
        log("building img binary")
        t0 = time.monotonic()
        rc, out, err = run_cmd(cmd, root, env=env)
        rec: dict[str, Any] = {"step": "build_img", "command": shlex.join(cmd), "exit_code": rc, "duration_s": round(time.monotonic() - t0, 1)}
        if rc != 0:
            rec["tail"] = sanitize_text(tail_lines(err or out), root, (target_dir,))
        else:
            img_bin = target_dir / "debug" / "img"
        receipts.append(rec)
    if need_bench:
        feat_args = ["--features", "ai"] if bench_ai else ["--no-default-features"]
        cmd = [*cp, "build", "--locked", "-p", "libimg-bench", *feat_args, "--bin", "libimg-bench"]
        log(f"building libimg-bench binary ({' '.join(feat_args)})")
        t0 = time.monotonic()
        rc, out, err = run_cmd(cmd, root, env=env)
        rec = {"step": "build_libimg_bench", "command": shlex.join(cmd), "exit_code": rc, "duration_s": round(time.monotonic() - t0, 1)}
        if rc != 0:
            rec["tail"] = sanitize_text(tail_lines(err or out), root, (target_dir,))
        else:
            bench_bin = target_dir / "debug" / "libimg-bench"
        receipts.append(rec)
    return img_bin, bench_bin, receipts


def _run_in_pty(cmd: list[str], cwd: pathlib.Path, env: dict[str, str], timeout: int = 15) -> tuple[int, str]:
    master_fd, slave_fd = pty.openpty()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=slave_fd,
            stderr=slave_fd,
            close_fds=True,
        )
    finally:
        os.close(slave_fd)
    chunks: list[bytes] = []
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            rd, _, _ = select.select([master_fd], [], [], 0.1)
            if rd:
                try:
                    data = os.read(master_fd, 65536)
                except OSError:
                    break
                if not data:
                    break
                chunks.append(data)
            elif proc.poll() is not None:
                break
        rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        rc = 124
    finally:
        os.close(master_fd)
    return rc, b"".join(chunks).decode("utf-8", errors="replace")


def run_cli_pillar(
    root: pathlib.Path,
    scratch: pathlib.Path,
    target_dir: pathlib.Path,
    toolchain: str,
    *,
    live: bool,
    prebuilt_bench: pathlib.Path | None = None,
) -> tuple[dict[str, Any], pathlib.Path | None]:
    img_spec = parse_clap_source(
        (root / "crates/libimg-agent/src/main.rs").read_text(encoding="utf-8"),
        "Cli",
        "Commands",
    )
    bench_spec = parse_clap_source(
        (root / "crates/libimg-bench/src/main.rs").read_text(encoding="utf-8"),
        "Cli",
        "TopCommand",
    )
    mcp_tools_static = parse_mcp_tools_static(
        (root / "crates/libimg-agent/src/mcp.rs").read_text(encoding="utf-8")
    )

    img_invs: list[dict[str, Any]] = []
    for p in sorted((root / "crates/libimg-agent/tests").glob("*.rs")):
        img_invs.extend(_extract_cli_invocations(p.read_text(encoding="utf-8"), ("run_cli", "run_cli_raw")))
    bench_invs: list[dict[str, Any]] = []
    for p in sorted((root / "crates/libimg-bench/tests").rglob("*.rs")):
        bench_invs.extend(_extract_cli_invocations(p.read_text(encoding="utf-8")))

    img_score = _score_cli_surface(img_spec, img_invs)
    bench_score = _score_cli_surface(bench_spec, bench_invs)

    parity_errors: list[str] = []
    receipts: list[dict[str, Any]] = []
    mcp_schemas: dict[str, list[str]] | None = None
    mcp_tools = mcp_tools_static
    live_smoke: dict[str, Any] | None = None
    bench_bin = prebuilt_bench

    if live:
        img_bin, built_bench, build_recs = build_cli_binaries(
            root, target_dir, toolchain, need_img=True, need_bench=(bench_bin is None), bench_ai=True
        )
        receipts.extend(build_recs)
        if built_bench is not None:
            bench_bin = built_bench
        if img_bin is None or bench_bin is None:
            return (
                {
                    "status": "fail",
                    "mode": "live",
                    "reason": "failed to build img or libimg-bench",
                    "receipts": receipts,
                },
                bench_bin,
            )

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("IMG_") and not k.startswith("LIBIMG_") and k != "NO_COLOR"
        }

        # Live `img --help` tree introspection & parity vs static clap AST.
        rc, out, err = run_cmd([str(img_bin), "--no-color", "--help"], root, env=clean_env, timeout=15)
        if rc != 0:
            parity_errors.append(f"img --help failed (rc={rc}): {tail_lines(err, 3)}")
        else:
            live_cmds = parse_help_subcommands(out, is_img_root=True)
            static_cmds = set(img_spec["subcommands"])
            if live_cmds != static_cmds:
                parity_errors.append(f"img subcommands mismatch: live={sorted(live_cmds)} static={sorted(static_cmds)}")
            live_g = parse_help_flags(out)
            static_g = {f["long"] for f in img_spec["global_flags"] if not f["hidden"]}
            if live_g != static_g:
                parity_errors.append(f"img global flags mismatch: live-static={sorted(live_g - static_g)} static-live={sorted(static_g - live_g)}")
            for cname, info in sorted(img_spec["subcommands"].items()):
                rc_s, out_s, _ = run_cmd([str(img_bin), cname, "--no-color", "--help"], root, env=clean_env, timeout=15)
                if rc_s != 0:
                    parity_errors.append(f"img {cname} --help failed (rc={rc_s})")
                    continue
                live_sf = parse_help_flags(out_s, keep_version=True) - static_g
                static_sf = {f["long"] for f in info["flags"] if not f["hidden"]}
                if live_sf != static_sf:
                    parity_errors.append(
                        f"img {cname} flags mismatch: live-static={sorted(live_sf - static_sf)} static-live={sorted(static_sf - live_sf)}"
                    )
                for al in info["aliases"]:
                    rc_a, _, _ = run_cmd([str(img_bin), al, "--no-color", "--help"], root, env=clean_env, timeout=15)
                    if rc_a != 0:
                        parity_errors.append(f"img alias {al} --help failed (rc={rc_a})")

        # Live `img mcp` tools/list over stdio JSON-RPC 2.0.
        mcp_req = (
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            + "\n"
        ).encode("utf-8")
        rc_m, out_m, err_m = run_cmd([str(img_bin), "mcp"], root, env=clean_env, input_bytes=mcp_req, timeout=15)
        receipts.append({"step": "img_mcp_tools_list", "command": "img mcp < initialize+tools/list", "exit_code": rc_m})
        if rc_m != 0:
            parity_errors.append(f"img mcp tools/list failed (rc={rc_m}): {tail_lines(err_m, 3)}")
        else:
            tools_resp = None
            for ln in out_m.splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if obj.get("id") == 2:
                    tools_resp = obj.get("result", {}).get("tools", [])
            if tools_resp is None:
                parity_errors.append("img mcp did not return id=2 tools/list response")
            else:
                mcp_tools = sorted(t["name"] for t in tools_resp)
                mcp_schemas = {
                    t["name"]: sorted((t.get("inputSchema") or {}).get("properties", {}).keys())
                    for t in tools_resp
                }
                if mcp_tools != mcp_tools_static:
                    parity_errors.append(f"img mcp tools mismatch: live={mcp_tools} static={mcp_tools_static}")

        # Live `libimg-bench --help` tree introspection & parity.
        rc_b, out_b, err_b = run_cmd([str(bench_bin), "--help"], root, env=clean_env, timeout=15)
        if rc_b != 0:
            parity_errors.append(f"libimg-bench --help failed (rc={rc_b}): {tail_lines(err_b, 3)}")
        else:
            live_bc = parse_help_subcommands(out_b, is_img_root=False)
            static_bc = set(bench_spec["subcommands"])
            if live_bc != static_bc:
                parity_errors.append(f"libimg-bench subcommands mismatch: live={sorted(live_bc)} static={sorted(static_bc)}")
            for cname, info in sorted(bench_spec["subcommands"].items()):
                rc_s, out_s, _ = run_cmd([str(bench_bin), cname, "--help"], root, env=clean_env, timeout=15)
                if rc_s != 0:
                    parity_errors.append(f"libimg-bench {cname} --help failed (rc={rc_s})")
                    continue
                live_sf = parse_help_flags(out_s)
                static_sf = {f["long"] for f in info["flags"] if not f["hidden"]}
                if live_sf != static_sf:
                    parity_errors.append(
                        f"libimg-bench {cname} flags mismatch: live-static={sorted(live_sf - static_sf)} static-live={sorted(static_sf - live_sf)}"
                    )

        # Live output-mode smoke on a tiny synthetic 2x2 PPM.
        ppm = scratch / "smoke.ppm"
        ppm.write_bytes(b"P6\n2 2\n255\n" + bytes([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]))
        rc_h, out_h, _ = run_cmd([str(img_bin), "probe", str(ppm)], root, env=clean_env, timeout=15)
        rc_a, out_a, _ = run_cmd([str(img_bin), "--agent", "probe", str(ppm)], root, env=clean_env, timeout=15)
        rc_ae, out_ae, _ = run_cmd([str(img_bin), "probe", str(ppm)], root, env=dict(clean_env, IMG_AGENT="1"), timeout=15)
        rc_j, out_j, _ = run_cmd([str(img_bin), "--json", "probe", str(ppm)], root, env=clean_env, timeout=15)
        rc_nd, out_nd, _ = run_cmd([str(img_bin), "--ndjson", "probe", str(ppm)], root, env=clean_env, timeout=15)
        rc_pty, out_pty = _run_in_pty([str(img_bin), "probe", str(ppm)], root, dict(clean_env, TERM="xterm-256color"))
        def _is_json_text(raw: str) -> bool:
            try:
                json.loads(raw.strip())
                return True
            except json.JSONDecodeError:
                return False

        live_smoke = {
            "human_non_tty_ok": rc_h == 0 and "\x1b[" not in out_h,
            "human_tty_pty_ok": rc_pty == 0 and len(out_pty.strip()) > 0,
            "human_tty_pty_ansi": "\x1b[" in out_pty,
            "agent_flag_ok": rc_a == 0 and "\x1b[" not in out_a and _is_json_text(out_a),
            "agent_env_matches_flag": rc_ae == 0 and out_ae == out_a,
            "json_flag_ok": rc_j == 0 and "\x1b[" not in out_j and _is_json_text(out_j),
            "ndjson_flag_ok": rc_nd == 0 and "\x1b[" not in out_nd and _is_json_text(out_nd),
            "mcp_tools_list_ok": rc_m == 0 and len(mcp_tools) > 0,
        }
        for k, v in live_smoke.items():
            if k != "human_tty_pty_ansi" and not v:
                parity_errors.append(f"live CLI smoke failed: {k}")

    modes_out, env_out, mcp_out = _score_img_modes_and_mcp(root, img_invs, mcp_tools, mcp_schemas)
    res: dict[str, Any] = {
        "status": "fail" if parity_errors else "pass",
        "mode": "live" if live else "static",
        "img": {
            **img_score,
            "output_modes": modes_out,
            "env_vars": env_out,
            "mcp": mcp_out,
        },
        "libimg_bench": bench_score,
        "parity_errors": parity_errors,
        "notes": (
            "Flags are counted per (subcommand, flag) plus global flags (short flags and aliases credited). "
            "Exercised counts scan Command::new/img_cmd/run_cli/run_cli_raw invocations in crate tests "
            "(excluding comments and assertion-only strings)."
        ),
    }
    if live_smoke is not None:
        res["live_smoke"] = live_smoke
    if receipts:
        res["receipts"] = receipts
    return res, bench_bin


# ---------------------------------------------------------------------------
# Pillar 3: UI, Landing Page, /bench/ Dashboard & libimg-wasm CDP coverage
# ---------------------------------------------------------------------------

def extract_pages_heredocs(pages_yml: str) -> dict[str, str]:
    """Extract `cat <<'EOF' > _site/<rel>` heredocs from .github/workflows/pages.yml."""
    lines = pages_yml.splitlines()
    out: dict[str, str] = {}
    i = 0
    while i < len(lines):
        m = re.match(r"^(\s*)cat\s+<<'EOF'\s*>\s*_site/([A-Za-z0-9_./-]+)\s*$", lines[i])
        if not m:
            i += 1
            continue
        indent, rel = m.group(1), m.group(2)
        if ".." in rel.split("/"):
            raise ValueError(f"unsafe heredoc path in pages.yml: {rel}")
        body_lines: list[str] = []
        i += 1
        while i < len(lines) and lines[i] != indent + "EOF":
            ln = lines[i]
            body_lines.append(ln[len(indent) :] if ln.startswith(indent) else ln)
            i += 1
        out[rel] = "\n".join(body_lines) + "\n"
        i += 1
    return out


def parse_wasm_bindgen_surface(root: pathlib.Path) -> list[dict[str, Any]]:
    """Enumerate every #[wasm_bindgen] constructor, method, getter, static fn, and free fn."""
    bindings: list[dict[str, Any]] = []
    for path in sorted((root / "crates/libimg-wasm/src").glob("*.rs")):
        clean = strip_rust_comments(path.read_text(encoding="utf-8"))
        rel = path.relative_to(root).as_posix()
        # 1. #[wasm_bindgen] impl <Type> { ... }
        for m in re.finditer(r"#\[\s*wasm_bindgen(?:\([^)]*\))?\s*\]\s*impl\s+([A-Za-z_]\w*)\s*\{", clean):
            cls = m.group(1)
            end = find_matching(clean, m.end() - 1, "{", "}")
            if end == -1:
                continue
            body = clean[m.end() : end]
            for fm in re.finditer(
                r"((?:#\[[^\]]+\]\s*)*)pub\s+fn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)",
                body,
            ):
                attrs, fname, params = fm.group(1), fm.group(2), fm.group(3).strip()
                if "constructor" in attrs:
                    kind = "constructor"
                elif "getter" in attrs:
                    kind = "getter"
                elif re.match(r"^(?:&\s*(?:mut\s+)?)?self\b", params):
                    kind = "method"
                else:
                    kind = "static"
                bindings.append({"id": f"{cls}.{fname}", "class": cls, "name": fname, "kind": kind, "file": rel})
        # 2. Top-level #[wasm_bindgen] pub fn <name>
        for m in re.finditer(
            r"^#\[\s*wasm_bindgen(?:\([^)]*\))?\s*\]\s*pub\s+fn\s+([A-Za-z_]\w*)\s*\(",
            clean,
            re.M,
        ):
            fname = m.group(1)
            bindings.append({"id": fname, "class": None, "name": fname, "kind": "function", "file": rel})
    return sorted(bindings, key=lambda b: b["id"])


def score_wasm_surface_static(root: pathlib.Path) -> dict[str, Any]:
    bindings = parse_wasm_bindgen_surface(root)
    native_src = "\n".join(
        strip_rust_comments(p.read_text(encoding="utf-8"))
        for p in sorted((root / "crates/libimg-wasm/tests").glob("*.rs"))
    )
    # Extract inline JS <script> blocks in wasm_runner.rs and any browser test files.
    browser_js_chunks: list[str] = []
    wr = root / "crates/libimg-bench/src/wasm_runner.rs"
    if wr.is_file():
        for sm in re.finditer(r"<script[^>]*>(.*?)</script>", wr.read_text(encoding="utf-8"), re.S):
            if "libimg_wasm.js" in sm.group(1):
                browser_js_chunks.append(sm.group(1))
    for p in sorted((root / "crates/libimg-wasm/tests").rglob("*")):
        if p.suffix in (".js", ".mjs", ".html"):
            browser_js_chunks.append(p.read_text(encoding="utf-8"))
    browser_js = "\n".join(browser_js_chunks)

    # Track variable -> class bindings in browser JS (e.g. `const engine = new mod.WasmEngine(...)`,
    # `const probe = engine.probe_bytes(...)`, `lastDecoded = engine.decode_to_rgba8(...)`).
    var_types: dict[str, str] = {}
    for vm in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*new\s+(?:mod\.)?(Wasm[A-Za-z0-9_]+)\s*\(", browser_js):
        var_types[vm.group(1)] = vm.group(2)
    ret_map = {
        "probe_bytes": "WasmProbeReport",
        "decode_to_rgba8": "WasmDecodedRgba8",
        "develop_dng_to_rgba8": "WasmDecodedRgba8",
        "develop_camera_raw_to_rgba8": "WasmDecodedRgba8",
        "decode_frames": "WasmImageSequence",
        "frame": "WasmImageFrame",
        "strict": "WasmResourceBudget",
        "from_json": "WasmResourceBudget",
    }
    for vm in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*[A-Za-z_]\w*\.([a-z_]\w*)\s*\(", browser_js):
        if vm.group(2) in ret_map:
            var_types[vm.group(1)] = ret_map[vm.group(2)]

    native_direct: list[str] = []
    native_or_raw: list[str] = []
    browser_hit: list[str] = []
    raw_aliases = {
        "from_json": ("from_json_str",),
        "to_json": ("to_json_string",),
    }

    for b in bindings:
        bid, cls, name, kind = b["id"], b["class"], b["name"], b["kind"]
        if cls is None:
            nd = bool(re.search(rf"\b{re.escape(name)}\s*\(", native_src))
            nr = nd or bool(re.search(rf"\b{re.escape(name)}_raw\s*\(", native_src))
            # Avoid matching `engine.probe_bytes(` as free fn `probe_bytes(`.
            bh = bool(re.search(rf"(?:^|[^.])\b{re.escape(name)}\s*\(|\bmod\.{re.escape(name)}\s*\(", browser_js))
        elif kind == "constructor":
            nd = bool(re.search(rf"\b{re.escape(cls)}::new\s*\(", native_src))
            nr = nd or bool(re.search(rf"\b{re.escape(cls)}::(?:new_raw|with_budget)\s*\(", native_src))
            bh = bool(re.search(rf"\bnew\s+(?:mod\.)?{re.escape(cls)}\s*\(", browser_js))
        elif kind == "static":
            nd = bool(re.search(rf"\b{re.escape(cls)}::{re.escape(name)}\s*\(", native_src))
            alts = (f"{name}_raw", *raw_aliases.get(name, ()))
            nr = nd or any(re.search(rf"\b{re.escape(cls)}::{re.escape(a)}\s*\(", native_src) for a in alts)
            bh = bool(re.search(rf"\b{re.escape(cls)}\.{re.escape(name)}\s*\(", browser_js))
        else:
            nd = bool(re.search(rf"\.{re.escape(name)}\s*\(", native_src))
            alts = (f"{name}_raw", *raw_aliases.get(name, ()))
            nr = nd or any(re.search(rf"\.{re.escape(a)}\s*\(", native_src) for a in alts)
            typed_vars = [v for v, t in var_types.items() if t == cls]
            bh = any(re.search(rf"\b{re.escape(v)}\.{re.escape(name)}\b", browser_js) for v in typed_vars)
        if nd:
            native_direct.append(bid)
        if nr:
            native_or_raw.append(bid)
        if bh:
            browser_hit.append(bid)

    return {
        "total_bindings": len(bindings),
        "classes": sorted({b["class"] for b in bindings if b["class"]}),
        "bindings": bindings,
        "repo_native_direct": metric_obj(len(native_direct), len(bindings)),
        "repo_native_or_raw": metric_obj(len(native_or_raw), len(bindings)),
        "repo_browser_tested": metric_obj(len(browser_hit), len(bindings)),
        "repo_browser_exercised": sorted(browser_hit),
        "unexercised_in_native_or_raw": sorted(b["id"] for b in bindings if b["id"] not in native_or_raw),
        "unexercised_in_browser": sorted(b["id"] for b in bindings if b["id"] not in browser_hit),
    }


def inspect_ui_manifest(root: pathlib.Path) -> dict[str, Any]:
    dash_dir = root / "crates/libimg-bench/assets/dashboard"
    index_html = (dash_dir / "index.html").read_text(encoding="utf-8")
    app_js = (dash_dir / "app.js").read_text(encoding="utf-8")
    pages_yml = (root / ".github/workflows/pages.yml").read_text(encoding="utf-8")
    heredocs = extract_pages_heredocs(pages_yml)
    required_heredocs = ("index.html", "landing.css", "landing.js", "api/index.html", "api/redirect.js")
    missing_heredocs = [h for h in required_heredocs if h not in heredocs]

    nav_routes = re.findall(r'data-route="([^"]+)"', index_html)
    app_routes = sorted(set(re.findall(r'route\.name\s*===\s*"([a-z]+)"', app_js)))
    has_theme_toggle = 'id="theme-toggle"' in index_html
    expected_app_routes = sorted((*PRIMARY_DASHBOARD_ROUTES, *DETAIL_DASHBOARD_ROUTES))
    errors: list[str] = []
    if missing_heredocs:
        errors.append(f"pages.yml missing heredocs: {missing_heredocs}")
    if sorted(nav_routes) != sorted(PRIMARY_DASHBOARD_ROUTES):
        errors.append(f"dashboard nav routes mismatch: {nav_routes} vs {list(PRIMARY_DASHBOARD_ROUTES)}")
    if app_routes != expected_app_routes:
        errors.append(f"dashboard app.js routes mismatch: {app_routes} vs {expected_app_routes}")
    if not has_theme_toggle:
        errors.append("dashboard index.html missing #theme-toggle")

    wasm_info = score_wasm_surface_static(root)
    wasm_compact = {k: v for k, v in wasm_info.items() if k != "bindings"}
    return {
        "status": "fail" if errors else "pass",
        "mode": "static",
        "manifest": {
            "primary_routes": nav_routes,
            "detail_routes": list(DETAIL_DASHBOARD_ROUTES),
            "app_routes": app_routes,
            "pages_assets": sorted(heredocs.keys()),
            "has_theme_toggle": has_theme_toggle,
            "themes": list(UI_THEMES),
            "viewports": [v["name"] for v in UI_VIEWPORTS],
            "app_js_lines": len(app_js.splitlines()),
            "styles_css_lines": len((dash_dir / "styles.css").read_text(encoding="utf-8").splitlines()),
        },
        "wasm_bindings": wasm_compact,
        "errors": errors,
    }


class V8CoverageAccumulator:
    """Merges multiple CDP Profiler.takePreciseCoverage snapshots per script."""

    def __init__(self) -> None:
        self.lengths: dict[str, int] = {}
        self.covered_mask: dict[str, bytearray] = {}
        self.functions: dict[str, dict[tuple[str, int, int], int]] = {}
        self.blocks: dict[str, dict[tuple[int, int], int]] = {}

    def register_source(self, rel: str, source_text: str) -> None:
        length = len(source_text.encode("utf-16-le")) // 2
        self.lengths[rel] = length
        self.covered_mask.setdefault(rel, bytearray(length))
        self.functions.setdefault(rel, {})
        self.blocks.setdefault(rel, {})

    def add_snapshot(self, rel: str, script_cov: dict[str, Any]) -> None:
        fns = script_cov.get("functions") or []
        max_end = self.lengths.get(rel, 0)
        all_ranges: list[tuple[int, int, int]] = []
        for fn in fns:
            for r in fn.get("ranges") or []:
                s = int(r["startOffset"])
                e = int(r["endOffset"])
                c = int(r["count"])
                if e > max_end:
                    max_end = e
                all_ranges.append((s, e, c))
        if max_end == 0:
            return
        if rel not in self.covered_mask or len(self.covered_mask[rel]) < max_end:
            prev = self.covered_mask.get(rel, bytearray())
            self.covered_mask[rel] = prev + bytearray(max_end - len(prev))
            self.lengths[rel] = max_end
        self.functions.setdefault(rel, {})
        self.blocks.setdefault(rel, {})

        # V8 ranges are nested; apply outermost first so innermost overrides.
        snap = bytearray(max_end)
        for s, e, c in sorted(all_ranges, key=lambda t: (-(t[1] - t[0]), t[0])):
            s = max(0, min(s, max_end))
            e = max(s, min(e, max_end))
            if e > s:
                snap[s:e] = (b"\x01" if c > 0 else b"\x00") * (e - s)

        merged = self.covered_mask[rel]
        if any(snap):
            m_int = int.from_bytes(merged, "little") | int.from_bytes(snap, "little")
            self.covered_mask[rel] = bytearray(m_int.to_bytes(max_end, "little"))

        fn_map = self.functions[rel]
        blk_map = self.blocks[rel]
        for fn in fns:
            ranges = fn.get("ranges") or []
            if not ranges:
                continue
            r0 = ranges[0]
            s0, e0, c0 = int(r0["startOffset"]), int(r0["endOffset"]), int(r0["count"])
            fname = fn.get("functionName") or ""
            # Exclude the implicit top-level anonymous script wrapper.
            if not (fname == "" and s0 == 0 and e0 >= max_end - 1):
                key = (fname, s0, e0)
                fn_map[key] = max(fn_map.get(key, 0), c0)
            for r in ranges:
                bk = (int(r["startOffset"]), int(r["endOffset"]))
                blk_map[bk] = max(blk_map.get(bk, 0), int(r["count"]))

    def summarize(self, rel: str) -> dict[str, Any]:
        mask = self.covered_mask.get(rel, bytearray())
        fn_map = self.functions.get(rel, {})
        blk_map = self.blocks.get(rel, {})
        cov_bytes = mask.count(1)
        cov_fns = sum(1 for c in fn_map.values() if c > 0)
        # V8 elides a child range in a snapshot when its count equals its
        # enclosing range's count, so a sub-range emitted with count=0 in a
        # partial snapshot (e.g. an isolated error-path page) is still covered
        # when every UTF-16 code unit of [s, e) was executed in the merged mask.
        cov_blks = sum(
            1
            for (s, e), c in blk_map.items()
            if c > 0 or (0 <= s < e <= len(mask) and 0 not in mask[s:e])
        )
        uncov_named = sorted({name for (name, _, _), c in fn_map.items() if c == 0 and name})
        return {
            "bytes": metric_obj(cov_bytes, len(mask)),
            "blocks": metric_obj(cov_blks, len(blk_map)),
            "functions": metric_obj(cov_fns, len(fn_map)),
            "uncovered_named_functions": uncov_named,
        }


class CdpPipeClient:
    """Zero-dependency Chrome DevTools Protocol client over --remote-debugging-pipe (fd 3/4)."""

    def __init__(self, chrome_bin: str, user_data_dir: pathlib.Path, stderr_path: pathlib.Path) -> None:
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        self._stderr_fh = stderr_path.open("wb")
        self._stderr_path = stderr_path

        def _setup_fds() -> None:
            ri, wo = r_in, w_out
            if wo == 3:
                wo = os.dup(wo)
            os.dup2(ri, 3)
            os.dup2(wo, 4)
            os.set_inheritable(3, True)
            os.set_inheritable(4, True)
            for fd in (ri, wo, r_in, w_out):
                if fd not in (3, 4):
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        # Resolve the underlying Chrome binary when given the /usr/bin/google-chrome
        # wrapper script so bash process substitutions do not hold extra pipe fds.
        resolved_chrome = pathlib.Path(chrome_bin).resolve()
        sibling_chrome = resolved_chrome.parent / "chrome"
        exec_chrome = (
            str(sibling_chrome)
            if resolved_chrome.name == "google-chrome" and sibling_chrome.is_file() and os.access(sibling_chrome, os.X_OK)
            else chrome_bin
        )

        try:
            self.proc = subprocess.Popen(
                [
                    exec_chrome,
                    "--headless=new",
                    "--no-sandbox",
                    "--disable-gpu",
                    "--disable-dev-shm-usage",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-networking",
                    "--disable-extensions",
                    "--remote-debugging-pipe",
                    f"--user-data-dir={user_data_dir}",
                    "about:blank",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_fh,
                pass_fds=tuple(sorted({3, 4, r_in, w_out})),
                preexec_fn=_setup_fds,
            )
        except BaseException:
            os.close(w_in)
            os.close(r_out)
            self._stderr_fh.close()
            raise
        finally:
            os.close(r_in)
            os.close(w_out)

        self._w_fd = w_in
        self._r_fd = r_out
        self._buf = bytearray()
        self._next_id = 1
        self.events: list[dict[str, Any]] = []

    def _write_all(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            written = os.write(self._w_fd, view)
            view = view[written:]

    def _read_msg(self, timeout: float) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        while True:
            idx = self._buf.find(b"\x00")
            if idx != -1:
                raw = bytes(self._buf[:idx])
                del self._buf[: idx + 1]
                return json.loads(raw.decode("utf-8", errors="replace"))
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None
            rd, _, _ = select.select([self._r_fd], [], [], min(rem, 0.25))
            if rd:
                chunk = os.read(self._r_fd, 262144)
                if not chunk:
                    raise RuntimeError(
                        f"Chrome CDP pipe closed unexpectedly: {tail_lines(self._stderr_path.read_text(errors='replace'), 10)}"
                    )
                self._buf.extend(chunk)
            elif self.proc.poll() is not None:
                raise RuntimeError(
                    f"Chrome exited (rc={self.proc.returncode}): {tail_lines(self._stderr_path.read_text(errors='replace'), 10)}"
                )

    def pump_events(self, duration: float = 0.05) -> None:
        deadline = time.monotonic() + duration
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            msg = self._read_msg(rem)
            if msg is None:
                break
            if "method" in msg:
                self.events.append(msg)

    def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        cid = self._next_id
        self._next_id += 1
        req: dict[str, Any] = {"id": cid, "method": method}
        if params:
            req["params"] = params
        if session_id:
            req["sessionId"] = session_id
        self._write_all(json.dumps(req).encode("utf-8") + b"\x00")
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"CDP call timed out: {method}")
            msg = self._read_msg(rem)
            if msg is None:
                raise TimeoutError(f"CDP call timed out: {method}")
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result") or {}
            if "method" in msg:
                self.events.append(msg)

    def eval_js(self, session_id: str, expr: str, *, await_promise: bool = True, timeout: float = 30.0) -> Any:
        res = self.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": await_promise},
            session_id=session_id,
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            det = res["exceptionDetails"]
            desc = (det.get("exception") or {}).get("description") or det.get("text") or str(det)
            raise RuntimeError(f"CDP Runtime.evaluate exception: {desc}")
        return (res.get("result") or {}).get("value")

    def close(self) -> None:
        try:
            self.call("Browser.close", timeout=3.0)
        except Exception:
            pass
        for fd in (self._w_fd, self._r_fd):
            try:
                os.close(fd)
            except OSError:
                pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._stderr_fh.close()


class _RecordingHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".wasm": "application/wasm",
        ".svg": "image/svg+xml",
    }

    def __init__(self, *args: Any, http_errors: list[dict[str, Any]], **kwargs: Any) -> None:
        self._http_errors = http_errors
        super().__init__(*args, **kwargs)

    def send_response(self, code: int, message: str | None = None) -> None:
        if code >= 400:
            self._http_errors.append({"status": int(code), "path": self.path})
        super().send_response(code, message)

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def copyfile(self, source: Any, outputfile: Any) -> None:
        try:
            super().copyfile(source, outputfile)
        except (BrokenPipeError, ConnectionResetError):
            pass


class _QuietHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def _write_wasm_smoke_assets(root: pathlib.Path, wasm_dir: pathlib.Path, bindings: list[dict[str, Any]]) -> None:
    expected_json = json.dumps(
        [{"id": b["id"], "class": b["class"], "name": b["name"], "kind": b["kind"]} for b in bindings]
    )
    shutil.copyfile(
        root / "crates/libimg-wasm/tests/browser_bindings.mjs",
        wasm_dir / "browser_bindings.mjs",
    )
    fix_dir = wasm_dir / "fixtures"
    fix_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        root / "fuzz/corpus/fuzz_dng_parse/dng_uncomp_le.bin",
        fix_dir / "dng_uncomp_le.bin",
    )
    shutil.copyfile(
        root / "fuzz/corpus/fuzz_decode/raw_nef_packed12_be.bin",
        fix_dir / "raw_nef_packed12_be.bin",
    )
    shutil.copyfile(
        root / "configs/cameras/dng_generic_bayer.toml",
        fix_dir / "dng_generic_bayer.toml",
    )
    (wasm_dir / "smoke.html").write_text(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\" />"
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; img-src 'self' data:; connect-src 'self'; object-src 'none'\" />"
        f"{INLINE_FAVICON}<title>libimg-wasm smoke</title>"
        "<script type=\"module\" src=\"./smoke.js\"></script></head>"
        "<body><pre id=\"status\">running</pre></body></html>\n",
        encoding="utf-8",
    )
    (wasm_dir / "smoke.js").write_text(
        f"const EXPECTED = {expected_json};\n"
        """
import * as mod from "./libimg_wasm.js";
import { runBrowserBindingsSuite } from "./browser_bindings.mjs";

async function fetchBytes(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`fetch ${url}: ${resp.status}`);
  return new Uint8Array(await resp.arrayBuffer());
}

async function main() {
  const wasmBytes = await fetchBytes("./libimg_wasm_bg.wasm");
  await mod.default({ module_or_path: wasmBytes });
  const [dngBytes, rawBytes, profileResp] = await Promise.all([
    fetchBytes("./fixtures/dng_uncomp_le.bin"),
    fetchBytes("./fixtures/raw_nef_packed12_be.bin"),
    fetch("./fixtures/dng_generic_bayer.toml"),
  ]);
  if (!profileResp.ok) throw new Error(`fetch profile: ${profileResp.status}`);
  const profileToml = await profileResp.text();

  window.__WASM_SMOKE__ = runBrowserBindingsSuite({
    mod,
    dngBytes,
    rawBytes,
    profileToml,
    expected: EXPECTED,
  });
  document.getElementById("status").textContent = "ok";
}

main().catch((err) => {
  window.__WASM_SMOKE__ = { ok: false, error: String(err) };
  document.getElementById("status").textContent = "error: " + String(err);
});
""",
        encoding="utf-8",
    )


_CRAWL_ROUTE_JS = r"""
(async (routeKey) => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const waitReady = async (limitMs = 15000) => {
    const t0 = performance.now();
    while (performance.now() - t0 < limitMs) {
      const busy = document.querySelector('#view-root [aria-busy="true"]');
      const pill = document.getElementById('status-pill');
      if (!busy && (!pill || pill.textContent.trim() !== 'Loading')) {
        await sleep(0);
        return true;
      }
      await sleep(25);
    }
    return false;
  };
  const isVisible = (el) => {
    if (!el || el.hidden) return false;
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden') return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const keyOf = (el, idx) => {
    const tag = el.tagName.toLowerCase();
    const id = el.id || '';
    const ds = el.getAttribute('data-sort') || el.getAttribute('data-tab') || el.getAttribute('data-route') || '';
    const al = (el.getAttribute('aria-label') || el.getAttribute('name') || '').slice(0, 40);
    const txt = tag === 'button' || tag === 'summary' ? (el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 32) : '';
    return `${routeKey}|${tag}|${id || ds || al || txt || idx}`;
  };

  await waitReady();
  const baseHash = window.location.hash;
  const stats = {
    selects: { d: new Set(), e: new Set() },
    inputs: { d: new Set(), e: new Set() },
    toggles: { d: new Set(), e: new Set() },
    sort_buttons: { d: new Set(), e: new Set() },
    buttons: { d: new Set(), e: new Set() },
    details: { d: new Set(), e: new Set() },
    charts: { d: new Set(), e: new Set() },
  };
  const detailLinks = { trial: null, run: null, library: null };
  const collectLinks = () => {
    for (const a of document.querySelectorAll('#view-root a[href^="#/"]')) {
      const h = a.getAttribute('href') || '';
      if (!detailLinks.trial && h.startsWith('#/trial/')) detailLinks.trial = h;
      if (!detailLinks.run && h.startsWith('#/run/')) detailLinks.run = h;
      if (!detailLinks.library && h.startsWith('#/library/')) detailLinks.library = h;
    }
  };
  collectLinks();

  // 1. Open <details>/<summary> first so nested controls/charts are visible.
  const summaries = Array.from(document.querySelectorAll('#view-root summary')).filter(isVisible);
  for (let i = 0; i < summaries.length; i++) {
    const s = summaries[i];
    const k = keyOf(s, i);
    stats.details.d.add(k);
    s.click();
    await sleep(10);
    stats.details.e.add(k);
  }

  // 2. Exercise <select> elements (up to 2 alternate options, 1 on tables >= 500 rows, then restore).
  const selCount = document.querySelectorAll('#view-root select').length;
  for (let i = 0; i < selCount; i++) {
    const sels = document.querySelectorAll('#view-root select');
    const sel = sels[i];
    if (!sel || !isVisible(sel) || sel.disabled) continue;
    const k = keyOf(sel, i);
    stats.selects.d.add(k);
    const orig = sel.value;
    const opts = Array.from(sel.options).filter((o) => !o.disabled).map((o) => o.value);
    const alts = opts.filter((v) => v !== orig);
    const heavyTable = document.querySelectorAll('#view-root tbody tr').length >= 500;
    const picks = [];
    if (alts.length >= 1) picks.push(alts[0]);
    if (!heavyTable && alts.length >= 2) picks.push(alts[alts.length - 1]);
    for (const val of [...new Set(picks)]) {
      const cur = document.querySelectorAll('#view-root select')[i];
      if (!cur || cur.disabled) break;
      cur.value = val;
      cur.dispatchEvent(new Event('change', { bubbles: true }));
      await waitReady();
      collectLinks();
    }
    const back = document.querySelectorAll('#view-root select')[i];
    if (back && !back.disabled && back.value !== orig) {
      back.value = orig;
      back.dispatchEvent(new Event('change', { bubbles: true }));
      await waitReady();
    }
    if (window.location.hash.split('?')[0] !== baseHash.split('?')[0]) {
      window.location.hash = baseHash;
      await waitReady();
    }
    stats.selects.e.add(k);
  }

  // 3. Exercise <input> elements (checkbox/radio/text/search/number/range).
  const inpCount = document.querySelectorAll('#view-root input').length;
  for (let i = 0; i < inpCount; i++) {
    const inp = document.querySelectorAll('#view-root input')[i];
    if (!inp || !isVisible(inp) || inp.disabled) continue;
    const t = (inp.type || 'text').toLowerCase();
    const bucket = (t === 'checkbox' || t === 'radio') ? stats.toggles : stats.inputs;
    const k = keyOf(inp, i);
    bucket.d.add(k);
    if (t === 'checkbox') {
      inp.click();
      await waitReady();
      const back = document.querySelectorAll('#view-root input')[i];
      if (back) { back.click(); await waitReady(); }
    } else if (t === 'radio') {
      inp.click();
      await waitReady();
    } else if (t === 'number' || t === 'range') {
      const orig = inp.value;
      const num = Number(orig || inp.min || 0);
      const next = inp.max !== '' ? Math.min(Number(inp.max), num + 1) : num + 1;
      inp.value = String(next);
      inp.dispatchEvent(new Event('input', { bubbles: true }));
      inp.dispatchEvent(new Event('change', { bubbles: true }));
      await waitReady();
      const back = document.querySelectorAll('#view-root input')[i];
      if (back) {
        back.value = orig;
        back.dispatchEvent(new Event('input', { bubbles: true }));
        back.dispatchEvent(new Event('change', { bubbles: true }));
        await waitReady();
      }
    } else {
      const orig = inp.value;
      for (const probe of ['png', '__no_match_xyz__']) {
        const cur = document.querySelectorAll('#view-root input')[i];
        if (!cur) break;
        cur.value = probe;
        cur.dispatchEvent(new Event('input', { bubbles: true }));
        cur.dispatchEvent(new Event('change', { bubbles: true }));
        await waitReady();
      }
      const back = document.querySelectorAll('#view-root input')[i];
      if (back) {
        back.value = orig;
        back.dispatchEvent(new Event('input', { bubbles: true }));
        back.dispatchEvent(new Event('change', { bubbles: true }));
        await waitReady();
      }
    }
    bucket.e.add(k);
  }

  // 4. Exercise <button> elements (sort buttons twice for asc/desc; tabs/toggles/buttons once).
  const btnSnapshot = Array.from(document.querySelectorAll('#view-root button, #view-root [role="tab"]'))
    .map((el, idx) => ({
      idx,
      vis: isVisible(el) && !el.disabled,
      isSort: el.classList.contains('th-sort-btn') || el.hasAttribute('data-sort'),
      isToggle: el.hasAttribute('aria-pressed') || el.getAttribute('role') === 'switch',
      dataSort: el.getAttribute('data-sort'),
      key: keyOf(el, idx),
    }))
    .filter((x) => x.vis);

  for (const item of btnSnapshot) {
    const bucket = item.isSort ? stats.sort_buttons : (item.isToggle ? stats.toggles : stats.buttons);
    bucket.d.add(item.key);
  }
  const MAX_BUTTONS = 60;
  let clicked = 0;
  for (const item of btnSnapshot) {
    if (clicked >= MAX_BUTTONS && !item.isSort) continue;
    const bucket = item.isSort ? stats.sort_buttons : (item.isToggle ? stats.toggles : stats.buttons);
    const findBtn = () => {
      if (item.dataSort) {
        const bySort = document.querySelector(`#view-root button[data-sort="${CSS.escape(item.dataSort)}"]`);
        if (bySort) return bySort;
      }
      return document.querySelectorAll('#view-root button, #view-root [role="tab"]')[item.idx] || null;
    };
    const btn = findBtn();
    if (!btn || btn.disabled) continue;
    btn.click();
    await waitReady();
    if (item.isSort) {
      const btn2 = findBtn();
      if (btn2 && !btn2.disabled) {
        btn2.click();
        await waitReady();
      }
    }
    collectLinks();
    if (window.location.hash.split('?')[0] !== baseHash.split('?')[0]) {
      window.location.hash = baseHash;
      await waitReady();
    }
    bucket.e.add(item.key);
    clicked++;
  }

  // 4b. If the view renders expandable table rows (tr[role="button"]), toggle via click & keyboard (Enter/Space/Escape).
  const firstRow = document.querySelector('#view-root tr[role="button"]');
  if (firstRow && isVisible(firstRow)) {
    const rk = `${routeKey}|tr-expand|first`;
    stats.toggles.d.add(rk);
    firstRow.click();
    await waitReady();
    const rowAgain = document.querySelector('#view-root tr[role="button"]');
    if (rowAgain) {
      rowAgain.click();
      await waitReady();
    }
    for (const key of ['Enter', ' ', 'Escape']) {
      const rKey = document.querySelector('#view-root tr[role="button"]');
      if (rKey) {
        rKey.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
        await waitReady();
      }
    }
    stats.toggles.e.add(rk);
  }

  // 5. Inspect SVG/canvas charts and hover interactive data markers (prioritizing .svg-clickable) for tooltips.
  const charts = Array.from(document.querySelectorAll('#view-root svg, #view-root canvas'));
  for (let i = 0; i < charts.length; i++) {
    const ch = charts[i];
    const k = `${routeKey}|${ch.tagName.toLowerCase()}|${ch.getAttribute('aria-label') || ch.className?.baseVal || i}`;
    stats.charts.d.add(k);
    const rect = ch.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      if (ch.tagName.toLowerCase() === 'svg') {
        const marks = Array.from(new Set([
          ...ch.querySelectorAll('.svg-clickable, .pareto-marker, .pareto-label, circle, polygon'),
          ...ch.querySelectorAll('rect, path, text'),
        ])).slice(0, 80);
        for (const mk of marks) {
          const mr = mk.getBoundingClientRect();
          const opts = { bubbles: true, clientX: mr.left + mr.width / 2, clientY: mr.top + mr.height / 2 };
          mk.dispatchEvent(new MouseEvent('mouseenter', opts));
          mk.dispatchEvent(new MouseEvent('mousemove', opts));
          mk.dispatchEvent(new MouseEvent('mouseleave', opts));
        }
      }
      stats.charts.e.add(k);
    }
  }
  // 5b. Exercise click-to-navigate on the first clickable SVG marker (after inspecting all charts), then restore route.
  const clickableMark = document.querySelector('#view-root svg circle.svg-clickable, #view-root svg .svg-clickable');
  if (clickableMark) {
    clickableMark.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
    await sleep(20);
    if (window.location.hash !== baseHash) {
      window.location.hash = baseHash;
      await waitReady();
    }
  }

  const errBanner = document.getElementById('error-banner');
  const errText = (errBanner && !errBanner.hidden) ? errBanner.textContent.trim() : '';
  const out = {};
  for (const [k, v] of Object.entries(stats)) {
    out[k] = { discovered: Array.from(v.d), exercised: Array.from(v.e) };
  }
  return {
    stats: out,
    detailLinks,
    errorBanner: errText,
    overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
    textLen: (document.getElementById('view-root')?.textContent || '').trim().length,
  };
})
"""


def _synthetic_legacy_dashboard_payload(with_sota: bool) -> dict[str, Any]:
    """Minimal synthetic legacy inline `data.json` exercising fallback, edge, and empty branches."""
    reg = [
        {"trial_id": "t_bad", "valid_for_ranking": False, "src_mp_s": 0, "git_sha": "aaa", "trial_date_utc": "2026-01-01"},
        {"trial_id": "t_lib", "valid_for_ranking": True, "src_mp_s": 100.0, "median_ns": 1000, "git_sha": "aaa1111", "trial_date_utc": "2026-01-01T00:00:00Z", "run_id": "r1", "binary_id": "b1", "library_name": "libimg"},
        {"trial_id": "t_lib", "valid_for_ranking": True, "src_mp_s": 120.0, "median_ns": 800, "git_sha": "bbb2222", "trial_date_utc": "2026-01-02T00:00:00Z", "run_id": "r1", "binary_id": "b1", "library_name": "libimg"},
        {"trial_id": "t_ref", "valid_for_ranking": True, "src_mp_s": 80.0, "median_ns": 1200, "git_sha": "aaa1111", "trial_date_utc": "2026-01-01T00:00:00Z", "run_id": "r1", "binary_id": "b2", "library_name": "ref"},
        {"trial_id": "t_ref", "valid_for_ranking": True, "src_mp_s": 85.0, "median_ns": 1150, "git_sha": "bbb2222", "trial_date_utc": "2026-01-02T00:00:00Z", "run_id": "r1", "binary_id": "b2", "library_name": "ref"},
        {"trial_id": "t_ref2", "valid_for_ranking": True, "src_mp_s": 90.0, "median_ns": 1100, "git_sha": "aaa1111", "trial_date_utc": "2026-01-01T00:00:00Z", "run_id": "r1", "binary_id": "b2", "library_name": "ref"},
        {"trial_id": "t_ref2", "valid_for_ranking": True, "src_mp_s": 90.0, "median_ns": 1100, "git_sha": "bbb2222", "trial_date_utc": "2026-01-02T00:00:00Z", "run_id": "r1", "binary_id": "b2", "library_name": "ref"},
    ]
    if not with_sota:
        return {"schema_version": "legacy", "regression_series": reg}

    sota: list[dict[str, Any]] = []
    # 12 tightly clustered Pareto points at identical coordinates to exercise label repulsion.
    for i in range(12):
        sota.append({
            "sota_id": f"cs_cluster_{i}", "run_id": "r1", "git_sha": "bbb2222",
            "category": "color_science", "workload_id": "demosaic_bayer_512",
            "input_id": "synth_bayer_512", "engine_id": f"libimg-c{i}" if i % 2 == 0 else f"other-c{i}",
            "engine_label": f"SynthClusterEngineLongLabel-{i:02d}", "is_libimg": i % 2 == 0,
            "threads": 1, "median_ns": 1_000_000 + i * 10, "src_mp_s": 2_500_000.0 + i * 100.0,
            "psnr_db": 40.0 + (i % 3) * 0.001, "parity_status": "verified" if i == 0 else ("within_tol" if i == 1 else "custom_state"),
        })
    # Color-science matchup pairing branches (cc24_dcp, highlight_recovery, xtrans 1T fallback, generic fallback).
    for sid, wl, inp, eid, is_lib, thr, med, ps in [
        ("m1", "cc24_dcp", "cc24", "libimg-dcp-amaze", True, 1, 500_000, "verified"),
        ("m2", "cc24_dcp", "cc24", "rawtherapee-dcp", False, 1, 400_000, "verified"),
        ("m3", "highlight_recovery", "synth_hl_warm_128", "libimg-hl-guided", True, 1, 500_000, "within_tol"),
        ("m4", "highlight_recovery", "synth_hl_warm_128", "darktable-hl", False, 1, 500_000, "within_tol"),
        ("m5", "demosaic_xtrans_516", "xt", "libimg-xtrans-mk", True, 1, 500_000, "verified"),
        ("m6", "demosaic_xtrans_516", "xt", "rawtherapee-xtrans", False, 4, 800_000, "verified"),
        ("m7", "other_cs", "oc", "libimg-generic", True, 1, 500_000, "verified"),
        ("m8", "other_cs", "oc", "darktable-generic", False, 1, 600_000, "verified"),
    ]:
        sota.append({
            "sota_id": sid, "run_id": "r1", "git_sha": "bbb2222", "category": "color_science",
            "workload_id": wl, "input_id": inp, "engine_id": eid, "engine_label": eid,
            "is_libimg": is_lib, "threads": thr, "median_ns": med, "src_mp_s": 10.0,
            "parity_status": ps,
        })
    # wgpu_tiled with vram_cap_bytes (under & over cap) + unified memory + Apple GPU.
    for sid, pk, cap, um, umb, apple in [
        ("wg1", 64 * 1024 * 1024, 128 * 1024 * 1024, True, 16 * 1024**3, True),
        ("wg2", 160 * 1024 * 1024, 128 * 1024 * 1024, True, 0, False),
        ("wg3", 32 * 1024 * 1024, 0, False, 0, False),
    ]:
        sota.append({
            "sota_id": sid, "run_id": "r1", "git_sha": "bbb2222", "category": "wgpu_tiled",
            "workload_id": "tiled_very_long_workload_identifier_for_truncation_check",
            "input_id": "gfx_50s", "engine_id": "libimg-wgpu", "engine_label": "libimg-wgpu",
            "is_libimg": True, "threads": 1, "width": 8256, "height": 6192,
            "median_ns": 2_000_000, "src_mp_s": 25.0, "peak_vram_bytes": pk, "vram_cap_bytes": cap,
            "memory_architecture": "unified" if um else "discrete",
            "unified_memory": um, "unified_memory_bytes": umb, "is_apple_gpu": apple,
            "max_seam_diff": 0.0001, "parity_status": "verified",
        })
    # Single JXL row + single AI row to exercise non-empty fallback subtitles.
    sota.append({
        "sota_id": "jxl1", "run_id": "r1", "git_sha": "bbb2222", "category": "jxl",
        "workload_id": "jxl_dec", "input_id": "j1", "engine_id": "libimg-jxl",
        "engine_label": "libimg-jxl", "is_libimg": True, "threads": 1,
        "median_ns": 1_000_000, "src_mp_s": 12.0, "parity_status": "verified",
    })
    sota.append({
        "sota_id": "ai1", "run_id": "r1", "git_sha": "bbb2222", "category": "ai",
        "workload_id": "ai_solo", "input_id": "a1", "engine_id": "libimg-ai",
        "engine_label": "libimg-ai", "is_libimg": True, "threads": 1,
        "median_ns": 500_000, "src_mp_s": 1.0, "parity_status": "verified",
    })
    return {
        "schema_version": "legacy",
        "generated_at_utc": "2026-01-02T00:00:00.123Z",
        "db_path": "data/benchmarks.sqlite",
        "runs": [{"run_id": "r1", "suite_id": "s1", "corpus_slice": "synthetic", "git_sha": "bbb2222", "host_env_sha256": "h1", "started_at_utc": "2026-01-02T00:00:00Z"}],
        "host_envs": [{
            "host_env_sha256": "h1", "os_kernel": "Linux", "cpu_model": "Synth",
            "physical_cores": 8, "logical_cores": 8, "ram_bytes": 16 * 1024**3,
            "cpu_features": [f"f{i}" for i in range(10)],
            "target_capabilities": {"memory_architecture": "uma", "unified_memory": True, "is_apple_gpu": True},
            "stream_triad_gb_s": 120.5, "governor": "performance", "allocator": "system",
        }],
        "binaries": [
            {"binary_id": "b1", "binary_sha256": "bs1", "library_name": "libimg", "version": "0.1.0", "tier": "safe"},
            {"binary_id": "b2", "binary_sha256": "bs2", "library_name": "ref", "version": "1.0.0", "tier": "baseline"},
        ],
        "inputs": [{"input_id": "very_long_synthetic_input_identifier_exceeding_label_cap_jpg", "format_family": "jpeg", "size_class": "S2", "corpus_slice": "synthetic"}],
        "tests": [{"test_id": "ts1", "operation": {"kind": "custom_op"}, "transport_profile": "T_range_http", "threads": 1}],
        "trials": [
            {
                "trial_id": "t1", "run_id": "r1", "test_id": "ts1", "binary_id": "b1", "binary_sha256": "bs1",
                "input_id": "very_long_synthetic_input_identifier_exceeding_label_cap_jpg",
                "format_family": "jpeg", "size_class": "S2", "corpus_slice": "synthetic",
                "transport_profile": "T_range_http", "threads": 1,
                "valid_for_ranking": False, "invalid_reason": "synthetic warmup outlier",
                "timing": {"median_ns": 1000, "samples_ns": []},
                "throughput": {"src_mp_s": 2_500_000.0},
                "memory": {"vm_hwm_bytes": 1024 * 1024},
                "energy": {"total_energy_uj": 4200, "edp_j_s": 0.0012},
                "fidelity": {"passed": True},
                "pitfall_guards_passed": ["g1"],
            },
            {
                "trial_id": "t2", "run_id": "r1", "test_id": "ts1", "binary_id": "b2", "binary_sha256": "bs2",
                "input_id": "very_long_synthetic_input_identifier_exceeding_label_cap_jpg",
                "format_family": "jpeg", "size_class": "S2", "corpus_slice": "synthetic",
                "transport_profile": "T_range_http", "threads": 1,
                "valid_for_ranking": True,
                "timing": {"median_ns": 1000, "samples_ns": [1000, 1000, 1000]},
                "throughput": {"src_mp_s": 2_500_000.0},
                "memory": {"vm_hwm_bytes": 1024 * 1024},
                "fidelity": {"passed": True},
            },
        ],
        "leaderboard": [
            {"trial_id": "t1", "binary_id": "b1", "input_id": "j1", "format_family": "jpeg", "size_class": "S2", "corpus_slice": "synthetic", "transport_profile": "T_mem", "src_mp_s": 200.0},
            {"trial_id": "t2", "binary_id": "b2", "input_id": "j2", "format_family": "jpeg", "size_class": "S1", "corpus_slice": "synthetic", "transport_profile": "T_mem", "src_mp_s": 100.0},
            {"trial_id": "t3", "binary_id": "b1", "input_id": "uialpha_1", "format_family": "png", "size_class": "S1", "corpus_slice": "synthetic", "transport_profile": "T_range_http", "src_mp_s": 50.0},
            {"trial_id": "t4", "binary_id": "b2", "input_id": "p2", "format_family": "png", "size_class": "S1", "corpus_slice": "synthetic", "transport_profile": "T_range_http", "src_mp_s": 30.0},
        ],
        "regression_series": reg,
        "safety_rows": [
            {"binary_id": "b1", "input_id": "b1_png_deflate", "bomb_class": "b1_png_deflate", "corpus_slice": "adversarial", "crash_or_ub": True, "leaked_bytes": 0, "budget_honored": True, "fidelity_passed": False},
            {"binary_id": "b1", "input_id": "b2_extreme_aspect_overflow", "bomb_class": "b2_extreme_aspect_overflow", "corpus_slice": "adversarial", "crash_or_ub": False, "leaked_bytes": 64, "budget_honored": True, "fidelity_passed": False},
            {"binary_id": "b1", "input_id": "b3_jpeg_scan_bomb", "bomb_class": "b3_jpeg_scan_bomb", "corpus_slice": "adversarial", "crash_or_ub": False, "leaked_bytes": 0, "budget_honored": False, "fidelity_passed": False},
            {"binary_id": "b1", "input_id": "b99_custom", "bomb_class": "b99_custom", "corpus_slice": "adversarial", "crash_or_ub": False, "leaked_bytes": 0, "budget_honored": True, "fidelity_passed": True},
        ],
        "hypothesis_gates": [
            {"gate_id": "H1", "verdict": "FAIL", "summary": "synth fail"},
            {"gate_id": "H2", "verdict": "WARN", "summary": "synth warn"},
        ],
        "sota_results": sota,
    }


def _run_isolated_ui_edge_probes(
    cdp: CdpPipeClient,
    base_url: str,
    snapshot_v8: Any,
) -> dict[str, Any]:
    """Exercise redirect V8 capture, error/retry, empty-state, and data.json fallback
    branches inside a fresh, isolated CDP BrowserContext after the clean 0-error pass."""
    ctx_id = cdp.call("Target.createBrowserContext")["browserContextId"]
    tid: str | None = None
    sid = ""
    exceptions: list[str] = []
    checks: dict[str, bool] = {}

    def _fulfill_json(req_id: str, code: int, body_text: str) -> None:
        cdp.call(
            "Fetch.fulfillRequest",
            {
                "requestId": req_id,
                "responseCode": code,
                "responseHeaders": [
                    {"name": "Content-Type", "value": "application/json; charset=utf-8"},
                    {"name": "Cache-Control", "value": "no-store"},
                ],
                "body": base64.b64encode(body_text.encode("utf-8")).decode("ascii"),
            },
            session_id=sid,
        )

    def _drain(handler: Any = None) -> list[dict[str, Any]]:
        paused: list[dict[str, Any]] = []
        pending = cdp.events[:]
        cdp.events.clear()
        for ev in pending:
            if ev.get("sessionId") != sid:
                continue
            method = ev.get("method")
            params = ev.get("params") or {}
            if method == "Runtime.exceptionThrown":
                det = params.get("exceptionDetails") or {}
                desc = (det.get("exception") or {}).get("description") or det.get("text") or "exception"
                exceptions.append(str(desc)[:300])
            elif method == "Fetch.requestPaused":
                if handler is not None:
                    handler(params)
                else:
                    paused.append(params)
        return paused

    def _wait_with_fetch(predicate: str, handler: Any, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            _drain(handler)
            try:
                if cdp.eval_js(sid, predicate, await_promise=False, timeout=5.0):
                    _drain(handler)
                    return
            except (RuntimeError, TimeoutError):
                pass
            cdp.pump_events(0.03)
        raise TimeoutError(f"isolated UI probe timed out waiting for: {predicate}")

    def _capture_redirect(src_path: str, pause_pattern: str) -> bool:
        cdp.call("Page.navigate", {"url": "about:blank"}, session_id=sid)
        cdp.call("Fetch.enable", {"patterns": [{"urlPattern": pause_pattern, "resourceType": "Document"}]}, session_id=sid)
        cdp.call("Page.navigate", {"url": f"{base_url}{src_path}"}, session_id=sid)
        held: list[str] = []
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not held:
            cdp.pump_events(0.03)
            for p in _drain():
                held.append(p["requestId"])
        # Fulfill intercepted redirect navigations with 204 No Content so Chrome
        # cancels the pending navigation without unloading the source document,
        # keeping the renderer unblocked and its V8 execution context intact.
        for rid in held:
            try:
                cdp.call("Fetch.fulfillRequest", {"requestId": rid, "responseCode": 204}, session_id=sid)
            except RuntimeError:
                pass
        cdp.pump_events(0.05)
        for p in _drain():
            held.append(p["requestId"])
            try:
                cdp.call("Fetch.fulfillRequest", {"requestId": p["requestId"], "responseCode": 204}, session_id=sid)
            except RuntimeError:
                pass
        snapshot_v8(sid)
        cdp.call("Fetch.disable", session_id=sid)
        return bool(held)

    try:
        tid = cdp.call("Target.createTarget", {"url": "about:blank", "browserContextId": ctx_id})["targetId"]
        sid = cdp.call("Target.attachToTarget", {"targetId": tid, "flatten": True})["sessionId"]
        for domain in ("Page", "Runtime", "Profiler"):
            cdp.call(f"{domain}.enable", session_id=sid)
        cdp.call("Profiler.startPreciseCoverage", {"callCount": True, "detailed": True}, session_id=sid)

        # 1. Capture api/redirect.js (with & without hash) and landing.js (hash redirect) via Fetch.enable pause.
        log("ui: isolated context — capturing Fetch-paused redirects & error/retry/fallback branches")
        checks["redirect_api_hash"] = _capture_redirect("/api/#top", f"{base_url}/api/libimg/*")
        checks["redirect_api_empty"] = _capture_redirect("/api/", f"{base_url}/api/libimg/*")
        checks["redirect_landing_hash"] = _capture_redirect("/#/overview", f"{base_url}/bench/*")

        # 2. Seed saved localStorage theme and test sota-meta.json 500 + data.json invalid-root + empty + legacy fallbacks.
        cdp.call("Fetch.enable", {"patterns": [{"urlPattern": f"{base_url}/bench/*.json"}]}, session_id=sid)

        def _nav_bench(url_suffix: str, handler: Any, ready_pred: str) -> None:
            cdp.call("Page.navigate", {"url": "about:blank"}, session_id=sid)
            _drain(handler)
            cdp.call("Page.navigate", {"url": f"{base_url}/bench/{url_suffix}"}, session_id=sid)
            _wait_with_fetch(ready_pred, handler)

        # 2a. HTTP 500 on sota-meta.json -> Error pill + visible #error-banner.
        def _h_500(p: dict[str, Any]) -> None:
            _fulfill_json(p["requestId"], 500, "{}")

        _nav_bench("", _h_500, "document.getElementById('status-pill')?.textContent?.trim() === 'Error'")
        checks["meta_500_error_banner"] = bool(cdp.eval_js(sid, "!document.getElementById('error-banner')?.hidden"))
        cdp.eval_js(sid, "window.localStorage.setItem('libimg_dash_theme', 'dark')")
        snapshot_v8(sid)

        # 2b. 404 sota-meta.json -> data.json fallback with invalid JSON root (`null`).
        def _h_null(p: dict[str, Any]) -> None:
            url = p["request"]["url"]
            if url.endswith("/sota-meta.json"):
                _fulfill_json(p["requestId"], 404, "{}")
            else:
                _fulfill_json(p["requestId"], 200, "null")

        _nav_bench("", _h_null, "document.getElementById('status-pill')?.textContent?.trim() === 'Error'")
        checks["data_json_null_rejected"] = bool(
            cdp.eval_js(sid, "document.getElementById('error-banner')?.textContent?.includes('JSON object')")
        )
        snapshot_v8(sid)

        # 2c. 404 sota-meta.json -> data.json fallback with empty `{}` (all empty-state & not-found branches).
        def _make_data_handler(payload_json: str) -> Any:
            def _h(p: dict[str, Any]) -> None:
                url = p["request"]["url"]
                if url.endswith("/sota-meta.json"):
                    _fulfill_json(p["requestId"], 404, "{}")
                elif url.endswith("/data.json"):
                    _fulfill_json(p["requestId"], 200, payload_json)
                else:
                    cdp.call("Fetch.continueRequest", {"requestId": p["requestId"]}, session_id=sid)
            return _h

        h_empty = _make_data_handler("{}")
        _nav_bench("", h_empty, "document.getElementById('status-pill')?.textContent?.trim() === 'Ready'")
        for h in [
            *(f"#/{r}" for r in PRIMARY_DASHBOARD_ROUTES),
            "#/",
            "#/trial/%E0%A4%A",
            "#/trial/missing-trial",
            "#/run/missing-run",
            "#/library/missing-lib",
        ]:
            cdp.eval_js(sid, f"window.location.hash = {json.dumps(h)}")
            cdp.pump_events(0.03)
            _drain(h_empty)
        checks["data_json_empty_fallback"] = True
        snapshot_v8(sid)

        # 2d. Legacy data.json with regression_series only (no sota_results) -> L664 + L5022.
        h_reg = _make_data_handler(json.dumps(_synthetic_legacy_dashboard_payload(False)))
        _nav_bench("#/overview", h_reg, "document.getElementById('status-pill')?.textContent?.trim() === 'Ready'")
        cdp.pump_events(0.05)
        snapshot_v8(sid)

        # 2e. Legacy data.json with inline sota_results, overlapping Pareto points, VRAM caps, trials, safety outcomes.
        h_leg = _make_data_handler(json.dumps(_synthetic_legacy_dashboard_payload(True)))
        _nav_bench("#/overview", h_leg, "document.getElementById('status-pill')?.textContent?.trim() === 'Ready'")
        for h in [
            "#/color", "#/leaderboard", "#/wasm", "#/cut", "#/compare", "#/safety",
            "#/run/r1", "#/trial/t1?run=r1", "#/trial/t2", "#/library/b1",
        ]:
            cdp.eval_js(sid, f"window.location.hash = {json.dumps(h)}")
            cdp.pump_events(0.03)
            _drain(h_leg)
        checks["data_json_legacy_inline"] = True
        snapshot_v8(sid)

        # 2f. Real sota-meta.json with injected trials.json (500 -> null -> OK) and sota-run (500 -> {} -> OK) Retry flows.
        trials_hits = 0
        sota_hits = 0
        sota_phase = 0  # 0 -> HTTP 500, 1 -> invalid {}, 2 -> pass-through (safe under parallel shard fetches)

        def _h_retry(p: dict[str, Any]) -> None:
            nonlocal trials_hits, sota_hits
            url = p["request"]["url"]
            if url.endswith("/trials.json"):
                trials_hits += 1
                if trials_hits == 1:
                    _fulfill_json(p["requestId"], 500, "{}")
                    return
                if trials_hits == 2:
                    _fulfill_json(p["requestId"], 200, "null")
                    return
            elif "/sota-run-" in url or "/sota-runs/" in url:
                sota_hits += 1
                if sota_phase == 0:
                    _fulfill_json(p["requestId"], 500, "{}")
                    return
                if sota_phase == 1:
                    _fulfill_json(p["requestId"], 200, "{}")
                    return
            cdp.call("Fetch.continueRequest", {"requestId": p["requestId"]}, session_id=sid)

        _nav_bench("#/cut", _h_retry, "document.getElementById('view-root')?.textContent?.includes('Failed to load historical trials')")
        cdp.eval_js(sid, "document.querySelector('#view-root button.btn-primary')?.click()")
        _wait_with_fetch("document.getElementById('view-root')?.textContent?.includes('JSON object')", _h_retry)
        cdp.eval_js(sid, "document.querySelector('#view-root button.btn-primary')?.click()")
        _wait_with_fetch("Boolean(document.querySelector('#view-root select'))", _h_retry)
        checks["trials_error_retry"] = trials_hits >= 3

        # Exercise sota-run error + Retry on #/leaderboard (either triggered directly
        # when #/leaderboard fetches a non-inline run shard, or after switching runs).
        cdp.eval_js(sid, "window.location.hash = '#/leaderboard'")
        _wait_with_fetch(
            "Boolean(document.querySelector('#view-root select')) || "
            "Boolean(document.getElementById('view-root')?.textContent?.includes('Failed to load SOTA run telemetry'))",
            _h_retry,
        )
        triggered = bool(
            cdp.eval_js(
                sid,
                "Boolean(document.getElementById('view-root')?.textContent?.includes('Failed to load SOTA run telemetry'))",
                await_promise=False,
            )
        )
        if not triggered:
            triggered = bool(
                cdp.eval_js(
                    sid,
                    """(() => {
                      const sels = Array.from(document.querySelectorAll('#view-root select'));
                      for (const s of sels) {
                        const alt = Array.from(s.options).find(o => o.value && o.value !== s.value && o.value.startsWith('run-'));
                        if (alt) { s.value = alt.value; s.dispatchEvent(new Event('change', { bubbles: true })); return true; }
                      }
                      return false;
                    })()""",
                )
            )
        if triggered:
            _wait_with_fetch("document.getElementById('view-root')?.textContent?.includes('Failed to load SOTA run telemetry')", _h_retry)
            sota_phase = 1
            cdp.eval_js(sid, "document.querySelector('#view-root button.btn-primary')?.click()")
            _wait_with_fetch("document.getElementById('view-root')?.textContent?.includes('sota_results array')", _h_retry)
            sota_phase = 2
            cdp.eval_js(sid, "document.querySelector('#view-root button.btn-primary')?.click()")
            _wait_with_fetch("Boolean(document.querySelector('#view-root table'))", _h_retry)
        checks["sota_run_error_retry"] = bool(triggered and sota_hits >= 3)

        snapshot_v8(sid)
        cdp.call("Fetch.disable", session_id=sid)
        cdp.call("Profiler.stopPreciseCoverage", session_id=sid)
        _drain()
    finally:
        if tid is not None:
            try:
                cdp.call("Target.closeTarget", {"targetId": tid})
            except Exception:
                pass
        try:
            cdp.call("Target.disposeBrowserContext", {"browserContextId": ctx_id})
        except Exception:
            pass
    return {"checks": checks, "exceptions": exceptions}


def run_ui_pillar(
    root: pathlib.Path,
    scratch: pathlib.Path,
    target_dir: pathlib.Path,
    toolchain: str,
    tools: dict[str, Any],
    *,
    prebuilt_bench: pathlib.Path | None = None,
) -> dict[str, Any]:
    manifest_res = inspect_ui_manifest(root)
    if manifest_res["status"] != "pass":
        return {**manifest_res, "mode": "live"}

    chrome_bin = find_chrome()
    if not chrome_bin:
        return {
            **manifest_res,
            "status": "skip",
            "mode": "live",
            "reason": "missing headless Chrome/Chromium (set CHROME_BIN or install google-chrome)",
        }

    t0 = time.monotonic()
    receipts: list[dict[str, Any]] = []
    bench_bin = prebuilt_bench
    if bench_bin is None:
        _, bench_bin, brecs = build_cli_binaries(
            root, target_dir, toolchain, need_img=False, need_bench=True, bench_ai=False
        )
        receipts.extend(brecs)
        if bench_bin is None:
            return {
                "status": "fail",
                "mode": "live",
                "reason": "failed to build libimg-bench for dashboard export",
                "receipts": receipts,
            }

    site_dir = scratch / "_site"
    bench_dir = site_dir / "bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    db_path = root / "data" / "benchmarks.sqlite"
    exp_cmd = [str(bench_bin), "dashboard", "--db", str(db_path), "--out", str(bench_dir)]
    log("ui: exporting /bench/ dashboard bundle from data/benchmarks.sqlite")
    rc, out, err = run_cmd(exp_cmd, root, timeout=180)
    receipts.append(
        {
            "step": "export_dashboard",
            "command": "libimg-bench dashboard --db data/benchmarks.sqlite --out <scratch>/_site/bench",
            "exit_code": rc,
        }
    )
    if rc != 0:
        return {
            "status": "fail",
            "mode": "live",
            "reason": f"dashboard export failed (rc={rc})",
            "receipts": receipts,
            "stderr_tail": sanitize_text(tail_lines(err or out), root, (scratch, target_dir)),
        }

    # Extract landing page and /api/ redirect assets directly from pages.yml.
    heredocs = extract_pages_heredocs((root / ".github/workflows/pages.yml").read_text(encoding="utf-8"))
    for rel, content in heredocs.items():
        dest = site_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    api_stub = site_dir / "api" / "libimg" / "index.html"
    api_stub.parent.mkdir(parents=True, exist_ok=True)
    api_stub.write_text(
        f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\" />{INLINE_FAVICON}"
        "<title>libimg API (redirect target stub)</title></head><body><h1>libimg</h1></body></html>\n",
        encoding="utf-8",
    )

    # Optionally build libimg-wasm (full_raw_hdr) + wasm-bindgen --target web for live Chrome verification.
    wasm_full = score_wasm_surface_static(root)
    wasm_built = False
    wasm_skip_reason: str | None = None
    if tools["wasm_bindgen"] and "wasm32-unknown-unknown" in tools["installed_targets"]:
        wb_build_cmd = [
            *cargo_prefix(toolchain),
            "build",
            "--locked",
            "-p",
            "libimg-wasm",
            "--target",
            "wasm32-unknown-unknown",
            "--no-default-features",
            "--features",
            "full_raw_hdr",
        ]
        log("ui: building libimg-wasm (full_raw_hdr) for live browser binding check")
        wt0 = time.monotonic()
        rc_w, out_w, err_w = run_cmd(wb_build_cmd, root, env=base_cargo_env(target_dir), timeout=600)
        receipts.append(
            {"step": "build_libimg_wasm", "command": shlex.join(wb_build_cmd), "exit_code": rc_w, "duration_s": round(time.monotonic() - wt0, 1)}
        )
        if rc_w == 0:
            wasm_dir = site_dir / "wasm"
            wasm_dir.mkdir(parents=True, exist_ok=True)
            raw_wasm = target_dir / "wasm32-unknown-unknown" / "debug" / "libimg_wasm.wasm"
            wb_cmd = ["wasm-bindgen", str(raw_wasm), "--out-dir", str(wasm_dir), "--target", "web"]
            rc_wb, out_wb, err_wb = run_cmd(wb_cmd, root, timeout=120)
            receipts.append(
                {
                    "step": "wasm_bindgen",
                    "command": "wasm-bindgen <target>/libimg_wasm.wasm --out-dir <scratch>/_site/wasm --target web",
                    "exit_code": rc_wb,
                }
            )
            if rc_wb == 0:
                _write_wasm_smoke_assets(root, wasm_dir, wasm_full["bindings"])
                wasm_built = True
            else:
                wasm_skip_reason = f"wasm-bindgen failed (rc={rc_wb}): {sanitize_text(tail_lines(err_wb or out_wb, 5), root, (scratch, target_dir))}"
        else:
            wasm_skip_reason = f"libimg-wasm build failed (rc={rc_w}): {sanitize_text(tail_lines(err_w or out_w, 5), root, (scratch, target_dir))}"
    else:
        wasm_skip_reason = "wasm-bindgen or wasm32-unknown-unknown target not installed"

    # Register JS sources for V8 precise coverage.
    v8 = V8CoverageAccumulator()
    site_js_files = ["bench/app.js", "landing.js", "api/redirect.js"]
    for rel in site_js_files:
        v8.register_source(rel, (site_dir / rel).read_text(encoding="utf-8"))
    if wasm_built:
        v8.register_source("wasm/libimg_wasm.js", (site_dir / "wasm" / "libimg_wasm.js").read_text(encoding="utf-8"))

    # Launch Chrome BEFORE starting the HTTP server thread (safe fork with preexec_fn).
    profile_dir = scratch / "chrome-profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    chrome_stderr = scratch / "chrome.stderr"
    cdp = CdpPipeClient(chrome_bin, profile_dir, chrome_stderr)

    http_errors: list[dict[str, Any]] = []
    handler = functools.partial(_RecordingHandler, directory=str(site_dir), http_errors=http_errors)
    server = _QuietHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    console_errors: list[str] = []
    page_exceptions: list[str] = []
    log_errors: list[str] = []
    net_errors: list[dict[str, Any]] = []
    banner_errors: list[str] = []
    overflows: list[dict[str, Any]] = []

    dom_disc: dict[str, set[str]] = {
        k: set() for k in ("selects", "inputs", "toggles", "sort_buttons", "buttons", "details", "charts")
    }
    dom_exec: dict[str, set[str]] = {k: set() for k in dom_disc}
    routes_expected = ["/", "/#/overview->redirect", "/api/->redirect", *PRIMARY_DASHBOARD_ROUTES, *DETAIL_DASHBOARD_ROUTES, "unknown_fallback"]
    routes_visited: set[str] = set()
    nav_tabs_visited: set[str] = set()
    themes_visited: set[str] = set()
    viewports_visited: set[str] = set()
    landing_checks: dict[str, Any] = {}
    wasm_live: dict[str, Any] | None = None

    def _collect_events() -> None:
        while cdp.events:
            ev = cdp.events.pop(0)
            method = ev.get("method")
            params = ev.get("params") or {}
            if method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                parts = [str(a.get("description") or a.get("value") or a.get("type")) for a in params.get("args") or []]
                console_errors.append(" ".join(parts)[:300])
            elif method == "Runtime.exceptionThrown":
                det = params.get("exceptionDetails") or {}
                desc = (det.get("exception") or {}).get("description") or det.get("text") or "exception"
                page_exceptions.append(str(desc)[:300])
            elif method == "Log.entryAdded":
                ent = params.get("entry") or {}
                if ent.get("level") == "error":
                    log_errors.append(f"{ent.get('source')}: {ent.get('text')}"[:300])
            elif method == "Network.responseReceived":
                resp = params.get("response") or {}
                st = int(resp.get("status", 0))
                if st >= 400:
                    url = str(resp.get("url", "")).replace(base_url, "")
                    net_errors.append({"status": st, "url": url})
            elif method == "Network.loadingFailed":
                if not params.get("canceled", False):
                    net_errors.append({"status": 0, "error": str(params.get("errorText", "failed"))})

    def _snapshot_v8(sid: str) -> None:
        res = cdp.call("Profiler.takePreciseCoverage", session_id=sid, timeout=30.0)
        for sc in res.get("result") or []:
            url = sc.get("url") or ""
            if not url.startswith(base_url + "/"):
                continue
            rel = urllib.parse.urlparse(url).path.lstrip("/")
            if rel in v8.lengths:
                v8.add_snapshot(rel, sc)

    def _wait_js(sid: str, predicate: str, timeout: float = 30.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rem = max(1.0, deadline - time.monotonic())
            try:
                if cdp.eval_js(sid, predicate, await_promise=False, timeout=min(15.0, rem)):
                    return
            except (RuntimeError, TimeoutError):
                pass
            cdp.pump_events(0.05)
        raise TimeoutError(f"timed out waiting for JS predicate: {predicate}")

    def _set_viewport(sid: str, vp: dict[str, Any]) -> None:
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": vp["width"],
                "height": vp["height"],
                "deviceScaleFactor": 1,
                "mobile": vp["mobile"],
            },
            session_id=sid,
        )

    try:
        target_id = cdp.call("Target.createTarget", {"url": "about:blank"})["targetId"]
        sid = cdp.call("Target.attachToTarget", {"targetId": target_id, "flatten": True})["sessionId"]
        for domain in ("Page", "Runtime", "Log", "Network", "Profiler"):
            cdp.call(f"{domain}.enable", session_id=sid)
        cdp.call("Profiler.startPreciseCoverage", {"callCount": True, "detailed": True}, session_id=sid)

        # 1. Landing page `/` across both viewports and emulated color schemes.
        log("ui: crawling landing page / and /api/ redirect")
        _set_viewport(sid, UI_VIEWPORTS[0])
        cdp.call("Page.navigate", {"url": f"{base_url}/"}, session_id=sid)
        _wait_js(sid, "document.readyState === 'complete' && Boolean(document.querySelector('h1'))")
        routes_visited.add("/")
        landing_info = cdp.eval_js(
            sid,
            """(() => {
              const cards = Array.from(document.querySelectorAll('a.card'));
              for (const c of cards) { c.focus(); }
              const links = Array.from(document.querySelectorAll('a[href]')).map(a => a.getAttribute('href'));
              return { h1: document.querySelector('h1')?.textContent?.trim(), cards: cards.length, links };
            })()""",
        )
        landing_checks = {"h1": landing_info["h1"], "cards": landing_info["cards"], "links": landing_info["links"]}
        for vp in UI_VIEWPORTS:
            _set_viewport(sid, vp)
            for scheme in UI_THEMES:
                cdp.call(
                    "Emulation.setEmulatedMedia",
                    {"features": [{"name": "prefers-color-scheme", "value": scheme}]},
                    session_id=sid,
                )
                ov = cdp.eval_js(sid, "Math.max(0, document.documentElement.scrollWidth - window.innerWidth)")
                if ov > 0:
                    overflows.append({"route": "/", "viewport": vp["name"], "theme": scheme, "overflow_px": ov})
        _snapshot_v8(sid)

        # 2. `/api/` redirect -> `/api/libimg/`
        cdp.call("Page.navigate", {"url": f"{base_url}/api/#top"}, session_id=sid)
        _wait_js(sid, "window.location.pathname.endsWith('/api/libimg/') && document.readyState === 'complete'")
        routes_visited.add("/api/->redirect")
        _snapshot_v8(sid)

        # 3. Landing hash redirect `/#/overview` -> `/bench/#/overview`
        _set_viewport(sid, UI_VIEWPORTS[0])
        cdp.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": "light"}]}, session_id=sid)
        cdp.call("Page.navigate", {"url": f"{base_url}/#/overview"}, session_id=sid)
        _wait_js(
            sid,
            "window.location.pathname.endsWith('/bench/') && document.readyState === 'complete' "
            "&& document.getElementById('status-pill')?.textContent?.trim() !== 'Loading' "
            "&& !document.querySelector('#view-root [aria-busy=\"true\"]')",
            timeout=30.0,
        )
        routes_visited.add("/#/overview->redirect")
        _snapshot_v8(sid)

        # 4. System color-scheme listener (before explicit toggle) + real #theme-toggle button click.
        for scheme in ("dark", "light"):
            cdp.call(
                "Emulation.setEmulatedMedia",
                {"features": [{"name": "prefers-color-scheme", "value": scheme}]},
                session_id=sid,
            )
            cdp.pump_events(0.02)
        dom_disc["toggles"].add("header|button|theme-toggle")
        t_before = cdp.eval_js(sid, "document.documentElement.getAttribute('data-theme')")
        if t_before in UI_THEMES:
            themes_visited.add(t_before)
        cdp.eval_js(sid, "document.getElementById('theme-toggle').click()")
        t_after = cdp.eval_js(sid, "document.documentElement.getAttribute('data-theme')")
        if t_after in UI_THEMES and t_after != t_before:
            themes_visited.add(t_after)
            dom_exec["toggles"].add("header|button|theme-toggle")
        cdp.eval_js(sid, "document.getElementById('theme-toggle').click()")

        # 5. Crawl all 7 primary /bench/ routes at 1440x900 via real nav-link clicks.
        discovered_details: dict[str, str | None] = {"trial": None, "run": None, "library": None}
        for rname in PRIMARY_DASHBOARD_ROUTES:
            log(f"ui: crawling /bench/#/{rname} (1440x900)")
            clicked = cdp.eval_js(
                sid,
                f"(() => {{ const a = document.querySelector('a.nav-link[data-route=\"{rname}\"]'); if (!a) return false; a.click(); return true; }})()",
            )
            if not clicked:
                continue
            nav_tabs_visited.add(rname)
            _wait_js(
                sid,
                f"window.location.hash.startsWith('#/{rname}') && !document.querySelector('#view-root [aria-busy=\"true\"]')",
                timeout=30.0,
            )
            res = cdp.eval_js(sid, f"({_CRAWL_ROUTE_JS})({json.dumps(rname)})", timeout=180.0)
            routes_visited.add(rname)
            for cat, sv in res["stats"].items():
                dom_disc[cat].update(sv["discovered"])
                dom_exec[cat].update(sv["exercised"])
            for dk, dv in res["detailLinks"].items():
                if dv and not discovered_details[dk]:
                    discovered_details[dk] = dv
            if res["errorBanner"]:
                banner_errors.append(f"{rname}: {res['errorBanner']}")
            if res["overflowPx"] > 0:
                overflows.append({"route": f"/bench/#/{rname}", "viewport": "1440x900", "theme": "light", "overflow_px": res["overflowPx"]})
            _collect_events()
        viewports_visited.add("1440x900")

        # 6. Visit discovered detail routes (trial, run, library) + unknown fallback.
        for dk in DETAIL_DASHBOARD_ROUTES:
            href = discovered_details.get(dk)
            if not href:
                continue
            log(f"ui: crawling detail route /bench/{href}")
            cdp.eval_js(sid, f"window.location.hash = {json.dumps(href)}")
            _wait_js(sid, "!document.querySelector('#view-root [aria-busy=\"true\"]')", timeout=30.0)
            res = cdp.eval_js(sid, f"({_CRAWL_ROUTE_JS})({json.dumps(dk)})", timeout=45.0)
            routes_visited.add(dk)
            for cat, sv in res["stats"].items():
                dom_disc[cat].update(sv["discovered"])
                dom_exec[cat].update(sv["exercised"])
            if res["errorBanner"]:
                banner_errors.append(f"{dk}: {res['errorBanner']}")
            _collect_events()

        cdp.eval_js(sid, "window.location.hash = '#/nonexistent-route-check'")
        _wait_js(sid, "document.getElementById('view-root')?.textContent?.includes('Unknown route')", timeout=15.0)
        routes_visited.add("unknown_fallback")

        # 7. Mobile viewport (390x844) + dark theme sweep across all 7 primary routes.
        log("ui: sweeping /bench/ primary routes at 390x844 (dark theme)")
        _set_viewport(sid, UI_VIEWPORTS[1])
        cdp.eval_js(
            sid,
            "if (document.documentElement.getAttribute('data-theme') !== 'dark') document.getElementById('theme-toggle').click();",
        )
        for rname in PRIMARY_DASHBOARD_ROUTES:
            cdp.eval_js(sid, f"document.querySelector('a.nav-link[data-route=\"{rname}\"]')?.click()")
            _wait_js(
                sid,
                f"window.location.hash.startsWith('#/{rname}') && !document.querySelector('#view-root [aria-busy=\"true\"]')",
                timeout=30.0,
            )
            ov = cdp.eval_js(sid, "Math.max(0, document.documentElement.scrollWidth - window.innerWidth)")
            if ov > 0:
                overflows.append({"route": f"/bench/#/{rname}", "viewport": "390x844", "theme": "dark", "overflow_px": ov})
        viewports_visited.add("390x844")
        _snapshot_v8(sid)
        _collect_events()

        # 8. Live libimg-wasm browser binding verification & V8 glue coverage.
        if wasm_built:
            log("ui: running libimg-wasm live browser binding smoke")
            _set_viewport(sid, UI_VIEWPORTS[0])
            cdp.call("Page.navigate", {"url": f"{base_url}/wasm/smoke.html"}, session_id=sid)
            _wait_js(sid, "Boolean(window.__WASM_SMOKE__)", timeout=30.0)
            wasm_live = cdp.eval_js(sid, "window.__WASM_SMOKE__")
            _snapshot_v8(sid)
            _collect_events()

        cdp.pump_events(0.1)
        _collect_events()
        clean_http_errors = list(http_errors)
        cdp.call("Profiler.stopPreciseCoverage", session_id=sid)
        cdp.call("Target.closeTarget", {"targetId": target_id})

        # 9. Isolated second BrowserContext for Fetch.enable-paused redirects & mocked error/retry/fallback states.
        # Runs strictly after the clean 0-error pass above is finalized and closed.
        isolated_probes = _run_isolated_ui_edge_probes(cdp, base_url, _snapshot_v8)
    finally:
        cdp.close()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=3.0)

    scripts_cov = {rel: v8.summarize(rel) for rel in site_js_files}
    site_total = {
        k: metric_obj(
            sum(scripts_cov[r][k]["covered"] for r in site_js_files),
            sum(scripts_cov[r][k]["total"] for r in site_js_files),
        )
        for k in ("bytes", "blocks", "functions")
    }
    if wasm_built:
        scripts_cov["wasm/libimg_wasm.js"] = v8.summarize("wasm/libimg_wasm.js")

    dom_cats: dict[str, Any] = {
        "routes": metric_obj(len(routes_visited), len(routes_expected)),
        "nav_tabs": metric_obj(len(nav_tabs_visited), len(PRIMARY_DASHBOARD_ROUTES)),
        "themes": metric_obj(len(themes_visited), len(UI_THEMES)),
        "viewports": metric_obj(len(viewports_visited), len(UI_VIEWPORTS)),
    }
    for cat in ("selects", "inputs", "toggles", "sort_buttons", "buttons", "details", "charts"):
        dom_cats[cat] = metric_obj(len(dom_exec[cat]), len(dom_disc[cat]))
    dom_total = metric_obj(
        sum(v["covered"] for v in dom_cats.values()),
        sum(v["total"] for v in dom_cats.values()),
    )

    wasm_out = {k: v for k, v in wasm_full.items() if k != "bindings"}
    if wasm_live is not None:
        if wasm_live.get("ok"):
            expected_ids = {b["id"] for b in wasm_full["bindings"]}
            present_ids = set(wasm_live["present"]) & expected_ids
            exercised_ids = set(wasm_live["exercised"]) & expected_ids
            wasm_out["live_browser"] = {
                "ok": True,
                "profile": wasm_live["profile"],
                "codec_count": wasm_live["codec_count"],
                "exports_present": metric_obj(len(present_ids), wasm_full["total_bindings"]),
                "missing_exports": sorted(expected_ids - present_ids),
                "smoke_exercised": metric_obj(len(exercised_ids), wasm_full["total_bindings"]),
                "smoke_unexercised": sorted(expected_ids - exercised_ids),
            }
        else:
            wasm_out["live_browser"] = {"ok": False, "error": wasm_live.get("error")}
    else:
        wasm_out["live_browser"] = {"ok": None, "skipped": wasm_skip_reason}

    wasm_failed = (
        (wasm_live is not None and (not wasm_live.get("ok") or bool(wasm_live.get("missing"))))
        or (wasm_skip_reason is not None and "failed" in wasm_skip_reason)
    )
    isolated_exceptions = isolated_probes["exceptions"]
    isolated_checks_ok = bool(isolated_probes["checks"]) and all(isolated_probes["checks"].values())
    error_count = (
        len(console_errors)
        + len(page_exceptions)
        + len(log_errors)
        + len(net_errors)
        + len(clean_http_errors)
        + len(banner_errors)
    )
    status = (
        "fail"
        if (error_count > 0 or wasm_failed or bool(isolated_exceptions) or not isolated_checks_ok)
        else "pass"
    )

    return {
        "status": status,
        "mode": "live",
        "chrome": tools["chrome"],
        "duration_s": round(time.monotonic() - t0, 1),
        "manifest": manifest_res["manifest"],
        "landing": landing_checks,
        "v8_coverage": {
            "site_total": site_total,
            "scripts": scripts_cov,
        },
        "dom_surface": {
            "total": dom_total,
            "categories": dom_cats,
            "unvisited_routes": sorted(set(routes_expected) - routes_visited),
            "horizontal_overflows": overflows,
        },
        "wasm_bindings": wasm_out,
        "isolated_probes": isolated_probes,
        "runtime_errors": {
            "total": error_count,
            "console_errors": console_errors,
            "page_exceptions": page_exceptions,
            "log_errors": log_errors,
            "network_errors": net_errors,
            "http_errors": clean_http_errors,
            "error_banners": banner_errors,
        },
        "receipts": receipts,
        "notes": (
            "V8 precise coverage merges snapshots from the clean primary pass (0-error /bench/, landing, "
            "redirects, and WASM smoke) plus a fresh isolated CDP BrowserContext run strictly afterward "
            "using Fetch.enable to capture api/redirect.js and landing.js before window.location.replace() "
            "commits and to exercise mocked error/retry, empty-state, and legacy data.json fallback branches. "
            "/api/libimg/index.html is a minimal redirect-target stub (rustdoc is built in CI/Pages)."
        ),
    }


# ---------------------------------------------------------------------------
# Pillar 4: Fuzz inventory, boundary audit & deterministic corpus replay
# ---------------------------------------------------------------------------

def _parse_test_subset_array(root: pathlib.Path, var_name: str) -> list[str]:
    txt = (root / "scripts/test-subset").read_text(encoding="utf-8")
    m = re.search(rf"^{re.escape(var_name)}=\((.*?)\)", txt, re.M | re.S)
    if not m:
        return []
    return [ln.strip() for ln in m.group(1).splitlines() if ln.strip() and not ln.strip().startswith("#")]


def run_fuzz_pillar(
    root: pathlib.Path,
    scratch: pathlib.Path,
    target_dir: pathlib.Path,
    toolchain: str,
    tools: dict[str, Any],
    *,
    live: bool,
) -> dict[str, Any]:
    fuzz_dir = root / "fuzz"
    ftoml = tomllib.loads((fuzz_dir / "Cargo.toml").read_text(encoding="utf-8"))
    bin_names = sorted(b["name"] for b in ftoml.get("bin", []))
    target_files = sorted(p.stem for p in (fuzz_dir / "fuzz_targets").glob("*.rs"))
    errors: list[str] = []
    if bin_names != target_files:
        errors.append(f"fuzz/Cargo.toml [[bin]] ({bin_names}) != fuzz_targets/*.rs ({target_files})")
    if ftoml.get("lints", {}).get("rust", {}).get("unsafe_code") != "forbid":
        errors.append("fuzz/Cargo.toml must set [lints.rust] unsafe_code = 'forbid'")

    targets: list[dict[str, Any]] = []
    total_seeds = 0
    total_bytes = 0
    for name in target_files:
        cdir = fuzz_dir / "corpus" / name
        files = sorted(p for p in cdir.rglob("*") if p.is_file()) if cdir.is_dir() else []
        nbytes = sum(p.stat().st_size for p in files)
        total_seeds += len(files)
        total_bytes += nbytes
        targets.append(
            {
                "name": name,
                "path": f"fuzz/fuzz_targets/{name}.rs",
                "corpus_seeds": len(files),
                "corpus_bytes": nbytes,
            }
        )

    fuzz_code = "\n".join(
        strip_rust_comments(p.read_text(encoding="utf-8"))
        for p in sorted([*(fuzz_dir / "fuzz_targets").glob("*.rs"), *(fuzz_dir / "src").glob("*.rs")])
    )
    boundaries: list[dict[str, Any]] = []
    covered_b = 0
    for b in FUZZ_BOUNDARIES:
        is_cov = all(re.search(rf"\b{re.escape(mk)}\b", fuzz_code) for mk in b["markers"])
        if is_cov:
            covered_b += 1
        boundaries.append(
            {
                "id": b["id"],
                "crate": b["crate"],
                "surface": b["surface"],
                "covered": is_cov,
                "issue": b["issue"],
                "notes": b["notes"],
            }
        )

    replay_targets = _parse_test_subset_array(root, "FUZZ_REPLAY_TARGETS")
    for entry in replay_targets:
        pkg, tname = entry.split(":", 1)
        if not (root / "crates" / pkg / "tests" / f"{tname}.rs").is_file():
            errors.append(f"missing fuzz-replay test target: {entry}")

    res: dict[str, Any] = {
        "status": "fail" if errors else "pass",
        "mode": "live" if live else "static",
        "cargo_fuzz": tools["cargo_fuzz"],
        "target_count": len(targets),
        "total_corpus_seeds": total_seeds,
        "total_corpus_bytes": total_bytes,
        "targets": targets,
        "replay_targets": replay_targets,
        "in_crate_fuzz_tests": [f"{p}:{t}" for p, t in IN_CRATE_FUZZ_TESTS],
        "boundaries": metric_obj(covered_b, len(boundaries)),
        "boundary_ledger": boundaries,
        "uncovered_boundaries": [b["id"] for b in boundaries if not b["covered"]],
        "issue_3_open_boundaries": [b["id"] for b in boundaries if b["issue"] == 3 and not b["covered"]],
        "errors": errors,
    }

    if live:
        env = base_cargo_env(target_dir)
        if toolchain:
            env["RUSTUP_TOOLCHAIN"] = toolchain
        cp = cargo_prefix(toolchain)
        receipts: list[dict[str, Any]] = []

        # 1. Deterministic corpus replay (scripts/test-subset fuzz-replay).
        log("fuzz: running deterministic corpus replay (scripts/test-subset fuzz-replay)")
        t0 = time.monotonic()
        rc, out, err = run_cmd(["./scripts/test-subset", "fuzz-replay"], root, env=env)
        rec: dict[str, Any] = {
            "step": "fuzz_replay",
            "command": "./scripts/test-subset fuzz-replay",
            "exit_code": rc,
            "duration_s": round(time.monotonic() - t0, 1),
            "tests": parse_libtest_counts(out),
        }
        if rc != 0:
            errors.append(f"fuzz-replay failed (rc={rc})")
            rec["tail"] = sanitize_text(tail_lines(out + "\n" + err, 20), root, (scratch, target_dir))
        receipts.append(rec)

        # 2. In-crate deterministic fuzz smoke tests.
        smoke_cmd = [*cp, "test", "--locked"]
        for pkg, tname in IN_CRATE_FUZZ_TESTS:
            smoke_cmd.extend(["-p", pkg, "--test", tname])
        log("fuzz: running in-crate deterministic fuzz smoke tests")
        t0 = time.monotonic()
        rc_s, out_s, err_s = run_cmd(smoke_cmd, root, env=env)
        rec_s: dict[str, Any] = {
            "step": "in_crate_fuzz_smoke",
            "command": shlex.join(smoke_cmd),
            "exit_code": rc_s,
            "duration_s": round(time.monotonic() - t0, 1),
            "tests": parse_libtest_counts(out_s),
        }
        if rc_s != 0:
            errors.append(f"in-crate fuzz smoke failed (rc={rc_s})")
            rec_s["tail"] = sanitize_text(tail_lines(out_s + "\n" + err_s, 20), root, (scratch, target_dir))
        receipts.append(rec_s)

        # 3. Compile-check standalone fuzz workspace (all libFuzzer targets).
        fuzz_env = dict(env, CARGO_TARGET_DIR=str(target_dir / "fuzz-target"))
        chk_cmd = [*cp, "check", "--locked", "--manifest-path", "fuzz/Cargo.toml", "--all-targets"]
        log("fuzz: checking standalone fuzz/Cargo.toml targets")
        t0 = time.monotonic()
        rc_c, out_c, err_c = run_cmd(chk_cmd, root, env=fuzz_env)
        rec_c: dict[str, Any] = {
            "step": "fuzz_cargo_check",
            "command": shlex.join(chk_cmd),
            "exit_code": rc_c,
            "duration_s": round(time.monotonic() - t0, 1),
        }
        if rc_c != 0:
            errors.append(f"fuzz cargo check failed (rc={rc_c})")
            rec_c["tail"] = sanitize_text(tail_lines(err_c or out_c, 20), root, (scratch, target_dir))
        receipts.append(rec_c)

        res["receipts"] = receipts
        res["status"] = "fail" if errors else "pass"
    return res


# ---------------------------------------------------------------------------
# Pillar 5: Mutation testing (cargo-mutants)
# ---------------------------------------------------------------------------

def parse_mutants_outcomes(outcomes_data: dict[str, Any]) -> dict[str, Any]:
    caught = missed = timeout = unviable = 0
    per_file: dict[str, dict[str, int]] = {}
    survived_samples: list[str] = []
    for entry in outcomes_data.get("outcomes") or []:
        scenario = entry.get("scenario")
        if not isinstance(scenario, dict) or "Mutant" not in scenario:
            continue
        mut = scenario["Mutant"]
        summary = str(entry.get("summary", ""))
        fname = str(mut.get("file", "unknown")).replace("\\", "/")
        fb = per_file.setdefault(fname, {"caught": 0, "missed": 0, "timeout": 0, "unviable": 0})
        if summary == "CaughtMutant":
            caught += 1
            fb["caught"] += 1
        elif summary == "MissedMutant":
            missed += 1
            fb["missed"] += 1
            if len(survived_samples) < 50:
                span = (mut.get("span") or {}).get("start") or {}
                line = span.get("line", "?")
                mname = mut.get("name")
                if mname:
                    survived_samples.append(f"{fname}:{line}: {mname}"[:160])
                else:
                    fn_name = (mut.get("function") or {}).get("function_name", "")
                    repl = mut.get("replacement", "")
                    survived_samples.append(f"{fname}:{line} ({fn_name}): {repl}"[:160])
        elif summary == "Timeout":
            timeout += 1
            fb["timeout"] += 1
        elif summary == "Unviable":
            unviable += 1
            fb["unviable"] += 1

    viable = caught + missed + timeout
    total = viable + unviable
    files_out = {}
    for fname in sorted(per_file):
        fb = per_file[fname]
        fv = fb["caught"] + fb["missed"] + fb["timeout"]
        files_out[fname] = {
            **fb,
            "viable": fv,
            "total": fv + fb["unviable"],
            "kill_rate_pct": pct(fb["caught"], fv),
        }
    return {
        "total": total,
        "viable": viable,
        "caught": caught,
        "missed": missed,
        "timeout": timeout,
        "unviable": unviable,
        "kill_rate": metric_obj(caught, viable),
        "kill_rate_excl_timeout": metric_obj(caught, caught + missed),
        "per_file": files_out,
        "survived_sample": survived_samples,
    }


def extract_diff_crate_files(diff_text: str) -> tuple[list[str], list[str]]:
    """Return sorted (crate_dir_names, repo_rel_src_files) touched by a unified diff."""
    pkgs: set[str] = set()
    files: set[str] = set()
    for line in diff_text.splitlines():
        m = re.match(r"^\+\+\+\s+b/(crates/([A-Za-z0-9_-]+)/src/.+\.rs)$", line)
        if m:
            files.add(m.group(1))
            pkgs.add(m.group(2))
    return sorted(pkgs), sorted(files)


def _empty_mutants_diff_result(tools: dict[str, Any], note: str) -> dict[str, Any]:
    return {
        "status": "pass",
        "mode": "live",
        "scope": "diff",
        "cargo_mutants": tools["cargo_mutants"],
        "total": 0,
        "viable": 0,
        "caught": 0,
        "missed": 0,
        "timeout": 0,
        "unviable": 0,
        "kill_rate": metric_obj(0, 0),
        "kill_rate_excl_timeout": metric_obj(0, 0),
        "per_file": {},
        "survived_sample": [],
        "notes": note,
    }


def run_mutants_pillar(
    root: pathlib.Path,
    scratch: pathlib.Path,
    toolchain: str,
    tools: dict[str, Any],
    ratchet: dict[str, Any],
    *,
    full: bool,
    diff_path: str,
    jobs_override: str,
    slice_name: str = "",
) -> dict[str, Any]:
    if not tools["cargo_mutants"]:
        return {
            "status": "skip",
            "mode": "live",
            "reason": "missing cargo-mutants (cargo install --locked cargo-mutants)",
        }

    cfg_path = root / ".config" / "mutants.toml"
    if not cfg_path.is_file():
        return {"status": "fail", "mode": "live", "reason": "missing .config/mutants.toml"}

    mut_cfg = ratchet.get("mutants") or {}
    if slice_name == "all":
        base = run_mutants_pillar(
            root, scratch, toolchain, tools, ratchet,
            full=False, diff_path="", jobs_override=jobs_override, slice_name="",
        )
        for sname in sorted((mut_cfg.get("slices") or {}).keys()):
            sub = run_mutants_pillar(
                root, scratch, toolchain, tools, ratchet,
                full=False, diff_path="", jobs_override=jobs_override, slice_name=sname,
            )
            base = merge_mutants_pillars(base, sub)
        return base
    if slice_name and not isinstance((mut_cfg.get("slices") or {}).get(slice_name), dict):
        return {"status": "fail", "mode": "live", "scope": f"slice:{slice_name}", "reason": f"unknown mutants slice: {slice_name}"}
    jobs = int(jobs_override) if jobs_override else min(4, os.cpu_count() or 1)
    suffix = f"-{slice_name}" if slice_name else ""
    out_dir = scratch / f"mutants-out{suffix}"
    tmp_dir = scratch / f"mutants-tmp{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        *cargo_prefix(toolchain),
        "mutants",
        "--config",
        ".config/mutants.toml",
        "--colors",
        "never",
        "--no-shuffle",
        "-j",
        str(jobs),
        "-o",
        str(out_dir),
    ]
    if full:
        scope = "full"
        scope_files: list[str] = []
    elif diff_path:
        scope = "diff"
        dp = pathlib.Path(diff_path)
        if not dp.is_absolute():
            dp = (root / dp).resolve()
        if not dp.is_file():
            return {"status": "fail", "mode": "live", "scope": "diff", "reason": f"diff file not found: {diff_path}"}
        if dp.stat().st_size == 0:
            return _empty_mutants_diff_result(tools, "Empty diff; 0 mutants to test.")
        diff_pkgs, scope_files = extract_diff_crate_files(dp.read_text(encoding="utf-8", errors="replace"))
        if not scope_files:
            return _empty_mutants_diff_result(tools, "Diff touches no crates/*/src/*.rs files; 0 mutants to test.")
        for pkg in diff_pkgs:
            cmd.extend(["-p", pkg])
        for f in scope_files:
            cmd.extend(["-f", f])
        cmd.extend(["--in-diff", str(dp)])
    elif slice_name:
        slices_cfg = mut_cfg.get("slices") or {}
        scfg = slices_cfg.get(slice_name)
        if not isinstance(scfg, dict):
            return {"status": "fail", "mode": "live", "scope": f"slice:{slice_name}", "reason": f"unknown mutants slice: {slice_name}"}
        scope = f"slice:{slice_name}"
        pkg = scfg["package"]
        test_pkg = scfg.get("test_package", pkg)
        scope_files = list(scfg.get("files") or [])
        cmd.extend(["-p", pkg, "--test-package", test_pkg])
        for f in scope_files:
            cmd.extend(["-f", f])
        if scfg.get("re"):
            cmd.extend(["--re", str(scfg["re"])])
    else:
        scope = "core_slice"
        pkg = mut_cfg.get("package", "libimg-core")
        test_pkg = mut_cfg.get("test_package", pkg)
        scope_files = list(
            mut_cfg.get(
                "files",
                [
                    "crates/libimg-core/src/budget.rs",
                    "crates/libimg-core/src/error.rs",
                    "crates/libimg-core/src/registry.rs",
                    "crates/libimg-core/src/spec.rs",
                ],
            )
        )
        cmd.extend(["-p", pkg, "--test-package", test_pkg])
        for f in scope_files:
            cmd.extend(["-f", f])

    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_dir)
    env.setdefault("PYO3_PYTHON", sys.executable)
    # Isolate each cargo-mutants worker inside its own scratch copy's `target/`
    # (overriding any caller CARGO_TARGET_DIR or global ~/.cargo/config.toml
    # build.target-dir/rustc-wrapper/incremental settings so workers never race
    # on a shared build dir and sccache does not disable incremental rebuilds).
    env.pop("CARGO_TARGET_DIR", None)
    env.pop("CARGO_BUILD_TARGET_DIR", None)
    env.pop("CARGO_BUILD_BUILD_DIR", None)
    env["RUSTC_WRAPPER"] = ""
    env["CARGO_INCREMENTAL"] = "1"

    display_cmd = shlex.join(cmd).replace(str(out_dir), "<scratch>/mutants-out")
    if diff_path:
        display_cmd = sanitize_text(display_cmd, root, (scratch,))
    log(f"mutants: running scope={scope} jobs={jobs}")
    t0 = time.monotonic()
    rc, out, err = run_cmd(cmd, root, env=env)
    dur = round(time.monotonic() - t0, 1)

    # cargo-mutants exit codes: 0=all caught, 2=missed mutants, 3=timeout, 4=baseline failed, 1=error.
    outcomes_path = out_dir / "mutants.out" / "outcomes.json"
    if rc == 0 and scope == "diff" and not outcomes_path.is_file():
        return _empty_mutants_diff_result(tools, "No non-excluded mutants matched the diff.")
    if rc not in (0, 2, 3) or not outcomes_path.is_file():
        return {
            "status": "fail",
            "mode": "live",
            "scope": scope,
            "duration_s": dur,
            "reason": f"cargo mutants failed (rc={rc})",
            "receipts": [{"step": f"mutants_{scope}", "command": display_cmd, "exit_code": rc, "duration_s": dur}],
            "stderr_tail": sanitize_text(tail_lines(out + "\n" + err, 25), root, (scratch,)),
        }

    parsed = parse_mutants_outcomes(json.loads(outcomes_path.read_text(encoding="utf-8")))
    res = {
        "status": "pass",
        "mode": "live",
        "scope": scope,
        "scope_files": scope_files,
        "cargo_mutants": tools["cargo_mutants"],
        "rustc": tools["rustc"],
        "duration_s": dur,
        "receipts": [{"step": f"mutants_{scope}", "command": display_cmd, "exit_code": rc, "duration_s": dur}],
        "notes": (
            "kill_rate = caught / (caught + missed + timeout); unviable mutants excluded from denominator. "
            "Scoped slices run crate-local --test-package tests (cross-crate tests in libimg are excluded)."
        ),
        **parsed,
    }
    if slice_name:
        res["package"] = (mut_cfg.get("slices") or {})[slice_name]["package"]
        if (mut_cfg.get("slices") or {})[slice_name].get("re"):
            res["re"] = str((mut_cfg.get("slices") or {})[slice_name]["re"])
    return res


def merge_mutants_pillars(prev: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge a core_slice mutants pillar with one or more slice:<name> reports."""
    p_scope = str(prev.get("scope") or "")
    i_scope = str(incoming.get("scope") or "")
    if p_scope.startswith("slice:") and not i_scope.startswith("slice:"):
        return merge_mutants_pillars(incoming, prev)
    if i_scope.startswith("slice:"):
        sname = i_scope.split(":", 1)[1]
        merged = dict(prev)
        slices = dict(merged.get("slices") or {})
        if p_scope.startswith("slice:"):
            psname = p_scope.split(":", 1)[1]
            slices.setdefault(psname, {k: v for k, v in prev.items() if k != "slices"})
        slices[sname] = {k: v for k, v in incoming.items() if k != "slices"}
        for k, v in (incoming.get("slices") or {}).items():
            slices[k] = v
        merged["slices"] = {k: slices[k] for k in sorted(slices)}
        if incoming.get("status") == "fail" or prev.get("status") == "fail":
            merged["status"] = "fail"
        return merged
    if incoming.get("slices") or prev.get("slices"):
        merged = dict(incoming)
        slices = {**(prev.get("slices") or {}), **(incoming.get("slices") or {})}
        merged["slices"] = {k: slices[k] for k in sorted(slices)}
        if incoming.get("status") == "fail" or prev.get("status") == "fail":
            merged["status"] = "fail"
        return merged
    return incoming


# ---------------------------------------------------------------------------
# Pillar 6: Variants & property-testing matrix
# ---------------------------------------------------------------------------

def _parse_enum_variants(src: str, enum_name: str) -> list[str]:
    clean = strip_rust_comments(src)
    m = re.search(rf"\bpub\s+enum\s+{re.escape(enum_name)}\s*\{{", clean)
    if not m:
        return []
    end = find_matching(clean, m.end() - 1, "{", "}")
    out: list[str] = []
    for raw in split_top_level(clean[m.end() : end], ","):
        _, rest = _parse_attrs_and_body(raw)
        vm = re.match(r"^([A-Z][A-Za-z0-9_]*)", rest)
        if vm:
            out.append(vm.group(1))
    return out


def run_variants_pillar(
    root: pathlib.Path,
    scratch: pathlib.Path,
    target_dir: pathlib.Path,
    toolchain: str,
    tools: dict[str, Any],
    *,
    live: bool,
) -> dict[str, Any]:
    # 1. Discover all proptest suites across crates/*/tests/*.rs.
    prop_suites: list[dict[str, Any]] = []
    registered_prop = set(_parse_test_subset_array(root, "PROP_TARGETS"))
    all_test_chunks: list[str] = []
    for p in sorted((root / "crates").glob("*/tests/**/*.rs")):
        txt = strip_rust_comments(p.read_text(encoding="utf-8"))
        all_test_chunks.append(txt)
        if re.search(r"\bproptest\b", txt):
            pkg = p.relative_to(root / "crates").parts[0]
            tname = p.stem
            key = f"{pkg}:{tname}"
            blocks = len(re.findall(r"\bproptest!\s*\{", txt))
            prop_suites.append(
                {
                    "id": key,
                    "package": pkg,
                    "test": tname,
                    "proptest_blocks": blocks,
                    "in_test_subset_prop": key in registered_prop,
                }
            )
    all_tests = "\n".join(all_test_chunks)
    unregistered_prop = [s["id"] for s in prop_suites if not s["in_test_subset_prop"]]

    # 2. ISA surface in libimg-simd + wgpu.
    simd_dir = root / "crates/libimg-simd/src"
    isa_files = {}
    for fname in ("scalar.rs", "x86_64.rs", "aarch64.rs", "wasm32.rs"):
        txt = (simd_dir / fname).read_text(encoding="utf-8")
        fns = len(re.findall(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:const\s+)?fn\s+\w+", txt, re.M))
        tfs = sorted(set(re.findall(r'target_feature\(enable\s*=\s*"([^"]+)"\)', txt)))
        isa_files[fname[:-3]] = {"lines": len(txt.splitlines()), "functions": fns, "target_features": tfs}

    # 3. SampleType, ChannelLayout, PixelFormat presets, CodecFormat, RAW vendor formats.
    spec_src = (root / "crates/libimg-core/src/spec.rs").read_text(encoding="utf-8")
    codec_src = (root / "crates/libimg-codec/src/lib.rs").read_text(encoding="utf-8")
    sample_types = _parse_enum_variants(spec_src, "SampleType")
    channel_layouts = _parse_enum_variants(spec_src, "ChannelLayout")
    pixel_presets = sorted(
        set(
            re.findall(
                r"pub\s+const\s+(GRAY\w*|RGB\w*|CMYK\w*)\s*:\s*Self\b",
                spec_src,
            )
        )
    )
    codec_formats = _parse_enum_variants(codec_src, "CodecFormat")
    raw_formats = sorted(
        p.stem
        for p in (root / "crates/libimg-raw/src/formats").glob("*.rs")
        if p.stem not in ("mod", "preview")
    )

    def _score_tokens(items: list[str], pattern_fn: Any) -> dict[str, Any]:
        hit = [it for it in items if re.search(pattern_fn(it), all_tests)]
        miss = [it for it in items if it not in hit]
        return {**metric_obj(len(hit), len(items)), "unreferenced": miss}

    raw_alias = {"three_fr": r"\b(?:three_fr|3fr|ThreeFr)\b"}
    matrices = {
        "sample_types": _score_tokens(sample_types, lambda s: rf"\bSampleType::{re.escape(s)}\b"),
        "channel_layouts": _score_tokens(
            channel_layouts,
            lambda s: rf"\bChannelLayout::(?:{re.escape(s)}|custom)\b" if s == "Custom" else rf"\bChannelLayout::{re.escape(s)}\b",
        ),
        "pixel_presets": _score_tokens(pixel_presets, lambda s: rf"\bPixelFormat::{re.escape(s)}\b"),
        "codec_formats": _score_tokens(codec_formats, lambda s: rf"\bCodecFormat::{re.escape(s)}\b"),
        "raw_vendor_formats": _score_tokens(
            raw_formats,
            lambda s: raw_alias.get(s, rf"(?i)\b{re.escape(s)}\b"),
        ),
        "proptest_registered": {
            **metric_obj(len(prop_suites) - len(unregistered_prop), len(prop_suites)),
            "unregistered": unregistered_prop,
        },
    }

    res: dict[str, Any] = {
        "status": "pass",
        "mode": "live" if live else "static",
        "proptest_suites": prop_suites,
        "isa_inventory": isa_files,
        "matrices": matrices,
        "planned_checks": [c["id"] for c in VARIANT_CHECKS],
    }

    if live:
        env = base_cargo_env(target_dir)
        prop_cases = os.environ.get("PROPTEST_CASES", "64")
        env["PROPTEST_CASES"] = prop_cases
        cp = cargo_prefix(toolchain)
        installed = set(tools["installed_targets"])
        results: list[dict[str, Any]] = []
        passed = failed = skipped = 0
        t_start = time.monotonic()

        # Run every discovered proptest suite (including any not yet in test-subset prop).
        for s in prop_suites:
            cmd = [*cp, "test", "--locked", "-p", s["package"], "--test", s["test"]]
            log(f"variants: running proptest {s['id']} (PROPTEST_CASES={prop_cases})")
            t0 = time.monotonic()
            rc, out, err = run_cmd(cmd, root, env=env)
            entry: dict[str, Any] = {
                "id": f"proptest:{s['id']}",
                "kind": "proptest",
                "command": f"PROPTEST_CASES={prop_cases} " + shlex.join(cmd),
                "exit_code": rc,
                "duration_s": round(time.monotonic() - t0, 1),
                "tests": parse_libtest_counts(out),
                "status": "pass" if rc == 0 else "fail",
            }
            if rc == 0:
                passed += 1
            else:
                failed += 1
                entry["tail"] = sanitize_text(tail_lines(out + "\n" + err, 20), root, (scratch, target_dir))
            results.append(entry)

        # Run feature-flag, cross-ISA, and matrix checks.
        for chk in VARIANT_CHECKS:
            req_target = chk.get("target")
            if req_target and req_target not in installed:
                skipped += 1
                results.append(
                    {
                        "id": chk["id"],
                        "kind": chk["kind"],
                        "status": "skip",
                        "reason": f"rustup target {req_target} not installed",
                    }
                )
                continue
            req_tool = chk.get("runner_tool")
            if req_tool and shutil.which(req_tool) is None:
                skipped += 1
                results.append(
                    {
                        "id": chk["id"],
                        "kind": chk["kind"],
                        "status": "skip",
                        "reason": f"missing runner tool {req_tool}",
                    }
                )
                continue
            cmd = [*cp, *chk["args"]]
            cenv = dict(env)
            for ek, ev in (chk.get("env") or {}).items():
                cenv[ek] = ev
            if "rustflags" in chk:
                cenv.pop("RUSTFLAGS", None)
                cenv["CARGO_ENCODED_RUSTFLAGS"] = chk["rustflags"]
            log(f"variants: running {chk['id']}")
            t0 = time.monotonic()
            rc, out, err = run_cmd(cmd, root, env=cenv)
            entry = {
                "id": chk["id"],
                "kind": chk["kind"],
                "command": (f"CARGO_ENCODED_RUSTFLAGS={chk['rustflags']} " if "rustflags" in chk else "") + shlex.join(cmd),
                "exit_code": rc,
                "duration_s": round(time.monotonic() - t0, 1),
                "status": "pass" if rc == 0 else "fail",
            }
            if chk["kind"].endswith("test"):
                entry["tests"] = parse_libtest_counts(out)
            if rc == 0:
                passed += 1
            else:
                failed += 1
                entry["tail"] = sanitize_text(tail_lines(out + "\n" + err, 20), root, (scratch, target_dir))
            results.append(entry)

        total = passed + failed + skipped
        res["proptest_cases"] = int(prop_cases) if prop_cases.isdigit() else prop_cases
        res["duration_s"] = round(time.monotonic() - t_start, 1)
        res["execution"] = {
            "summary": metric_obj(passed, total),
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "checks": results,
        }
        res["status"] = "fail" if failed > 0 else ("skip" if skipped > 0 and passed == 0 else "pass")
    return res


# ---------------------------------------------------------------------------
# Ratchet validation, checking, and Markdown summary
# ---------------------------------------------------------------------------

def validate_ratchet_and_configs(
    root: pathlib.Path,
    ratchet_path: pathlib.Path,
    baseline_path: pathlib.Path,
    members: dict[str, pathlib.Path],
    *,
    require_baseline: bool,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []

    # 1. Script syntax & executable bit.
    script = root / "scripts" / "coverage.sh"
    if not os.access(script, os.X_OK):
        errors.append("scripts/coverage.sh is not executable")
    rc, _, err = run_cmd(["bash", "-n", str(script)], root, timeout=10)
    if rc != 0:
        errors.append(f"bash -n scripts/coverage.sh failed: {tail_lines(err, 5)}")

    # 2. .config/mutants.toml validity.
    mcfg_path = root / ".config" / "mutants.toml"
    if not mcfg_path.is_file():
        errors.append("missing .config/mutants.toml")
    else:
        try:
            mcfg = tomllib.loads(mcfg_path.read_text(encoding="utf-8"))
            if not isinstance(mcfg.get("exclude_globs"), list):
                errors.append(".config/mutants.toml missing exclude_globs list")
        except tomllib.TOMLDecodeError as exc:
            errors.append(f"invalid .config/mutants.toml: {exc}")

    # 3. .config/coverage-ratchet.toml validity.
    if not ratchet_path.is_file():
        errors.append(f"missing ratchet config: {ratchet_path}")
        return None, errors
    if ratchet_path.resolve().parent == (root / "configs").resolve():
        errors.append(
            "ratchet config must not live directly under configs/ "
            "(AgentContext::load_config_dir parses every top-level TOML/JSON there); use .config/"
        )
    try:
        ratchet = tomllib.loads(ratchet_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        errors.append(f"invalid ratchet TOML: {exc}")
        return None, errors

    if ratchet.get("schema") != RATCHET_SCHEMA:
        errors.append(f"ratchet schema must be {RATCHET_SCHEMA!r} (got {ratchet.get('schema')!r})")
    target = ratchet.get("target")
    if target != 100.0:
        errors.append(f"ratchet target must be 100.0 (got {target!r})")

    crates_cfg = (ratchet.get("code") or {}).get("crates") or {}
    missing = sorted(set(members) - set(crates_cfg))
    extra = sorted(set(crates_cfg) - set(members))
    if missing:
        errors.append(f"ratchet [code.crates] missing workspace members: {', '.join(missing)}")
    if extra:
        errors.append(f"ratchet [code.crates] has unknown crates: {', '.join(extra)}")

    def _chk_pct(label: str, val: Any) -> None:
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not (0.0 <= float(val) <= 100.0):
            errors.append(f"ratchet {label} must be a number in [0.0, 100.0] (got {val!r})")

    def _chk_int(label: str, val: Any) -> None:
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            errors.append(f"ratchet {label} must be a non-negative integer (got {val!r})")

    for cname, cval in crates_cfg.items():
        for k in ("lines", "functions", "regions"):
            _chk_pct(f"code.crates.{cname}.{k}", cval.get(k))
    for sec in ("workspace_total", "library_total", "cli_total"):
        sval = (ratchet.get("code") or {}).get(sec) or {}
        for k in ("lines", "functions", "regions"):
            _chk_pct(f"code.{sec}.{k}", sval.get(k))
    pct_fields = {
        "cli": (
            "img_subcommands", "img_flags", "img_output_modes", "img_env_vars",
            "img_mcp_tools", "img_mcp_properties", "bench_subcommands", "bench_flags",
        ),
        "ui": (
            "site_js_bytes", "site_js_blocks", "site_js_functions",
            "app_js_bytes", "app_js_functions",
            "dom_surface_total", "dom_routes", "dom_themes", "dom_viewports",
            "wasm_repo_native_or_raw", "wasm_repo_browser_tested",
            "wasm_exports_present", "wasm_smoke_exercised",
        ),
        "fuzz": ("boundaries_pct",),
        "mutants": ("kill_rate_pct",),
        "variants": ("sample_types", "channel_layouts", "pixel_presets", "codec_formats", "raw_vendor_formats", "execution_pct"),
    }
    for sec, keys in pct_fields.items():
        sval = ratchet.get(sec) or {}
        for k in keys:
            _chk_pct(f"{sec}.{k}", sval.get(k))
    _chk_int("fuzz.min_targets", (ratchet.get("fuzz") or {}).get("min_targets"))
    _chk_int("fuzz.min_corpus_seeds", (ratchet.get("fuzz") or {}).get("min_corpus_seeds"))
    _chk_int("variants.min_proptest_suites", (ratchet.get("variants") or {}).get("min_proptest_suites"))
    for f in (ratchet.get("mutants") or {}).get("files", []):
        if not (root / f).is_file():
            errors.append(f"ratchet mutants.files entry missing on disk: {f}")
    for sname, scfg in sorted(((ratchet.get("mutants") or {}).get("slices") or {}).items()):
        if not isinstance(scfg, dict):
            errors.append(f"ratchet mutants.slices.{sname} must be a table")
            continue
        _chk_pct(f"mutants.slices.{sname}.kill_rate_pct", scfg.get("kill_rate_pct"))
        if not scfg.get("package"):
            errors.append(f"ratchet mutants.slices.{sname} missing package")
        for f in scfg.get("files") or []:
            if not (root / f).is_file():
                errors.append(f"ratchet mutants.slices.{sname}.files entry missing on disk: {f}")
        if scfg.get("re"):
            try:
                re.compile(str(scfg["re"]))
            except re.error as exc:
                errors.append(f"ratchet mutants.slices.{sname}.re invalid regex: {exc}")

    # 3b. Verify coverage-and-assurance.yml wasm-bindgen pin(s) match Cargo.lock.
    cov_wf = root / ".github" / "workflows" / "coverage-and-assurance.yml"
    lock_path = root / "Cargo.lock"
    if cov_wf.is_file() and lock_path.is_file():
        lock_data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
        lock_wb = sorted({str(p["version"]) for p in lock_data.get("package", []) if p.get("name") == "wasm-bindgen"})
        wf_pins = re.findall(r'^\s*wb_ver="([^"]+)"', cov_wf.read_text(encoding="utf-8"), re.M)
        if not wf_pins:
            errors.append("coverage-and-assurance.yml missing wb_ver pin")
        for pin in wf_pins:
            if lock_wb != [pin]:
                errors.append(f"coverage-and-assurance.yml wb_ver={pin} != Cargo.lock wasm-bindgen {lock_wb}")

    # 4. Baseline JSON validity (when present or required).
    if baseline_path.is_file():
        try:
            bdata = json.loads(baseline_path.read_text(encoding="utf-8"))
            if bdata.get("schema") != REPORT_SCHEMA:
                errors.append(f"baseline schema must be {REPORT_SCHEMA!r}")
            else:
                b_fails = evaluate_ratchet(bdata.get("pillars") or {}, ratchet, strict_tools=False)
                for bf in b_fails:
                    errors.append(f"baseline below ratchet: {bf}")
        except (json.JSONDecodeError, OSError) as exc:
            errors.append(f"invalid baseline JSON: {exc}")
    elif require_baseline:
        errors.append(f"missing baseline JSON: {sanitize_text(str(baseline_path), root)}")

    return ratchet, errors


def evaluate_ratchet(
    pillars: dict[str, Any],
    ratchet: dict[str, Any],
    *,
    strict_tools: bool = True,
) -> list[str]:
    failures: list[str] = []

    def _floor(label: str, metric: dict[str, Any], floor: Any) -> None:
        if floor is None:
            return
        total = int(metric.get("total", 0))
        if total <= 0:
            failures.append(f"{label}: empty denominator (total={total}); cannot satisfy floor {float(floor):.2f}%")
            return
        actual = float(metric["percent"])
        if actual + 1e-9 < float(floor):
            failures.append(f"{label}: {actual:.2f}% < floor {float(floor):.2f}%")

    def _min_int(label: str, actual: int, floor: Any) -> None:
        if floor is None:
            return
        if int(actual) < int(floor):
            failures.append(f"{label}: {actual} < floor {int(floor)}")

    for pname, pdata in sorted(pillars.items()):
        st = pdata.get("status")
        if st == "fail":
            failures.append(f"{pname}: pillar status=fail ({pdata.get('reason') or 'see details'})")
        elif st == "skip" and strict_tools:
            failures.append(f"{pname}: pillar skipped ({pdata.get('reason') or 'missing tool'})")

    code = pillars.get("code")
    if code and "crates" in code:
        rc = ratchet.get("code") or {}
        for sec in ("workspace_total", "library_total", "cli_total"):
            sc = rc.get(sec) or {}
            for k in ("lines", "functions", "regions"):
                _floor(f"code.{sec}.{k}", code[sec][k], sc.get(k))
        for cname, cfloor in sorted((rc.get("crates") or {}).items()):
            if cname not in code["crates"]:
                failures.append(f"code.crates.{cname}: missing from report")
                continue
            for k in ("lines", "functions", "regions"):
                _floor(f"code.crates.{cname}.{k}", code["crates"][cname][k], cfloor.get(k))

    cli = pillars.get("cli")
    if cli and "img" in cli:
        rc = ratchet.get("cli") or {}
        _floor("cli.img.subcommands", cli["img"]["subcommands"], rc.get("img_subcommands"))
        _floor("cli.img.flags", cli["img"]["flags"], rc.get("img_flags"))
        _floor("cli.img.output_modes", cli["img"]["output_modes"]["summary"], rc.get("img_output_modes"))
        _floor("cli.img.env_vars", cli["img"]["env_vars"]["summary"], rc.get("img_env_vars"))
        _floor("cli.img.mcp_tools", cli["img"]["mcp"]["tools"], rc.get("img_mcp_tools"))
        if cli.get("mode") == "live" or "input_schema_properties" in cli["img"]["mcp"]:
            _floor(
                "cli.img.mcp_properties",
                cli["img"]["mcp"].get("input_schema_properties") or {},
                rc.get("img_mcp_properties"),
            )
        _floor("cli.libimg_bench.subcommands", cli["libimg_bench"]["subcommands"], rc.get("bench_subcommands"))
        _floor("cli.libimg_bench.flags", cli["libimg_bench"]["flags"], rc.get("bench_flags"))

    ui = pillars.get("ui")
    if ui:
        ru = ratchet.get("ui") or {}
        wb = ui.get("wasm_bindings") or {}
        if "repo_native_or_raw" in wb:
            _floor("ui.wasm.repo_native_or_raw", wb["repo_native_or_raw"], ru.get("wasm_repo_native_or_raw"))
        if "repo_browser_tested" in wb:
            _floor("ui.wasm.repo_browser_tested", wb["repo_browser_tested"], ru.get("wasm_repo_browser_tested"))
        if "v8_coverage" in ui:
            st = ui["v8_coverage"]["site_total"]
            _floor("ui.v8.site_bytes", st["bytes"], ru.get("site_js_bytes"))
            _floor("ui.v8.site_blocks", st["blocks"], ru.get("site_js_blocks"))
            _floor("ui.v8.site_functions", st["functions"], ru.get("site_js_functions"))
            app = ui["v8_coverage"]["scripts"].get("bench/app.js")
            if app:
                _floor("ui.v8.app_js_bytes", app["bytes"], ru.get("app_js_bytes"))
                _floor("ui.v8.app_js_functions", app["functions"], ru.get("app_js_functions"))
        if "dom_surface" in ui:
            _floor("ui.dom.total", ui["dom_surface"]["total"], ru.get("dom_surface_total"))
            _floor("ui.dom.routes", ui["dom_surface"]["categories"]["routes"], ru.get("dom_routes"))
            _floor("ui.dom.themes", ui["dom_surface"]["categories"]["themes"], ru.get("dom_themes"))
            _floor("ui.dom.viewports", ui["dom_surface"]["categories"]["viewports"], ru.get("dom_viewports"))
        lb = wb.get("live_browser")
        if isinstance(lb, dict) and lb.get("ok") is True:
            _floor("ui.wasm.exports_present", lb["exports_present"], ru.get("wasm_exports_present"))
            _floor("ui.wasm.smoke_exercised", lb["smoke_exercised"], ru.get("wasm_smoke_exercised"))
        elif isinstance(lb, dict) and lb.get("ok") is None and strict_tools and ru.get("require_wasm_live", False):
            failures.append(f"ui.wasm.live_browser: skipped ({lb.get('skipped')})")

    fuzz = pillars.get("fuzz")
    if fuzz and "boundaries" in fuzz:
        rf = ratchet.get("fuzz") or {}
        _min_int("fuzz.target_count", fuzz["target_count"], rf.get("min_targets"))
        _min_int("fuzz.total_corpus_seeds", fuzz["total_corpus_seeds"], rf.get("min_corpus_seeds"))
        _floor("fuzz.boundaries", fuzz["boundaries"], rf.get("boundaries_pct"))

    mut = pillars.get("mutants")
    if mut and "kill_rate" in mut:
        rm = ratchet.get("mutants") or {}
        mscope = str(mut.get("scope") or "")
        rslices = rm.get("slices") or {}
        if mscope == "core_slice":
            _floor("mutants.core_slice.kill_rate", mut["kill_rate"], rm.get("kill_rate_pct"))
        elif mscope == "full":
            _floor("mutants.full.kill_rate", mut["kill_rate"], rm.get("full_kill_rate_pct"))
        elif mscope.startswith("slice:"):
            sname = mscope.split(":", 1)[1]
            if sname in rslices:
                _floor(f"mutants.slices.{sname}.kill_rate", mut["kill_rate"], rslices[sname].get("kill_rate_pct"))
        for sname, sv in sorted((mut.get("slices") or {}).items()):
            if sname in rslices and isinstance(sv, dict):
                if sv.get("status") == "fail":
                    failures.append(f"mutants.slices.{sname}: status=fail ({sv.get('reason', 'failed')})")
                elif "kill_rate" in sv:
                    _floor(f"mutants.slices.{sname}.kill_rate", sv["kill_rate"], rslices[sname].get("kill_rate_pct"))

    var = pillars.get("variants")
    if var and "matrices" in var:
        rv = ratchet.get("variants") or {}
        _min_int("variants.proptest_suites", len(var["proptest_suites"]), rv.get("min_proptest_suites"))
        for k in ("sample_types", "channel_layouts", "pixel_presets", "codec_formats", "raw_vendor_formats"):
            _floor(f"variants.{k}", var["matrices"][k], rv.get(k))
        if "execution" in var:
            _floor("variants.execution", var["execution"]["summary"], rv.get("execution_pct"))

    return failures


def _fmt_m(m: dict[str, Any]) -> str:
    return f"{m['percent']:.2f}% ({m['covered']}/{m['total']})"


def render_summary_md(report: dict[str, Any]) -> str:
    lines: list[str] = []
    pillars = report.get("pillars") or {}
    sha = (report.get("git_sha") or "unknown")[:12]
    lines.append(f"## libimg Coverage & Assurance (`{sha}` — `{report.get('overall', 'unknown').upper()}`)")
    lines.append("")
    lines.append("| Pillar | Mode | Status | Headline Metric | Target |")
    lines.append("| :--- | :--- | :---: | :--- | :---: |")

    if "fast_config" in pillars:
        fc = pillars["fast_config"]
        hl = f"{fc['workspace_crates']} workspace crates validated" if fc.get("status") == "pass" else "; ".join(fc.get("errors") or ["failed"])[:160]
        lines.append(f"| Config & Ratchet | {fc.get('mode')} | {fc.get('status')} | {hl} | valid |")
    if "code" in pillars:
        c = pillars["code"]
        nc = c["workspace_total"]["crate_count"] if "workspace_total" in c else "?"
        hl = (
            f"Lines {_fmt_m(c['workspace_total']['lines'])} · Fn {c['workspace_total']['functions']['percent']:.2f}% · Reg {c['workspace_total']['regions']['percent']:.2f}%"
            if "workspace_total" in c
            else c.get("reason", "-")
        )
        lines.append(f"| Code (Rust, {nc} crates) | {c.get('mode')} | {c.get('status')} | {hl} | 100.0% |")
    if "cli" in pillars:
        cl = pillars["cli"]
        if "img" in cl:
            hl = (
                f"`img` cmds {cl['img']['subcommands']['percent']:.1f}%, flags {cl['img']['flags']['percent']:.1f}%, "
                f"modes {cl['img']['output_modes']['summary']['percent']:.1f}%, MCP {cl['img']['mcp']['tools']['percent']:.1f}% · "
                f"`libimg-bench` cmds {cl['libimg_bench']['subcommands']['percent']:.1f}%, flags {cl['libimg_bench']['flags']['percent']:.1f}%"
            )
        else:
            hl = cl.get("reason", "-")
        lines.append(f"| CLI & MCP | {cl.get('mode')} | {cl.get('status')} | {hl} | 100.0% |")
    if "ui" in pillars:
        u = pillars["ui"]
        if "v8_coverage" in u:
            st = u["v8_coverage"]["site_total"]
            hl = (
                f"V8 bytes {st['bytes']['percent']:.2f}%, fn {st['functions']['percent']:.2f}% · "
                f"DOM {_fmt_m(u['dom_surface']['total'])} · errs {u['runtime_errors']['total']}"
            )
        elif "wasm_bindings" in u:
            wb = u["wasm_bindings"]
            hl = f"Manifest OK · WASM native/raw {wb['repo_native_or_raw']['percent']:.1f}%, browser {wb['repo_browser_tested']['percent']:.1f}%"
        else:
            hl = u.get("reason", "-")
        lines.append(f"| UI & WASM | {u.get('mode')} | {u.get('status')} | {hl} | 100.0% |")
    if "fuzz" in pillars:
        fz = pillars["fuzz"]
        hl = f"{fz['target_count']} targets, {fz['total_corpus_seeds']} seeds · boundaries {_fmt_m(fz['boundaries'])}"
        lines.append(f"| Fuzz | {fz.get('mode')} | {fz.get('status')} | {hl} | 100.0% |")
    if "mutants" in pillars:
        mt = pillars["mutants"]
        hl = (
            f"{mt.get('scope')}: kill {_fmt_m(mt['kill_rate'])} (missed {mt['missed']}, timeout {mt['timeout']}, unviable {mt['unviable']})"
            if "kill_rate" in mt
            else mt.get("reason", "-")
        )
        lines.append(f"| Mutants | {mt.get('mode')} | {mt.get('status')} | {hl} | 100.0% |")
    if "variants" in pillars:
        vr = pillars["variants"]
        ex = f" · matrix {_fmt_m(vr['execution']['summary'])}" if "execution" in vr else ""
        hl = f"{len(vr['proptest_suites'])} proptest suites{ex}"
        lines.append(f"| Variants | {vr.get('mode')} | {vr.get('status')} | {hl} | 100.0% |")
    lines.append("")

    if "code" in pillars and "crates" in pillars["code"]:
        c = pillars["code"]
        lines.append("<details><summary>Per-crate Rust coverage</summary>")
        lines.append("")
        lines.append("| Crate | Group | Lines | Functions | Regions | Uninstrumented `src/` |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
        for cname, cv in sorted(c["crates"].items()):
            lines.append(
                f"| `{cname}` | {cv['group']} | {_fmt_m(cv['lines'])} | {_fmt_m(cv['functions'])} | "
                f"{_fmt_m(cv['regions'])} | {len(cv['uninstrumented_src_files'])} |"
            )
        lines.append("")
        lines.append("</details>")
        lines.append("")

    if "ui" in pillars and "v8_coverage" in pillars["ui"]:
        u = pillars["ui"]
        lines.append("| Script | V8 Bytes | V8 Blocks | V8 Functions |")
        lines.append("| :--- | ---: | ---: | ---: |")
        for sname, sv in sorted(u["v8_coverage"]["scripts"].items()):
            lines.append(f"| `{sname}` | {_fmt_m(sv['bytes'])} | {_fmt_m(sv['blocks'])} | {_fmt_m(sv['functions'])} |")
        lines.append("")

    if "mutants" in pillars and pillars["mutants"].get("per_file"):
        mt = pillars["mutants"]
        lines.append("| Mutated File | Caught | Missed | Timeout | Unviable | Kill Rate |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for fn, fv in sorted(mt["per_file"].items()):
            lines.append(
                f"| `{fn}` | {fv['caught']} | {fv['missed']} | {fv['timeout']} | {fv['unviable']} | {fv['kill_rate_pct']:.2f}% |"
            )
        lines.append("")

    if "mutants" in pillars and pillars["mutants"].get("slices"):
        lines.append("| Expanded Mutation Slice | Package | Caught | Missed | Timeout | Unviable | Kill Rate |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for sname, sv in sorted(pillars["mutants"]["slices"].items()):
            if "kill_rate" in sv:
                lines.append(
                    f"| `{sname}` | `{sv.get('package', '-')}` | {sv['caught']} | {sv['missed']} | "
                    f"{sv['timeout']} | {sv['unviable']} | {_fmt_m(sv['kill_rate'])} |"
                )
            else:
                lines.append(f"| `{sname}` | `{sv.get('package', '-')}` | - | - | - | - | {sv.get('status', 'fail')} |")
        lines.append("")

    r_fails = (report.get("ratchet") or {}).get("failures") or []
    if r_fails:
        lines.append("### Ratchet Failures")
        for f in r_fails:
            lines.append(f"- `{f}`")
        lines.append("")
    return "\n".join(lines) + "\n"


def run_self_test(root: pathlib.Path) -> int:
    # 1. V8 nested range merging across snapshots.
    acc = V8CoverageAccumulator()
    acc.register_source("a.js", "0123456789")
    acc.add_snapshot(
        "a.js",
        {
            "functions": [
                {"functionName": "", "ranges": [{"startOffset": 0, "endOffset": 10, "count": 1}, {"startOffset": 2, "endOffset": 8, "count": 0}]},
                {"functionName": "foo", "ranges": [{"startOffset": 2, "endOffset": 5, "count": 0}]},
                {"functionName": "bar", "ranges": [{"startOffset": 5, "endOffset": 8, "count": 0}]},
            ]
        },
    )
    s1 = acc.summarize("a.js")
    assert s1["bytes"] == {"covered": 4, "total": 10, "percent": 40.0}, s1
    assert s1["functions"] == {"covered": 0, "total": 2, "percent": 0.0}, s1
    acc.add_snapshot(
        "a.js",
        {
            "functions": [
                {"functionName": "", "ranges": [{"startOffset": 0, "endOffset": 10, "count": 1}, {"startOffset": 5, "endOffset": 8, "count": 0}]},
                {"functionName": "foo", "ranges": [{"startOffset": 2, "endOffset": 5, "count": 3}]},
            ]
        },
    )
    s2 = acc.summarize("a.js")
    assert s2["bytes"] == {"covered": 7, "total": 10, "percent": 70.0}, s2
    assert s2["functions"] == {"covered": 1, "total": 2, "percent": 50.0}, s2
    assert s2["uncovered_named_functions"] == ["bar"], s2
    # A count=0 sub-range from a later partial snapshot that was fully covered
    # (and elided into its parent range) in an earlier snapshot stays covered.
    acc.add_snapshot("a.js", {"functions": [{"functionName": "", "ranges": [{"startOffset": 0, "endOffset": 10, "count": 1}, {"startOffset": 0, "endOffset": 2, "count": 0}, {"startOffset": 5, "endOffset": 8, "count": 0}]}]})
    s3 = acc.summarize("a.js")
    assert s3["blocks"]["covered"] == s2["blocks"]["covered"] + 1, (s2["blocks"], s3["blocks"])

    # 2. llvm-cov aggregation excludes external & non-src files and tracks uninstrumented src.
    with tempfile.TemporaryDirectory() as td:
        tr = pathlib.Path(td).resolve()
        (tr / "crates/libimg-core/src").mkdir(parents=True)
        (tr / "crates/libimg-core/src/a.rs").write_text("", encoding="utf-8")
        (tr / "crates/libimg-core/src/b.rs").write_text("", encoding="utf-8")
        (tr / "crates/libimg-core/tests").mkdir(parents=True)
        (tr / "crates/libimg-core/tests/t.rs").write_text("", encoding="utf-8")
        agg = aggregate_llvm_cov(
            {
                "data": [
                    {
                        "files": [
                            {
                                "filename": str(tr / "crates/libimg-core/src/a.rs"),
                                "summary": {
                                    "lines": {"covered": 8, "count": 10},
                                    "functions": {"covered": 1, "count": 2},
                                    "regions": {"covered": 3, "count": 4},
                                },
                            },
                            {"filename": str(tr / "crates/libimg-core/tests/t.rs"), "summary": {}},
                            {"filename": "/nonexistent/ext/lib.rs", "summary": {}},
                        ]
                    }
                ]
            },
            tr,
            {"libimg-core": tr / "crates/libimg-core"},
        )
        assert agg["excluded_external_files"] == 1 and agg["excluded_non_src_files"] == 1, agg
        assert agg["crates"]["libimg-core"]["lines"]["percent"] == 80.0, agg
        assert agg["crates"]["libimg-core"]["uninstrumented_src_files"] == ["crates/libimg-core/src/b.rs"], agg

    # 3. Mutants outcomes parser.
    mp = parse_mutants_outcomes(
        {
            "outcomes": [
                {"scenario": "Baseline", "summary": "Success"},
                {"scenario": {"Mutant": {"file": "crates/x.rs", "span": {"start": {"line": 1}}, "function": {"function_name": "f"}, "replacement": "0"}}, "summary": "CaughtMutant"},
                {"scenario": {"Mutant": {"file": "crates/x.rs", "span": {"start": {"line": 2}}, "function": {"function_name": "g"}, "replacement": "1"}}, "summary": "MissedMutant"},
                {"scenario": {"Mutant": {"file": "crates/x.rs"}}, "summary": "Unviable"},
                {"scenario": {"Mutant": {"file": "crates/x.rs"}}, "summary": "Timeout"},
            ]
        }
    )
    assert mp["total"] == 4 and mp["viable"] == 3 and mp["kill_rate"]["percent"] == 33.33, mp
    assert mp["kill_rate_excl_timeout"]["percent"] == 50.0, mp

    # 4. Repo-backed parsers: pages.yml heredocs, clap AST, MCP tools, wasm_bindgen.
    hd = extract_pages_heredocs((root / ".github/workflows/pages.yml").read_text(encoding="utf-8"))
    for req in ("index.html", "landing.css", "landing.js", "api/index.html", "api/redirect.js"):
        assert req in hd and hd[req].strip(), req
    img_spec = parse_clap_source((root / "crates/libimg-agent/src/main.rs").read_text(encoding="utf-8"), "Cli", "Commands")
    assert "probe" in img_spec["subcommands"] and "info" in img_spec["subcommands"]["probe"]["aliases"]
    assert len(img_spec["subcommands"]) >= 12, sorted(img_spec["subcommands"])
    bench_spec = parse_clap_source((root / "crates/libimg-bench/src/main.rs").read_text(encoding="utf-8"), "Cli", "TopCommand")
    assert "ai" in bench_spec["subcommands"] and bench_spec["subcommands"]["ai"]["feature"] == "ai"
    assert len(parse_mcp_tools_static((root / "crates/libimg-agent/src/mcp.rs").read_text(encoding="utf-8"))) >= 10
    wb = parse_wasm_bindgen_surface(root)
    assert any(b["id"] == "WasmEngine.decode_to_rgba8" for b in wb) and any(b["id"] == "decode_frames" for b in wb)

    # 5. CLI invocation extractor ignores comments, bash/node, and assertion strings.
    synth = """
    // Command::new(bin).arg("--fake")
    assert!(msg.contains("--not-called"));
    let _ = Command::new("bash").arg("--ignored").output();
    let _ = img_cmd().env("IMG_AGENT", "1").args(["probe", "--exif"]).output();
    let _ = run_cli(&["geometry", "-o", "out.png", "--rotate", "5"]);
    """
    invs = _extract_cli_invocations(synth, ("run_cli",))
    assert len(invs) == 2, invs
    assert invs[0]["envs"] == {"IMG_AGENT": "1"} and "--exif" in invs[0]["args"]
    assert "--json" in invs[1]["args"] and "--rotate" in invs[1]["args"]
    env_synth = """
    for (primary, legacy, val) in [("IMG_MAX_MEM", "LIBIMG_MAX_MEM", "64M")] {
        let _ = img_cmd().env(primary, val).env(legacy, val).arg("probe").output();
    }
    """
    env_invs = _extract_cli_invocations(env_synth)
    assert any(i["envs"].get("IMG_MAX_MEM") and i["envs"].get("LIBIMG_MAX_MEM") for i in env_invs), env_invs
    dpkgs, dfiles = extract_diff_crate_files(
        "+++ b/crates/libimg-core/src/budget.rs\n+++ b/crates/libimg-ffi/tests/c_api_test.rs\n+++ b/README.md\n"
    )
    assert dpkgs == ["libimg-core"] and dfiles == ["crates/libimg-core/src/budget.rs"], (dpkgs, dfiles)

    # 6. Ratchet check & Markdown summary.
    fails = evaluate_ratchet(
        {"mutants": {"status": "pass", "scope": "core_slice", "kill_rate": {"percent": 49.9, "covered": 1, "total": 2}}},
        {"mutants": {"kill_rate_pct": 50.0}},
    )
    assert len(fails) == 1 and "49.90% < floor 50.00%" in fails[0], fails
    zero_m = metric_obj(0, 0)
    assert zero_m["percent"] == 100.0
    zero_fails = evaluate_ratchet(
        {
            "code": {
                "status": "pass",
                "workspace_total": {"lines": zero_m, "functions": zero_m, "regions": zero_m},
                "library_total": {"lines": zero_m, "functions": zero_m, "regions": zero_m},
                "cli_total": {"lines": zero_m, "functions": zero_m, "regions": zero_m},
                "crates": {"libimg-core": {"lines": zero_m, "functions": zero_m, "regions": zero_m}},
            },
            "mutants": {"status": "pass", "scope": "core_slice", "kill_rate": zero_m},
            "ui": {
                "status": "pass",
                "v8_coverage": {"site_total": {"bytes": zero_m, "blocks": zero_m, "functions": zero_m}, "scripts": {}},
                "dom_surface": {"total": zero_m, "categories": {"routes": zero_m, "themes": zero_m, "viewports": zero_m, "details": zero_m}},
            },
            "variants": {
                "status": "pass",
                "proptest_suites": [],
                "matrices": {k: zero_m for k in ("sample_types", "channel_layouts", "pixel_presets", "codec_formats", "raw_vendor_formats")},
                "execution": {"summary": zero_m},
            },
        },
        {
            "code": {"crates": {"libimg-core": {"lines": 80.0}}},
            "mutants": {"kill_rate_pct": 30.0},
            "ui": {"site_js_bytes": 90.0, "dom_surface_total": 99.0},
            "variants": {"execution_pct": 100.0},
        },
    )
    assert len(zero_fails) == 5 and all("empty denominator (total=0)" in f for f in zero_fails), zero_fails
    assert evaluate_ratchet(
        {"mutants": {"status": "pass", "scope": "diff", "kill_rate": zero_m}},
        {"mutants": {"kill_rate_pct": 30.0}},
    ) == []
    # Live CLI mode must fail closed on missing or empty MCP input_schema_properties; static skips.
    ok_m = metric_obj(1, 1)
    for mcp_extra in ({}, {"input_schema_properties": zero_m}):
        mcp_fails = evaluate_ratchet(
            {
                "cli": {
                    "status": "pass",
                    "mode": "live",
                    "img": {
                        "subcommands": ok_m,
                        "flags": ok_m,
                        "output_modes": {"summary": ok_m},
                        "env_vars": {"summary": ok_m},
                        "mcp": {"tools": ok_m, **mcp_extra},
                    },
                    "libimg_bench": {"subcommands": ok_m, "flags": ok_m},
                }
            },
            {"cli": {"img_mcp_properties": 100.0}},
        )
        assert len(mcp_fails) == 1 and "cli.img.mcp_properties: empty denominator" in mcp_fails[0], mcp_fails
    assert evaluate_ratchet(
        {
            "cli": {
                "status": "pass",
                "mode": "static",
                "img": {
                    "subcommands": ok_m,
                    "flags": ok_m,
                    "output_modes": {"summary": ok_m},
                    "env_vars": {"summary": ok_m},
                    "mcp": {"tools": ok_m},
                },
                "libimg_bench": {"subcommands": ok_m, "flags": ok_m},
            }
        },
        {"cli": {"img_mcp_properties": 100.0}},
    ) == []
    # Ratchet config placed directly under configs/ must be rejected.
    with tempfile.TemporaryDirectory() as td:
        fake_root = pathlib.Path(td)
        bad_ratchet = fake_root / "configs" / "ratchet.toml"
        bad_ratchet.parent.mkdir(parents=True)
        bad_ratchet.write_text(f'schema = "{RATCHET_SCHEMA}"\ntarget = 100.0\n', encoding="utf-8")
        _, cfg_errs = validate_ratchet_and_configs(
            fake_root, bad_ratchet, fake_root / "missing.json", {}, require_baseline=False
        )
        assert any("must not live directly under configs/" in e for e in cfg_errs), cfg_errs
    md = render_summary_md(
        {
            "git_sha": "abcdef123456",
            "overall": "fail",
            "pillars": {"mutants": {"mode": "live", "status": "pass", "scope": "core_slice", "kill_rate": metric_obj(1, 2), "missed": 1, "timeout": 0, "unviable": 0}},
            "ratchet": {"failures": fails},
        }
    )
    assert "Ratchet Failures" in md and "abcdef123456" in md

    # 7. Expanded mutation slice merging & ratchet enforcement.
    m_core = {"mode": "live", "status": "pass", "scope": "core_slice", "kill_rate": metric_obj(9, 10), "caught": 9, "missed": 1, "timeout": 0, "unviable": 0}
    m_sub = {"mode": "live", "status": "pass", "scope": "slice:ir_dag", "package": "libimg-ir", "kill_rate": metric_obj(7, 10), "caught": 7, "missed": 3, "timeout": 0, "unviable": 0}
    m_merged = merge_mutants_pillars(m_sub, m_core)
    assert m_merged["scope"] == "core_slice" and "ir_dag" in m_merged["slices"]
    m_fb = merge_mutants_pillars(dict(m_merged, status="fail"), dict(m_core, status="pass"))
    assert m_fb["status"] == "fail" and "ir_dag" in m_fb["slices"]
    s_fails = evaluate_ratchet({"mutants": m_merged}, {"mutants": {"kill_rate_pct": 85.0, "slices": {"ir_dag": {"kill_rate_pct": 80.0}}}})
    assert len(s_fails) == 1 and "mutants.slices.ir_dag.kill_rate" in s_fails[0], s_fails
    assert "Expanded Mutation Slice" in render_summary_md({"git_sha": "abcdef123456", "overall": "fail", "pillars": {"mutants": m_merged}})

    print("ok: coverage self-test passed (7/7 test groups)")
    return 0


def main(argv: list[str]) -> int:
    (
        repo_root_s,
        scratch_s,
        target_dir_s,
        run_fast_s,
        run_code_s,
        run_cli_s,
        run_ui_s,
        run_fuzz_s,
        run_mutants_s,
        mutants_full_s,
        mutants_diff,
        mutants_slice,
        mutants_jobs,
        run_variants_s,
        json_out_s,
        check_s,
        self_test_s,
        out_path_s,
        summary_md_s,
        toolchain,
        ratchet_s,
        baseline_s,
        *merge_files,
    ) = argv

    root = pathlib.Path(repo_root_s).resolve()
    if self_test_s == "1":
        return run_self_test(root)

    scratch = pathlib.Path(scratch_s).resolve()
    target_dir = pathlib.Path(target_dir_s).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    run_fast = run_fast_s == "1"
    run_code = run_code_s == "1"
    run_cli = run_cli_s == "1"
    run_ui = run_ui_s == "1"
    run_fuzz = run_fuzz_s == "1"
    run_mutants = run_mutants_s == "1"
    mutants_full = mutants_full_s == "1"
    run_variants = run_variants_s == "1"
    json_out = json_out_s == "1"
    check_ratchet = check_s == "1"

    ratchet_path = pathlib.Path(ratchet_s)
    if not ratchet_path.is_absolute():
        ratchet_path = root / ratchet_path
    baseline_path = pathlib.Path(baseline_s)
    if not baseline_path.is_absolute():
        baseline_path = root / baseline_path

    members = load_workspace_members(root)
    tools = detect_tools(root, toolchain)
    rc_sha, sha_out, _ = run_cmd(["git", "rev-parse", "HEAD"], root, timeout=10)
    git_sha = sha_out.strip() if rc_sha == 0 else "unknown"

    pillars: dict[str, Any] = {}
    config_errors: list[str] = []
    ratchet: dict[str, Any] | None = None

    if ratchet_path.is_file() or run_fast or check_ratchet:
        ratchet, config_errors = validate_ratchet_and_configs(
            root,
            ratchet_path,
            baseline_path,
            members,
            require_baseline=(run_fast and check_ratchet),
        )

    for mf in merge_files:
        mp = pathlib.Path(mf)
        if not mp.is_file():
            print(f"error: --merge file not found: {mf}", file=sys.stderr)
            return 2
        mdata = json.loads(mp.read_text(encoding="utf-8"))
        if mdata.get("schema") != REPORT_SCHEMA:
            print(f"error: --merge file {mf} has unexpected schema {mdata.get('schema')!r}", file=sys.stderr)
            return 2
        for pk, pv in (mdata.get("pillars") or {}).items():
            prev = pillars.get(pk)
            if pk == "mutants" and prev is not None and prev.get("mode") == "live" and pv.get("mode") == "live":
                pillars[pk] = merge_mutants_pillars(prev, pv)
            # Prefer live results over static results when merging.
            elif prev is None or pv.get("mode") == "live" or prev.get("mode") != "live":
                pillars[pk] = pv

    if run_fast:
        pillars["fast_config"] = {
            "status": "fail" if config_errors else "pass",
            "mode": "static",
            "workspace_crates": len(members),
            "errors": config_errors,
        }
        if not run_cli and "cli" not in pillars:
            pillars["cli"], _ = run_cli_pillar(root, scratch, target_dir, toolchain, live=False)
        if not run_ui and "ui" not in pillars:
            pillars["ui"] = inspect_ui_manifest(root)
        if not run_fuzz and "fuzz" not in pillars:
            pillars["fuzz"] = run_fuzz_pillar(root, scratch, target_dir, toolchain, tools, live=False)
        if not run_variants and "variants" not in pillars:
            pillars["variants"] = run_variants_pillar(root, scratch, target_dir, toolchain, tools, live=False)

    bench_bin: pathlib.Path | None = None
    if run_code:
        pillars["code"] = run_code_pillar(root, scratch, target_dir, toolchain, tools, members)
    if run_cli:
        pillars["cli"], bench_bin = run_cli_pillar(root, scratch, target_dir, toolchain, live=True)
    if run_ui:
        pillars["ui"] = run_ui_pillar(root, scratch, target_dir, toolchain, tools, prebuilt_bench=bench_bin)
    if run_fuzz:
        pillars["fuzz"] = run_fuzz_pillar(root, scratch, target_dir, toolchain, tools, live=True)
    if run_mutants:
        pillars["mutants"] = run_mutants_pillar(
            root,
            scratch,
            toolchain,
            tools,
            ratchet or {},
            full=mutants_full,
            diff_path=mutants_diff,
            jobs_override=mutants_jobs,
            slice_name=mutants_slice,
        )
    if run_variants:
        pillars["variants"] = run_variants_pillar(root, scratch, target_dir, toolchain, tools, live=True)

    ratchet_failures: list[str] = []
    if check_ratchet:
        ratchet_failures.extend(config_errors)
        if ratchet is not None:
            ratchet_failures.extend(evaluate_ratchet(pillars, ratchet, strict_tools=True))

    any_pillar_fail = any(p.get("status") == "fail" for p in pillars.values())
    any_pillar_skip = any(p.get("status") == "skip" for p in pillars.values())
    if any_pillar_fail or ratchet_failures:
        overall = "fail"
    elif any_pillar_skip:
        overall = "warn"
    else:
        overall = "pass"

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha,
        "overall": overall,
        "target_pct": 100.0,
        "tools": tools,
        "pillars": pillars,
        "ratchet": {
            "checked": check_ratchet,
            "config": sanitize_text(str(ratchet_path), root),
            "failures": ratchet_failures,
        },
    }

    encoded = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if out_path_s:
        op = pathlib.Path(out_path_s)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(encoded, encoding="utf-8")

    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_md_s or gh_summary:
        md = render_summary_md(report)
        written_resolved: pathlib.Path | None = None
        if summary_md_s:
            sp = pathlib.Path(summary_md_s)
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp_res = sp.resolve()
            if gh_summary and sp_res == pathlib.Path(gh_summary).resolve():
                with sp.open("a", encoding="utf-8") as fh:
                    fh.write(md)
            else:
                sp.write_text(md, encoding="utf-8")
            written_resolved = sp_res
        if gh_summary:
            gp = pathlib.Path(gh_summary)
            if written_resolved is None or gp.resolve() != written_resolved:
                gp.parent.mkdir(parents=True, exist_ok=True)
                with gp.open("a", encoding="utf-8") as fh:
                    fh.write(md)

    if json_out:
        sys.stdout.write(encoded)
    else:
        sys.stdout.write(render_summary_md(report))

    return 1 if overall == "fail" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
PY
