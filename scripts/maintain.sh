#!/usr/bin/env bash
# Deterministic, idempotent, zero-side-effect maintenance health check for libimg.
# See MAINTENANCE.md for the full Fixed-Point Maintenance Flywheel contract.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODE="fast"
MODE_SET=0
JSON_OUT=0
OFFLINE=0
DRY_RUN=0
SELF_TEST=0
REPO="libimg/libimg"
BRANCH="main"
TOOLCHAINS="1.93.0,1.101.0"
TARGET_DIR=""

print_usage() {
  cat <<'EOF'
Usage:
  scripts/maintain.sh [--fast | --full] [--json] [--offline]
                      [--repo OWNER/REPO] [--branch BRANCH]
                      [--toolchains CSV] [--target-dir DIR]
                      [--dry-run] [--self-test] [-h | --help]

Runs deterministic, read-only health checks for the libimg maintenance flywheel
from the repository root without modifying tracked files or Cargo.lock.

Modes:
  --fast            Lightweight poll mode (default; no Cargo compilation):
                    GitHub CI/Pages status, GitHub issue/PR intake, clean-room
                    self-test + scan, test-subset partition, fast coverage
                    ratchet & manifest check, cargo fmt,
                    wasm-bindgen CI pin, LIBRARIES.toml schema, read-only
                    SQLite quick_check + docs/benchmarks.md & README parity,
                    relative Markdown links,
                    and cross-crate unsafe/allow/unwrap hygiene scan.
  --full            Everything in --fast (with full SQLite integrity_check and
                    check-cleanroom --check-cargo-tree), plus per-toolchain
                    clippy, libimg-py/libimg-wasm checks, rustdoc -D warnings,
                    standalone fuzz/plugins clippy, and the canonical 12/12
                    WASM Brotli-9 footprint matrix (2 toolchains x 2 profiles x
                    3 feature profiles, enforcing H7 caps and rustc 1.101.0
                    full_raw_hdr wasm-release < 900,000 B).

Options:
  --json            Emit a single JSON object (libimg.maintain@v1).
  --offline         Skip GitHub CLI (gh) network queries (marked as skip).
  --repo REPO       GitHub repository slug (default: libimg/libimg).
  --branch BRANCH   GitHub branch to inspect for CI/Pages (default: main).
  --toolchains CSV  Comma-separated rustup toolchains for --full
                    (default: 1.93.0,1.101.0).
  --target-dir DIR  Persistent Cargo target root for --full (recommended
                    outside the repo). Defaults to a temporary directory
                    deleted automatically on exit.
  --dry-run         Print the ordered check plan without executing checks.
  --self-test       Run built-in unit tests for the embedded scanners/rules.
  -h, --help        Show this help message and exit.

Exit codes:
  0  All executed checks passed (warnings such as in-progress CI and skipped
     offline checks still exit 0; inspect `overall` and `intake`).
  1  One or more checks failed.
  2  Invalid CLI usage or missing Python 3.11+.
EOF
}

require_value() {
  local flag="$1"
  local remaining="$2"
  if [[ "${remaining}" -lt 2 ]]; then
    echo "error: ${flag} requires a value" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast)
      if [[ "${MODE_SET}" -eq 1 && "${MODE}" != "fast" ]]; then
        echo "error: --fast and --full are mutually exclusive" >&2
        exit 2
      fi
      MODE="fast"
      MODE_SET=1
      shift
      ;;
    --full)
      if [[ "${MODE_SET}" -eq 1 && "${MODE}" != "full" ]]; then
        echo "error: --fast and --full are mutually exclusive" >&2
        exit 2
      fi
      MODE="full"
      MODE_SET=1
      shift
      ;;
    --json)
      JSON_OUT=1
      shift
      ;;
    --offline)
      OFFLINE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    --repo)
      require_value "$1" "$#"
      REPO="$2"
      shift 2
      ;;
    --branch)
      require_value "$1" "$#"
      BRANCH="$2"
      shift 2
      ;;
    --toolchains)
      require_value "$1" "$#"
      TOOLCHAINS="$2"
      shift 2
      ;;
    --target-dir)
      require_value "$1" "$#"
      if [[ -z "$2" ]]; then
        echo "error: --target-dir must not be empty" >&2
        exit 2
      fi
      TARGET_DIR="$2"
      shift 2
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      echo "error: unknown option '$1' (run with --help for usage)" >&2
      exit 2
      ;;
  esac
done

if [[ ! "${REPO}" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]]; then
  echo "error: --repo must be formatted as OWNER/REPO (got '${REPO}')" >&2
  exit 2
fi
if [[ -z "${BRANCH}" || "${BRANCH}" == -* || "${BRANCH}" == *\\* || "${BRANCH}" == *..* ]]; then
  echo "error: --branch must be a non-empty branch name without leading '-', '..', or '\\' (got '${BRANCH}')" >&2
  exit 2
fi
if [[ -z "${TOOLCHAINS}" || "${TOOLCHAINS}" == -* ]]; then
  echo "error: --toolchains must be non-empty and must not start with '-' (got '${TOOLCHAINS}')" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "error: required interpreter '${PYTHON_BIN}' not found on PATH" >&2
  exit 2
fi

SCRATCH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/libimg-maintain.XXXXXX")"
cleanup() {
  rm -rf -- "${SCRATCH_DIR}"
}
trap cleanup EXIT

EFFECTIVE_TARGET_DIR="${TARGET_DIR:-${SCRATCH_DIR}/target}"

"${PYTHON_BIN}" - \
  "${REPO_ROOT}" \
  "${MODE}" \
  "${JSON_OUT}" \
  "${OFFLINE}" \
  "${DRY_RUN}" \
  "${SELF_TEST}" \
  "${REPO}" \
  "${BRANCH}" \
  "${TOOLCHAINS}" \
  "${EFFECTIVE_TARGET_DIR}" \
  "${SCRATCH_DIR}" <<'PY'
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any

if sys.version_info < (3, 11):
    print(
        f"error: Python 3.11+ is required (found {sys.version.split()[0]})",
        file=sys.stderr,
    )
    sys.exit(2)

import tomllib

SCHEMA = "libimg.maintain@v1"
TOOLCHAIN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
REQUIRED_WORKFLOWS = (
    "CI",
    "Coverage & Assurance",
    "Deploy Docs and Benchmark Dashboard to GitHub Pages",
    "Release",
)
CI_BRANCH_EVENTS = frozenset({"push", "workflow_dispatch", "schedule"})
GH_TIMEOUT_SECS = 30

# Crates intentionally allowed to override [workspace.lints.rust] unsafe_code = "forbid":
# isolated SIMD kernels plus the C-ABI and PyO3/PEP 3118 FFI boundary crates.
UNSAFE_ALLOWED_CRATES = frozenset({"libimg-simd", "libimg-ffi", "libimg-py"})
UNSAFE_BOUNDARY_ATTRS = (
    "#![deny(unsafe_op_in_unsafe_fn)]",
    "#![forbid(clippy::undocumented_unsafe_blocks)]",
)

# Workspace-root clippy and rustdoc command matrices (kept in parity with
# .github/workflows/ci.yml; standalone --manifest-path crates run in fuzz_plugins_<tc>).
CLIPPY_PROFILES: tuple[tuple[str, ...], ...] = (
    ("--workspace",),
    ("-p", "libimg-ai", "--all-features"),
    ("-p", "libimg", "--features", "ai,wgpu,simd,parallel"),
    ("-p", "libimg-bench", "--features", "ai"),
)
RUSTDOC_PROFILES: tuple[tuple[str, ...], ...] = (
    ("-p", "libimg", "-p", "libimg-ffi", "-p", "libimg-py"),
    ("-p", "libimg-ai", "--all-features"),
)

WASM_PROFILES = ("release", "wasm-release")
WASM_FEATURES = ("minimal", "web_default", "full_raw_hdr")
WASM_H7_CAPS = {
    "minimal": 256_000,
    "web_default": 614_400,
    "full_raw_hdr": 1_572_864,
}
# Tightened post-M25/M26 ratchet (strictly less than 900,000 B Brotli q9).
WASM_STRICT_LT_CAPS = {
    ("1.101.0", "wasm-release", "full_raw_hdr"): 900_000,
}

LIB_REQUIRED_KEYS = frozenset(
    {
        "id",
        "name",
        "category",
        "role",
        "upstream_license",
        "releases_url",
        "benchmarked_version",
        "methodology",
        "sota_categories",
        "cadence",
        "last_checked",
        "watch_focus",
    }
)
LIB_CATEGORIES = frozenset(
    {"codecs", "jxl", "raw", "color_science", "pipeline", "metadata", "architecture"}
)
LIB_ROLES = frozenset({"benchmark_oracle", "parity_oracle", "ecosystem_watch"})
LIB_METHODOLOGIES = frozenset({"in_process", "cli_subprocess", "docs_only"})
LIB_CADENCES = frozenset({"weekly", "biweekly", "monthly"})
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

BLOCKED_INTAKE_LABELS = frozenset({"needs-human", "needs-repro"})


def sanitize_single_line(text: str, max_len: int = 120) -> str:
    cleaned = "".join(ch if ch.isprintable() else " " for ch in text)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def tail_lines(text: str, limit: int = 12) -> str:
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[-limit:])


def run_cmd(
    cmd: list[str],
    cwd: pathlib.Path,
    *,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s: {' '.join(cmd)}"


def _match_rust_char_literal(src: str, i: int) -> int | None:
    """Return index past closing quote if src[i:] starts a Rust char/byte literal."""
    n = len(src)
    if i + 2 >= n or src[i] != "'":
        return None
    if src[i + 1] == "\\":
        j = i + 2
        if j >= n:
            return None
        esc = src[j]
        if esc == "x":
            end = j + 3
            return end + 1 if end < n and src[end] == "'" else None
        if esc == "u" and j + 1 < n and src[j + 1] == "{":
            close = src.find("}", j + 2)
            if close != -1 and close - (j + 2) <= 12 and close + 1 < n and src[close + 1] == "'":
                return close + 2
            return None
        return j + 2 if j + 1 < n and src[j + 1] == "'" else None
    if src[i + 1] not in ("'", "\n", "\r") and src[i + 2] == "'":
        return i + 3
    return None


def strip_rust_comments_and_literals(src: str) -> str:
    """Strip Rust comments, string/raw-string literals, and char literals (keeping lifetimes)."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            if j == -1:
                break
            out.append("\n")
            i = j + 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
        elif (
            c == "r" or (c in ("b", "c") and i + 1 < n and src[i + 1] == "r")
        ) and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            k = i + (1 if c == "r" else 2)
            hashes = 0
            while k < n and src[k] == "#":
                hashes += 1
                k += 1
            if k < n and src[k] == '"':
                end_pat = '"' + "#" * hashes
                j = src.find(end_pat, k + 1)
                if j == -1:
                    break
                out.append('""' + "\n" * src[k:j].count("\n"))
                i = j + len(end_pat)
            else:
                out.append(c)
                i += 1
        elif c == '"':
            i += 1
            while i < n and src[i] != '"':
                if src[i] == "\\" and i + 1 < n:
                    if src[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append('""')
            i += 1
        elif c == "'":
            end = _match_rust_char_literal(src, i)
            if end is not None:
                out.append("'_'")
                i = end
            else:
                out.append(c)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _find_matching(code: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = start
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _split_top_level_commas(expr: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(expr[start:idx].strip())
            start = idx + 1
    tail = expr[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _cfg_requires_test(expr: str) -> bool:
    expr = expr.strip()
    if expr == "test":
        return True
    m = re.match(r"^all\s*\(", expr)
    if m:
        open_idx = m.end() - 1
        close_idx = _find_matching(expr, open_idx, "(", ")")
        if close_idx == len(expr) - 1:
            return any(
                _cfg_requires_test(part)
                for part in _split_top_level_commas(expr[open_idx + 1 : close_idx])
            )
    return False


def strip_cfg_test_items(code: str) -> str:
    """Remove items gated by #[cfg(test)] or #[cfg(all(..., test, ...))]."""
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        idx = code.find("#[", i)
        if idx == -1:
            out.append(code[i:])
            break
        # Collect the full contiguous run of outer attributes attached to one item
        # so attributes placed before #[cfg(test)] (e.g. #[allow(...)]) are dropped
        # together with the item, while inner #![...] attributes stay untouched.
        j = idx
        is_test_cfg = False
        unclosed = False
        while j < n:
            k = j
            while k < n and code[k].isspace():
                k += 1
            if code[k : k + 2] != "#[":
                break
            close_attr = _find_matching(code, k + 1, "[", "]")
            if close_attr == -1:
                unclosed = True
                break
            inner = code[k + 2 : close_attr].strip()
            m = re.match(r"^cfg\s*\(", inner)
            if m:
                open_p = m.end() - 1
                close_p = _find_matching(inner, open_p, "(", ")")
                if close_p == len(inner) - 1 and _cfg_requires_test(inner[open_p + 1 : close_p]):
                    is_test_cfg = True
            j = close_attr + 1
        if unclosed:
            if is_test_cfg:
                out.append(code[i:idx])
                out.append("\n" * code[idx:n].count("\n"))
            else:
                out.append(code[i:])
            break
        if not is_test_cfg:
            out.append(code[i:j])
            i = j
            continue

        out.append(code[i:idx])
        # Advance to the item's terminating ';' or matching '{ ... }' body,
        # ignoring ';' inside array types such as `fn f(x: [u8; 4]) { ... }`.
        nest = 0
        while j < n:
            ch = code[j]
            if ch in "([":
                nest += 1
            elif ch in ")]" and nest > 0:
                nest -= 1
            elif nest == 0 and ch in "{;":
                break
            j += 1
        if j < n and code[j] == ";":
            end = j + 1
        elif j < n and code[j] == "{":
            close_b = _find_matching(code, j, "{", "}")
            end = close_b + 1 if close_b != -1 else n
            # Handle `use foo::{a, b};` or `let x = S { ... };` terminated by ';'.
            k = end
            while k < n and code[k].isspace():
                k += 1
            if k < n and code[k] == ";":
                end = k + 1
        else:
            end = n
        out.append("\n" * code[idx:end].count("\n"))
        i = end
    return "".join(out)


def classify_ci_runs(
    runs: list[dict[str, Any]],
    required_workflows: tuple[str, ...] = REQUIRED_WORKFLOWS,
) -> tuple[str, bool, list[dict[str, Any]], list[str]]:
    """Classify the latest branch run for each required workflow."""
    filtered = [r for r in runs if r.get("event") in CI_BRANCH_EVENTS]
    filtered.sort(
        key=lambda r: (str(r.get("createdAt") or ""), int(r.get("databaseId") or 0)),
        reverse=True,
    )
    latest_by_wf: dict[str, dict[str, Any]] = {}
    for run in filtered:
        wf = str(run.get("workflowName") or "")
        if wf in required_workflows and wf not in latest_by_wf:
            latest_by_wf[wf] = run

    statuses: list[dict[str, Any]] = []
    problems: list[str] = []
    pending = False
    failed = False

    for wf in required_workflows:
        run = latest_by_wf.get(wf)
        if run is None:
            failed = True
            problems.append(f"missing recent run for workflow '{wf}'")
            statuses.append({"workflow": wf, "state": "missing"})
            continue
        st = str(run.get("status") or "")
        conc = str(run.get("conclusion") or "")
        sha = str(run.get("headSha") or "")
        entry = {
            "workflow": wf,
            "run_id": run.get("databaseId"),
            "status": st,
            "conclusion": conc or None,
            "head_sha": sha,
            "event": run.get("event"),
            "created_at": run.get("createdAt"),
            "url": run.get("url"),
        }
        if st != "completed":
            pending = True
            entry["state"] = "pending"
            problems.append(f"{wf} is {st} ({sha[:12]})")
        elif conc == "success":
            entry["state"] = "pass"
        else:
            failed = True
            entry["state"] = "fail"
            problems.append(f"{wf} concluded '{conc or 'unknown'}' ({sha[:12]})")
        statuses.append(entry)

    overall = "fail" if failed else ("warn" if pending else "pass")
    return overall, pending, statuses, problems


def evaluate_wasm_cap(
    toolchain: str,
    profile: str,
    feature: str,
    brotli_bytes: int,
    db_cap_bytes: int | None = None,
) -> list[str]:
    """Return any cap violation messages for a WASM Brotli-9 artifact."""
    violations: list[str] = []
    if profile == "wasm-release" and feature in WASM_H7_CAPS:
        cap = WASM_H7_CAPS[feature]
        if brotli_bytes > cap:
            violations.append(
                f"{toolchain}/{profile}/{feature}: {brotli_bytes:,} B > H7 cap {cap:,} B"
            )
    if db_cap_bytes is not None and brotli_bytes > db_cap_bytes:
        violations.append(
            f"{toolchain}/{profile}/{feature}: {brotli_bytes:,} B > recorded cap {db_cap_bytes:,} B"
        )
    strict_cap = WASM_STRICT_LT_CAPS.get((toolchain, profile, feature))
    if strict_cap is not None and brotli_bytes >= strict_cap:
        violations.append(
            f"{toolchain}/{profile}/{feature}: {brotli_bytes:,} B >= ratchet cap {strict_cap:,} B"
        )
    return violations


def parse_wasm_input_id(input_id: str) -> tuple[str, str] | None:
    if input_id.endswith("_wasm_release"):
        return input_id[: -len("_wasm_release")], "wasm-release"
    if input_id.endswith("_release"):
        return input_id[: -len("_release")], "release"
    return None


def github_slug(heading: str) -> str:
    # Strip inline markdown link syntax and formatting markers, keeping text.
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
    text = text.replace("`", "").strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"\s", "-", text)
    return text


def _strip_md_fences(text: str) -> str:
    out: list[str] = []
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        m = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence is None:
            if m:
                fence = m.group(1)
                out.append("\n")
            else:
                out.append(line)
        else:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not stripped[len(m.group(1)) :].strip():
                fence = None
            out.append("\n")
    return "".join(out)


def _strip_md_inline_code(text: str) -> str:
    return re.sub(r"(`+)(?:(?!\1).)+?\1", " ", text, flags=re.S)


def _collect_md_anchors(path: pathlib.Path) -> set[str]:
    text = _strip_md_fences(path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    anchors: set[str] = set()
    for line in text.splitlines():
        m = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if not m:
            continue
        slug = github_slug(m.group(1))
        if not slug:
            continue
        seen = counts.get(slug, 0)
        counts[slug] = seen + 1
        anchors.add(slug if seen == 0 else f"{slug}-{seen}")
    return anchors


def check_markdown_links(
    root: pathlib.Path, files: list[pathlib.Path]
) -> tuple[int, list[str]]:
    resolved_root = root.resolve()
    checked = 0
    broken: list[str] = []
    anchor_cache: dict[pathlib.Path, set[str]] = {}
    link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    for path in files:
        if not path.is_file():
            continue
        rel_src = path.relative_to(root).as_posix()
        try:
            resolved_src = path.resolve()
        except (OSError, RuntimeError):
            broken.append(f"{rel_src} (unresolvable source)")
            continue
        if not resolved_src.is_relative_to(resolved_root):
            broken.append(f"{rel_src} (escapes repository root)")
            continue
        body = _strip_md_inline_code(_strip_md_fences(path.read_text(encoding="utf-8")))
        for m in link_re.finditer(body):
            raw = m.group(1).strip()
            if not raw:
                continue
            target = raw.split()[0].strip("<>")
            if target.startswith(("http://", "https://", "mailto:", "data:")):
                continue
            checked += 1
            file_part, sep, frag = target.partition("#")
            try:
                dest = resolved_src if not file_part else (path.parent / file_part).resolve()
            except (OSError, RuntimeError):
                broken.append(f"{rel_src} -> {target} (unresolvable target)")
                continue
            if not dest.is_relative_to(resolved_root):
                broken.append(f"{rel_src} -> {target} (escapes repository root)")
                continue
            if not dest.exists():
                broken.append(f"{rel_src} -> {target} (missing target)")
                continue
            if sep and frag and dest.is_file() and dest.suffix.lower() == ".md":
                anchors = anchor_cache.get(dest)
                if anchors is None:
                    anchors = _collect_md_anchors(dest)
                    anchor_cache[dest] = anchors
                if frag not in anchors:
                    broken.append(f"{rel_src} -> {target} (missing anchor #{frag})")
    return checked, broken


def brotli_q9_size(path: pathlib.Path) -> tuple[int, str]:
    try:
        import brotli  # type: ignore[import-not-found]

        data = path.read_bytes()
        ver = getattr(brotli, "__version__", "unknown")
        return len(brotli.compress(data, quality=9)), f"python-brotli-{ver}"
    except ImportError:
        pass
    cli = shutil.which("brotli")
    if cli is None:
        raise RuntimeError(
            "neither Python 'brotli' module nor 'brotli' CLI is installed"
        )
    proc = subprocess.run(
        [cli, "-q", "9", "-c", str(path)],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"brotli CLI failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace').strip()}")
    return len(proc.stdout), "brotli-cli"


def validate_branch(branch: str) -> str | None:
    """Validate --branch as a safe git branch ref (no leading '-', '..', or '\\')."""
    if (
        not branch
        or branch.startswith(("-", "/"))
        or branch.endswith("/")
        or "\\" in branch
        or ".." in branch
        or "//" in branch
        or "\x00" in branch
    ):
        return f"invalid --branch {branch!r}: must be a valid git branch name without leading '-', '..', or '\\'"
    try:
        proc = subprocess.run(
            ["git", "check-ref-format", f"refs/heads/{branch}"],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", branch):
            return f"invalid --branch {branch!r}: must be a valid git branch name"
        return None
    if proc.returncode != 0:
        return f"invalid --branch {branch!r}: rejected by git check-ref-format"
    return None


def parse_toolchains(raw: str) -> tuple[list[str], str | None]:
    """Parse and validate comma-separated rustup toolchain names for --toolchains."""
    toolchains = [t.strip() for t in raw.split(",") if t.strip()]
    if not toolchains:
        return [], "--toolchains must contain at least one toolchain"
    for tc in toolchains:
        if not TOOLCHAIN_RE.fullmatch(tc) or ".." in tc:
            return (
                [],
                f"invalid toolchain {tc!r} in --toolchains: must match [A-Za-z0-9][A-Za-z0-9._-]* without '..'",
            )
    return toolchains, None


def run_self_test(repo_root: pathlib.Path) -> int:
    # 1. Rust lexer: comments, raw strings, char literals (incl. '"', '{') vs lifetimes.
    sample = r'''
        // unsafe #[allow(dead_code)] .unwrap()
        /* outer /* unsafe */ .unwrap() */
        fn ok<'a>(s: &'a str) -> char {
            let q = '"';
            let b = '{';
            let e = '\'';
            let u = '\u{0022}';
            let msg = "unsafe #[allow(dead_code)] x.unwrap()";
            let raw = r#"unsafe " .unwrap()"#;
            let _ = (s, q, b, e, u, msg, raw);
            'x'
        }
        #[cfg(test)]
        mod tests {
            #[allow(dead_code)]
            fn t() { let _ = Some(1).unwrap(); }
        }
        #[cfg(all(test, not(target_arch = "wasm32")))]
        mod gated_tests {
            fn t() { let _ = Some(2).unwrap(); }
        }
        #[cfg(test)]
        fn arr_helper(x: [u8; 4]) -> [u8; 4] {
            Some(x).unwrap()
        }
        #[allow(dead_code)]
        // comment between leading outer attr and cfg(test)
        #[cfg(test)]
        #[allow(unused)]
        mod leading_attr_tests {
            fn t() { let _ = Some(4).unwrap(); }
        }
        #[cfg(all(not(test), feature = "x"))]
        fn real_prod() {
            let _ = Some(3).unwrap();
        }
    '''
    stripped = strip_rust_comments_and_literals(sample)
    assert not re.search(r"\bunsafe\b", stripped), "false unsafe hit in lexer"
    prod = strip_cfg_test_items(stripped)
    assert not re.search(r"#!?\[\s*allow\s*\(", prod), "false allow hit in cfg(test)"
    assert len(re.findall(r"\.unwrap\s*\(\s*\)", prod)) == 1, "expected only not(test) unwrap"
    assert prod.count("\n") == stripped.count("\n"), "strip_cfg_test_items changed line count"

    keep_sample = (
        "#![allow(dead_code)]\n"
        "#[cfg(test)]\n"
        "mod t1 {}\n"
        "#[allow(dead_code)]\n"
        "fn prod_fn() {}\n"
        "#[cfg(test)]\n"
        "mod t2 {}\n"
    )
    keep_prod = strip_cfg_test_items(strip_rust_comments_and_literals(keep_sample))
    assert len(re.findall(r"#!?\[\s*allow\s*\(", keep_prod)) == 2, keep_prod

    # 2. CI classifier: pass, pending, fail, missing, and ignoring PR events.
    ci_ok = {
        "databaseId": 2,
        "workflowName": "CI",
        "status": "completed",
        "conclusion": "success",
        "headSha": "a" * 40,
        "createdAt": "2026-12-30T07:00:00Z",
        "event": "push",
    }
    cov_ok = dict(
        ci_ok,
        databaseId=4,
        workflowName="Coverage & Assurance",
    )
    pages_ok = dict(
        ci_ok,
        databaseId=3,
        workflowName="Deploy Docs and Benchmark Dashboard to GitHub Pages",
    )
    rel_ok = dict(
        ci_ok,
        databaseId=5,
        workflowName="Release",
    )
    pr_fail = dict(
        ci_ok,
        databaseId=9,
        conclusion="failure",
        createdAt="2026-12-30T08:00:00Z",
        event="pull_request",
    )
    st, pend, _, _ = classify_ci_runs([ci_ok, cov_ok, pages_ok, rel_ok, pr_fail])
    assert (st, pend) == ("pass", False), (st, pend)
    st, pend, _, _ = classify_ci_runs(
        [dict(ci_ok, status="in_progress", conclusion=None), cov_ok, pages_ok, rel_ok]
    )
    assert (st, pend) == ("warn", True), (st, pend)
    st, pend, _, _ = classify_ci_runs(
        [dict(ci_ok, conclusion="failure"), cov_ok, pages_ok, rel_ok]
    )
    assert (st, pend) == ("fail", False), (st, pend)
    st, pend, _, _ = classify_ci_runs([ci_ok, cov_ok, pages_ok])
    assert (st, pend) == ("fail", False), (st, pend)

    # 3. WASM cap evaluator (incl. strict < 900,000 B ratchet on 1.101.0).
    assert evaluate_wasm_cap("1.101.0", "wasm-release", "full_raw_hdr", 899_999) == []
    assert len(evaluate_wasm_cap("1.101.0", "wasm-release", "full_raw_hdr", 900_000)) == 1
    assert evaluate_wasm_cap("1.93.0", "wasm-release", "full_raw_hdr", 911_954) == []
    assert len(evaluate_wasm_cap("1.93.0", "wasm-release", "minimal", 256_001)) == 1
    assert evaluate_wasm_cap("1.101.0", "release", "full_raw_hdr", 2_000_000) == []

    # 4. Markdown link + anchor checker (incl. root containment & symlinks).
    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)
        outside = base / "outside.md"
        outside.write_text("# Secret\n", encoding="utf-8")
        troot = base / "repo"
        troot.mkdir()
        (troot / "b.md").write_text("# Target Section\n", encoding="utf-8")
        (troot / "escape.md").symlink_to(outside)
        (troot / "a.md").write_text(
            "See [ok](b.md#target-section), `[ignored](nope.md)`, [bad](b.md#missing), "
            f"[up](../outside.md#secret), [abs]({outside}), and [sym](escape.md#secret).\n"
            "```md\n[fenced](also_nope.md)\n```\n",
            encoding="utf-8",
        )
        alias_root = base / "repo_alias"
        alias_root.symlink_to(troot)
        checked, broken = check_markdown_links(alias_root, [alias_root / "a.md"])
        assert checked == 5 and len(broken) == 4, (checked, broken)
        assert sum("escapes repository root" in b for b in broken) == 3, broken

    # 5. CLI --branch and --toolchains validation.
    for good_branch in ("main", "maint/issue-1-rename", "release/1.0"):
        assert validate_branch(good_branch) is None, good_branch
    for bad_branch in ("", "-foo", "--help", "../x", "a/../b", "a..b", "a\\b", "/a", "a/", "a//b", "a b", "@{-1}"):
        assert validate_branch(bad_branch) is not None, bad_branch
    tcs, tc_err = parse_toolchains("1.93.0, 1.101.0, nightly-2026-12-01-x86_64-unknown-linux-gnu")
    assert tc_err is None and len(tcs) == 3, (tcs, tc_err)
    for bad_tc in ("", " , ", "-x", "1.93.0,-y", "../tc", "a/b", "a\\b", "1..2", ".hidden", "1.93 0"):
        _, err = parse_toolchains(bad_tc)
        assert err is not None, bad_tc

    # 6. Structured "fail" returns on missing/corrupt TOML and SQLite inputs.
    with tempfile.TemporaryDirectory() as td:
        troot = pathlib.Path(td)
        assert check_wasm_bindgen_pin(troot)[0] == "fail"
        (troot / ".github/workflows").mkdir(parents=True)
        (troot / ".github/workflows/ci.yml").write_text('wb_ver="0.2.130"\n', encoding="utf-8")
        assert check_wasm_bindgen_pin(troot)[0] == "fail"
        (troot / "Cargo.lock").write_text("[[package]\nbroken", encoding="utf-8")
        assert check_wasm_bindgen_pin(troot)[0] == "fail"

        assert check_sqlite_and_readme(troot, full=False)[0] == "fail"
        (troot / "README.md").write_text("# libimg\n", encoding="utf-8")
        assert check_sqlite_and_readme(troot, full=False)[0] == "fail"
        (troot / "docs").mkdir()
        bench_doc = troot / "docs/benchmarks.md"
        bench_doc.write_text("# Benchmarks\n", encoding="utf-8")
        assert check_sqlite_and_readme(troot, full=False)[0] == "fail"
        (troot / "data").mkdir()
        db = troot / "data/benchmarks.sqlite"
        db.write_bytes(b"not a sqlite database")
        assert check_sqlite_and_readme(troot, full=False)[0] == "fail"
        db.unlink()
        sqlite3.connect(db).close()
        assert check_sqlite_and_readme(troot, full=False)[0] == "fail"
        con = sqlite3.connect(db)
        try:
            con.executescript(
                """
                CREATE TABLE runs (run_id TEXT);
                CREATE TABLE trials (trial_id TEXT);
                CREATE TABLE results (result_id TEXT);
                CREATE TABLE sota_results (
                    run_id TEXT,
                    category TEXT,
                    input_id TEXT,
                    engine_version TEXT,
                    wasm_raw_bytes INTEGER,
                    wasm_brotli_bytes INTEGER,
                    wasm_cap_bytes INTEGER
                );
                INSERT INTO runs VALUES ('run-test-sota-1');
                INSERT INTO sota_results VALUES (
                    'run-test-sota-1', 'wasm_bundle', 'minimal_wasm_release',
                    '1.93.0', 500000, 150000, 256000
                );
                """
            )
            con.commit()
        finally:
            con.close()
        st, _, det, _ = check_sqlite_and_readme(troot, full=False)
        assert st == "fail" and len(det["errors"]) == 4, (st, det)
        bench_doc.write_text(
            "# Benchmarks\n\n[README](../README.md)\n\nrun-test-sota-1\n\n"
            "| `minimal_wasm_release` | `rustc 1.93.0` | 500,000 | 150,000 | 256,000 |\n",
            encoding="utf-8",
        )
        (troot / "README.md").write_text(
            "# libimg\n\n`docs/benchmarks.md` only in code\n",
            encoding="utf-8",
        )
        st, _, det, _ = check_sqlite_and_readme(troot, full=False)
        assert st == "fail" and len(det["errors"]) == 2, (st, det)
        (troot / "README.md").write_text(
            "# libimg\n\n- [`docs/benchmarks.md`](docs/benchmarks.md)\n"
            "- <https://libimg.github.io/libimg/bench/>\n",
            encoding="utf-8",
        )
        st, _, det, _ = check_sqlite_and_readme(troot, full=False)
        assert st == "pass" and det["wasm_rows_checked"] == 1, (st, det)
        assert check_doc_links(troot)[0] == "pass", check_doc_links(troot)
        bench_doc.write_text(
            bench_doc.read_text(encoding="utf-8") + "\n[broken](../missing.md)\n",
            encoding="utf-8",
        )
        dl_st, _, dl_det = check_doc_links(troot)
        assert dl_st == "fail" and any("docs/benchmarks.md" in e for e in dl_det["errors"]), dl_det

    # 7. Full-mode clippy/rustdoc command matrix & CI parity (12 + 4*N + 1 steps).
    synth_ci = (
        "      - run: cargo clippy --locked --workspace --all-targets -- -D warnings\n"
        "        # cargo clippy --locked -p ignored\n"
        "          cargo clippy --locked --manifest-path fuzz/Cargo.toml --all-targets -- -D warnings\n"
        "          cargo clippy --locked --manifest-path=plugins/p/Cargo.toml --all-targets -- -D warnings\n"
        "          cargo clippy --locked -p extra --all-targets -- -D warnings # trailing note\n"
    )
    assert extract_ci_workspace_cargo_cmds(synth_ci, "clippy") == [
        ["cargo", "clippy", "--locked", "--workspace", "--all-targets", "--", "-D", "warnings"],
        ["cargo", "clippy", "--locked", "-p", "extra", "--all-targets", "--", "-D", "warnings"],
    ]
    ci_text = (repo_root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    c_cmds = clippy_commands("1.93.0")
    d_cmds = rustdoc_commands("1.93.0")
    for cmd in c_cmds + d_cmds:
        assert cmd[:2] == ["cargo", "+1.93.0"] and "--offline" in cmd and "--locked" in cmd, cmd
    for cmd in d_cmds:
        if any(pkg in cmd for pkg in ("libimg", "libimg-ffi", "libimg-py")):
            assert "--all-features" not in cmd, cmd

    def _strip_local(cmds: list[list[str]]) -> list[list[str]]:
        return [[t for t in c if t not in ("+1.93.0", "--offline")] for c in cmds]

    ci_clippy = extract_ci_workspace_cargo_cmds(ci_text, "clippy")
    ci_doc = extract_ci_workspace_cargo_cmds(ci_text, "doc")
    assert _strip_local(c_cmds) == ci_clippy, (_strip_local(c_cmds), ci_clippy)
    assert _strip_local(d_cmds) == ci_doc, (_strip_local(d_cmds), ci_doc)
    for tcs in (["1.93.0"], ["1.93.0", "1.101.0"]):
        plan = build_plan(repo_root, "full", False, "libimg/libimg", "main", tcs)
        assert len(plan) == 12 + 4 * len(tcs) + 1, (tcs, len(plan))
        by_name = {s["name"]: s["action"] for s in plan}
        assert "coverage_fast" in by_name, by_name
        for tc in tcs:
            for prof in CLIPPY_PROFILES:
                assert " ".join(prof) in by_name[f"clippy_{tc}"], (prof, by_name[f"clippy_{tc}"])
            for prof in RUSTDOC_PROFILES:
                assert " ".join(prof) in by_name[f"rustdoc_{tc}"], (prof, by_name[f"rustdoc_{tc}"])

    print("ok: maintain self-test passed (7/7 test groups)")
    return 0


def clippy_commands(tc: str) -> list[list[str]]:
    return [
        [
            "cargo",
            f"+{tc}",
            "clippy",
            "--offline",
            "--locked",
            *prof,
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ]
        for prof in CLIPPY_PROFILES
    ]


def rustdoc_commands(tc: str) -> list[list[str]]:
    return [
        ["cargo", f"+{tc}", "doc", "--offline", "--locked", "--no-deps", *prof]
        for prof in RUSTDOC_PROFILES
    ]


def extract_ci_workspace_cargo_cmds(ci_text: str, subcmd: str) -> list[list[str]]:
    """Extract workspace-root `cargo <subcmd>` invocations from ci.yml (ignoring --manifest-path)."""
    cmds: list[list[str]] = []
    pat = re.compile(rf"^\s*(?:-\s*)?(?:run:\s*)?(cargo\s+{re.escape(subcmd)}\b.*)$")
    for raw in ci_text.splitlines():
        m = pat.match(raw)
        if not m:
            continue
        tokens = shlex.split(m.group(1), comments=True)
        if any(t == "--manifest-path" or t.startswith("--manifest-path=") for t in tokens):
            continue
        cmds.append(tokens)
    return cmds


def discover_plugin_manifests(root: pathlib.Path) -> list[pathlib.Path]:
    pdir = root / "plugins"
    if not pdir.is_dir():
        return []
    return sorted(pdir.glob("*/Cargo.toml"))


def build_plan(
    root: pathlib.Path,
    mode: str,
    offline: bool,
    repo: str,
    branch: str,
    toolchains: list[str],
) -> list[dict[str, str]]:
    plugins = [p.relative_to(root).as_posix() for p in discover_plugin_manifests(root)]
    plan: list[dict[str, str]] = [
        {
            "name": "github_ci",
            "action": "skip (--offline)"
            if offline
            else f"gh run list --repo {repo} --branch {branch} --limit 30",
        },
        {
            "name": "github_intake",
            "action": "skip (--offline)"
            if offline
            else f"gh issue list (open + 20 recent closed) & gh pr list (open) --repo {repo}",
        },
        {"name": "cleanroom_self_test", "action": "./scripts/check-cleanroom --self-test"},
        {
            "name": "cleanroom",
            "action": "./scripts/check-cleanroom --check-cargo-tree"
            if mode == "full"
            else "./scripts/check-cleanroom",
        },
        {"name": "test_subset", "action": "./scripts/test-subset --check"},
        {"name": "coverage_fast", "action": "./scripts/coverage.sh --fast --check --json"},
        {
            "name": "cargo_fmt",
            "action": "cargo fmt --all -- --check (workspace, fuzz/Cargo.toml, "
            + ", ".join(plugins)
            + ")",
        },
        {
            "name": "wasm_bindgen_pin",
            "action": "compare .github/workflows/ci.yml wb_ver vs Cargo.lock wasm-bindgen",
        },
        {
            "name": "libraries_toml",
            "action": "validate specs/maintainer/LIBRARIES.toml schema and required fields",
        },
        {
            "name": "sqlite_and_readme",
            "action": (
                "read-only data/benchmarks.sqlite "
                + ("integrity_check" if mode == "full" else "quick_check")
                + " + FK/journal/freelist + docs/benchmarks.md latest SOTA & WASM table parity"
                + " + README.md benchmark links"
            ),
        },
        {
            "name": "doc_links",
            "action": "verify relative Markdown links and anchors across root/docs/maintainer docs",
        },
        {
            "name": "hygiene_scan",
            "action": "enforce unsafe confinement & zero prod #[allow]; report prod unwrap/expect/unwrap_or_default/panic counts",
        },
    ]
    if mode == "full":
        clippy_desc = "; ".join(" ".join(p) for p in CLIPPY_PROFILES)
        rustdoc_desc = "; ".join(" ".join(p) for p in RUSTDOC_PROFILES)
        for tc in toolchains:
            plan.extend(
                [
                    {
                        "name": f"clippy_{tc}",
                        "action": (
                            f"cargo +{tc} clippy --offline --locked --all-targets -- -D warnings "
                            f"({clippy_desc})"
                        ),
                    },
                    {
                        "name": f"bindings_{tc}",
                        "action": f"cargo +{tc} check --offline --locked (libimg-py extension-module; libimg-wasm minimal/web_default/full_raw_hdr)",
                    },
                    {
                        "name": f"rustdoc_{tc}",
                        "action": (
                            f"RUSTDOCFLAGS='-D warnings' cargo +{tc} doc --offline --locked "
                            f"--no-deps ({rustdoc_desc})"
                        ),
                    },
                    {
                        "name": f"fuzz_plugins_{tc}",
                        "action": f"cargo +{tc} check/clippy --offline --locked --all-targets -D warnings (fuzz + plugins/*)",
                    },
                ]
            )
        total_cells = len(toolchains) * len(WASM_PROFILES) * len(WASM_FEATURES)
        plan.append(
            {
                "name": "wasm_matrix",
                "action": (
                    f"build {total_cells} libimg-wasm bundles "
                    f"({','.join(toolchains)} x release,wasm-release x minimal,web_default,full_raw_hdr) "
                    "with --remap-path-prefix=<repo>=/libimg and verify Brotli-9 caps"
                ),
            }
        )
    return plan


def check_github_ci(
    root: pathlib.Path, repo: str, branch: str, head_sha: str
) -> tuple[str, str, dict[str, Any]]:
    rc, out, err = run_cmd(
        [
            "gh",
            "run",
            "list",
            "--repo",
            repo,
            "--branch",
            branch,
            "--limit",
            "30",
            "--json",
            "databaseId,workflowName,status,conclusion,headSha,createdAt,event,url",
        ],
        root,
        timeout=GH_TIMEOUT_SECS,
    )
    if rc != 0:
        return "fail", f"gh run list failed (rc={rc})", {"error": tail_lines(err or out)}
    try:
        runs = json.loads(out)
    except json.JSONDecodeError as exc:
        return "fail", f"invalid JSON from gh run list: {exc}", {}
    status, pending, workflows, problems = classify_ci_runs(runs)
    shas = sorted({w["head_sha"][:12] for w in workflows if w.get("head_sha")})
    sha_note = f" (remote {','.join(shas)})" if shas else ""
    if shas and head_sha and head_sha[:12] not in shas:
        sha_note += f" [local HEAD {head_sha[:12]} differs]"
    if problems:
        summary = "; ".join(problems) + sha_note
    else:
        summary = f"{len(workflows)}/{len(REQUIRED_WORKFLOWS)} required workflows green{sha_note}"
    return status, summary, {"pending_ci": pending, "workflows": workflows}


def check_github_intake(
    root: pathlib.Path, repo: str
) -> tuple[str, str, dict[str, Any]]:
    queries = {
        "open_issues": [
            "gh",
            "issue",
            "list",
            "--repo",
            repo,
            "--state",
            "open",
            "--limit",
            "100",
            "--json",
            "number,title,labels,updatedAt,url",
        ],
        "closed_issues": [
            "gh",
            "issue",
            "list",
            "--repo",
            repo,
            "--state",
            "closed",
            "--limit",
            "20",
            "--json",
            "number,title,stateReason,labels,closedAt,url",
        ],
        "open_prs": [
            "gh",
            "pr",
            "list",
            "--repo",
            repo,
            "--state",
            "open",
            "--limit",
            "100",
            "--json",
            "number,title,isDraft,labels,updatedAt,url",
        ],
    }
    parsed: dict[str, list[dict[str, Any]]] = {}
    for key, cmd in queries.items():
        rc, out, err = run_cmd(cmd, root, timeout=GH_TIMEOUT_SECS)
        if rc != 0:
            return (
                "fail",
                f"gh query '{key}' failed (rc={rc})",
                {"error": tail_lines(err or out)},
            )
        try:
            parsed[key] = json.loads(out)
        except json.JSONDecodeError as exc:
            return "fail", f"invalid JSON from gh query '{key}': {exc}", {}

    def label_names(item: dict[str, Any]) -> list[str]:
        return sorted(str(lb.get("name") or "") for lb in item.get("labels") or [])

    open_issues = [
        {
            "number": it.get("number"),
            "title": sanitize_single_line(str(it.get("title") or "")),
            "labels": label_names(it),
            "updated_at": it.get("updatedAt"),
            "url": it.get("url"),
        }
        for it in parsed["open_issues"]
    ]
    actionable = [
        it for it in open_issues if not (set(it["labels"]) & BLOCKED_INTAKE_LABELS)
    ]
    open_prs = [
        {
            "number": it.get("number"),
            "title": sanitize_single_line(str(it.get("title") or "")),
            "is_draft": bool(it.get("isDraft")),
            "labels": label_names(it),
            "updated_at": it.get("updatedAt"),
            "url": it.get("url"),
        }
        for it in parsed["open_prs"]
    ]
    closed_by_reason = {"completed": 0, "not_planned": 0, "duplicate": 0, "other": 0}
    for it in parsed["closed_issues"]:
        reason = str(it.get("stateReason") or "").lower()
        if reason in closed_by_reason:
            closed_by_reason[reason] += 1
        else:
            closed_by_reason["other"] += 1

    details = {
        "untrusted": True,
        "open_issues_count": len(open_issues),
        "actionable_open_issues_count": len(actionable),
        "open_prs_count": len(open_prs),
        "intake_count": len(open_issues) + len(open_prs),
        "actionable_intake_count": len(actionable) + len(open_prs),
        "recent_closed_count": len(parsed["closed_issues"]),
        "recent_closed_by_reason": closed_by_reason,
        "open_issues": open_issues,
        "open_prs": open_prs,
    }
    summary = (
        f"open_issues={len(open_issues)} (actionable={len(actionable)}), "
        f"open_prs={len(open_prs)}, recent_closed={len(parsed['closed_issues'])}"
    )
    return "pass", summary, details


def check_cmd_sequence(
    root: pathlib.Path,
    cmds: list[list[str]],
    *,
    env: dict[str, str] | None = None,
    ok_summary: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    last_out = ""
    for cmd in cmds:
        rc, out, err = run_cmd(cmd, root, env=env)
        if rc != 0:
            return (
                "fail",
                f"failed (rc={rc}): {' '.join(cmd)}",
                {"command": cmd, "exit_code": rc, "output_tail": tail_lines(err or out)},
            )
        last_out = out
    if ok_summary is not None:
        return "pass", ok_summary, {}
    lines = [ln.strip() for ln in last_out.splitlines() if ln.strip()]
    return "pass", (lines[-1] if lines else "ok"), {}


def check_wasm_bindgen_pin(root: pathlib.Path) -> tuple[str, str, dict[str, Any]]:
    try:
        ci_text = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return "fail", f"failed to read .github/workflows/ci.yml: {exc}", {}
    m = re.search(r'^\s*wb_ver="([^"]+)"', ci_text, flags=re.M)
    if not m:
        return "fail", "could not locate wb_ver pin in .github/workflows/ci.yml", {}
    ci_ver = m.group(1)
    try:
        lock = tomllib.loads((root / "Cargo.lock").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return "fail", f"failed to parse Cargo.lock: {exc}", {}
    pkgs = lock.get("package", [])
    if not isinstance(pkgs, list):
        return "fail", "Cargo.lock 'package' must be a list of tables", {}
    lock_vers = sorted(
        {
            str(p["version"])
            for p in pkgs
            if isinstance(p, dict) and p.get("name") == "wasm-bindgen" and "version" in p
        }
    )
    if lock_vers != [ci_ver]:
        return (
            "fail",
            f"Cargo.lock wasm-bindgen {lock_vers} != CI wb_ver {ci_ver}",
            {"ci_version": ci_ver, "lock_versions": lock_vers},
        )
    return "pass", f"wasm-bindgen {ci_ver} matches Cargo.lock and ci.yml", {"version": ci_ver}


def check_libraries_toml(root: pathlib.Path) -> tuple[str, str, dict[str, Any]]:
    path = root / "specs/maintainer/LIBRARIES.toml"
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return "fail", f"failed to parse LIBRARIES.toml: {exc}", {}

    errors: list[str] = []
    if data.get("schema_version") != "libimg.maintainer.libraries.v1":
        errors.append(f"unexpected schema_version: {data.get('schema_version')!r}")
    libs = data.get("libraries")
    if not isinstance(libs, list) or not libs:
        return "fail", "LIBRARIES.toml has no [[libraries]] entries", {}

    seen_ids: set[str] = set()
    for idx, entry in enumerate(libs):
        if not isinstance(entry, dict):
            errors.append(f"entry[{idx}] is not a table")
            continue
        lid = str(entry.get("id") or f"entry[{idx}]")
        missing = sorted(LIB_REQUIRED_KEYS - set(entry.keys()))
        if missing:
            errors.append(f"{lid}: missing keys {missing}")
            continue
        if not entry["id"] or entry["id"] in seen_ids:
            errors.append(f"{lid}: empty or duplicate id")
        seen_ids.add(entry["id"])
        if entry["category"] not in LIB_CATEGORIES:
            errors.append(f"{lid}: invalid category {entry['category']!r}")
        if entry["role"] not in LIB_ROLES:
            errors.append(f"{lid}: invalid role {entry['role']!r}")
        if entry["methodology"] not in LIB_METHODOLOGIES:
            errors.append(f"{lid}: invalid methodology {entry['methodology']!r}")
        if entry["cadence"] not in LIB_CADENCES:
            errors.append(f"{lid}: invalid cadence {entry['cadence']!r}")
        if not str(entry["releases_url"]).startswith("https://"):
            errors.append(f"{lid}: releases_url must start with https://")
        if not ISO_DATE_RE.match(str(entry["last_checked"])):
            errors.append(f"{lid}: invalid last_checked {entry['last_checked']!r}")
        if not isinstance(entry["sota_categories"], list):
            errors.append(f"{lid}: sota_categories must be a list")
        if not isinstance(entry["watch_focus"], list) or not entry["watch_focus"]:
            errors.append(f"{lid}: watch_focus must be a non-empty list")

    if errors:
        return "fail", f"{len(errors)} LIBRARIES.toml error(s)", {"errors": errors}
    return "pass", f"{len(libs)} watched library entries valid", {"count": len(libs)}


def check_sqlite_and_readme(
    root: pathlib.Path, full: bool
) -> tuple[str, str, dict[str, Any], dict[tuple[str, str], tuple[int, int]]]:
    db_path = (root / "data/benchmarks.sqlite").resolve()
    try:
        readme_text = (root / "README.md").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return "fail", f"failed to read README.md: {exc}", {}, {}
    try:
        bench_doc_text = (root / "docs/benchmarks.md").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return "fail", f"failed to read docs/benchmarks.md: {exc}", {}, {}
    uri = f"file:{urllib.request.pathname2url(str(db_path))}?mode=ro"
    errors: list[str] = []
    wasm_baseline: dict[tuple[str, str], tuple[int, int]] = {}

    readme_body = _strip_md_inline_code(_strip_md_fences(readme_text))
    if not re.search(
        r"\[[^\]]*\]\(\s*<?(?:\./)?docs/benchmarks\.md(?:#[^)\s>]*)?>?\s*\)",
        readme_body,
    ):
        errors.append("README.md does not link to docs/benchmarks.md")
    if not re.search(
        r"(?:<https://libimg\.github\.io/libimg/bench/>"
        r"|\[[^\]]*\]\(\s*<?https://libimg\.github\.io/libimg/bench/?>?\s*\))",
        readme_body,
    ):
        errors.append("README.md does not link to https://libimg.github.io/libimg/bench/")

    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(uri, uri=True)
        cur = con.cursor()
        pragma_name = "integrity_check" if full else "quick_check"
        ic_rows = [r[0] for r in cur.execute(f"PRAGMA {pragma_name}").fetchall()]
        if ic_rows != ["ok"]:
            errors.append(f"PRAGMA {pragma_name} returned {ic_rows[:3]}")
        fk_count = len(cur.execute("PRAGMA foreign_key_check").fetchall())
        if fk_count != 0:
            errors.append(f"PRAGMA foreign_key_check found {fk_count} violation(s)")
        jm_row = cur.execute("PRAGMA journal_mode").fetchone()
        journal_mode = str(jm_row[0]).lower() if jm_row else ""
        if journal_mode != "delete":
            errors.append(f"journal_mode={journal_mode!r} (expected 'delete')")
        fl_row = cur.execute("PRAGMA freelist_count").fetchone()
        freelist = int(fl_row[0]) if fl_row else -1
        if freelist != 0:
            errors.append(f"freelist_count={freelist} (expected 0)")

        counts = {
            tbl: int(cur.execute(f'SELECT count(*) FROM "{tbl}"').fetchone()[0])
            for tbl in ("runs", "trials", "results", "sota_results")
        }
        latest_sota_row = cur.execute(
            "SELECT run_id FROM sota_results ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        latest_sota = str(latest_sota_row[0]) if latest_sota_row else ""
        if not latest_sota:
            errors.append("sota_results is empty")
        elif latest_sota not in bench_doc_text:
            errors.append(f"docs/benchmarks.md does not reference latest SOTA run '{latest_sota}'")

        latest_wasm_row = cur.execute(
            "SELECT run_id FROM sota_results WHERE category='wasm_bundle' ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        latest_wasm = str(latest_wasm_row[0]) if latest_wasm_row else ""
        wasm_rows: list[tuple[Any, ...]] = []
        if not latest_wasm:
            errors.append("no wasm_bundle rows found in sota_results")
        else:
            wasm_rows = cur.execute(
                "SELECT input_id, engine_version, wasm_raw_bytes, wasm_brotli_bytes, wasm_cap_bytes "
                "FROM sota_results WHERE run_id=? AND category='wasm_bundle' "
                "ORDER BY input_id, engine_version",
                (latest_wasm,),
            ).fetchall()
            for input_id, tc, raw_b, br_b, cap_b in wasm_rows:
                raw_i = int(raw_b)
                br_i = int(br_b)
                cap_i = int(cap_b) if cap_b is not None else None
                wasm_baseline[(str(tc), str(input_id))] = (raw_i, br_i)
                parsed = parse_wasm_input_id(str(input_id))
                if parsed is None:
                    errors.append(f"unrecognized wasm_bundle input_id '{input_id}'")
                else:
                    feat, prof = parsed
                    errors.extend(evaluate_wasm_cap(str(tc), prof, feat, br_i, cap_i))
                expected_prefix = f"| `{input_id}` | `rustc {tc}` | {raw_i:,} | {br_i:,} |"
                if expected_prefix not in bench_doc_text:
                    errors.append(
                        f"docs/benchmarks.md missing matching WASM row: {expected_prefix}"
                    )
    except (sqlite3.Error, OSError) as exc:
        return (
            "fail",
            f"failed to inspect data/benchmarks.sqlite: {exc}",
            {"error": str(exc)},
            wasm_baseline,
        )
    finally:
        if con is not None:
            con.close()

    details = {
        "pragma": pragma_name,
        "journal_mode": journal_mode,
        "freelist_count": freelist,
        "fk_violations": fk_count,
        "counts": counts,
        "latest_sota_run": latest_sota,
        "latest_wasm_run": latest_wasm,
        "wasm_rows_checked": len(wasm_rows),
    }
    if errors:
        details["errors"] = errors
        return "fail", f"{len(errors)} SQLite/benchmarks-doc parity error(s)", details, wasm_baseline
    summary = (
        f"{pragma_name}=ok, FK=0, JM={journal_mode}, FL={freelist}, "
        f"latest={latest_sota}, docs/benchmarks.md matches {len(wasm_rows)} wasm_bundle rows, "
        f"README links ok (runs={counts['runs']}, sota={counts['sota_results']})"
    )
    return "pass", summary, details, wasm_baseline


def check_doc_links(root: pathlib.Path) -> tuple[str, str, dict[str, Any]]:
    files = [
        root / "MAINTENANCE.md",
        root / "MAINTAINER.md",
        root / "README.md",
        *sorted((root / "docs").glob("*.md")),
        *sorted((root / "specs/maintainer").glob("*.md")),
    ]
    existing = [p for p in files if p.is_file()]
    checked, broken = check_markdown_links(root, existing)
    if broken:
        return (
            "fail",
            f"{len(broken)} broken relative link(s) across {len(existing)} docs",
            {"files": len(existing), "links_checked": checked, "errors": broken},
        )
    return (
        "pass",
        f"{checked} relative links/anchors valid across {len(existing)} docs",
        {"files": len(existing), "links_checked": checked},
    )


def check_hygiene_scan(root: pathlib.Path) -> tuple[str, str, dict[str, Any]]:
    ws = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    errors: list[str] = []
    ws_unsafe = ws.get("workspace", {}).get("lints", {}).get("rust", {}).get("unsafe_code")
    if ws_unsafe != "forbid":
        errors.append(
            f"Cargo.toml [workspace.lints.rust].unsafe_code={ws_unsafe!r} (expected 'forbid')"
        )

    members: list[str] = list(ws["workspace"]["members"])
    per_crate: dict[str, dict[str, int]] = {}
    totals = {
        "prod_allow": 0,
        "test_allow": 0,
        "prod_unwrap": 0,
        "prod_expect": 0,
        "prod_unwrap_or_default": 0,
        "prod_panic": 0,
        "disallowed_unsafe": 0,
    }
    allow_re = re.compile(r"#!?\[\s*allow\s*\(")
    unsafe_re = re.compile(r"\bunsafe\b")
    unwrap_re = re.compile(r"\.unwrap\s*\(\s*\)")
    expect_re = re.compile(r"\.expect\s*\(")
    uwd_re = re.compile(r"\.unwrap_or_default\s*\(\s*\)")
    panic_re = re.compile(r"\bpanic!\s*\(")

    for rel in members:
        cdir = root / rel
        meta = tomllib.loads((cdir / "Cargo.toml").read_text(encoding="utf-8"))
        name = str(meta["package"]["name"])
        lints = meta.get("lints", {})
        allowed_unsafe = name in UNSAFE_ALLOWED_CRATES

        if allowed_unsafe:
            lib_rs = cdir / "src/lib.rs"
            lib_code = strip_rust_comments_and_literals(lib_rs.read_text(encoding="utf-8"))
            for attr in UNSAFE_BOUNDARY_ATTRS:
                if attr not in lib_code:
                    errors.append(f"{name}/src/lib.rs missing required {attr}")
        else:
            inherits_ws = lints.get("workspace") is True
            explicit_forbid = lints.get("rust", {}).get("unsafe_code") == "forbid"
            if not (inherits_ws or explicit_forbid):
                errors.append(
                    f"{name}/Cargo.toml must inherit [lints] workspace = true or set unsafe_code = 'forbid'"
                )

        c_stats = {
            "unsafe_tokens": 0,
            "prod_allow": 0,
            "test_allow": 0,
            "prod_unwrap": 0,
            "prod_expect": 0,
            "prod_unwrap_or_default": 0,
            "prod_panic": 0,
        }
        src_dir = cdir / "src"
        for fpath in sorted(src_dir.rglob("*.rs")):
            rel_file = fpath.relative_to(root).as_posix()
            rel_src = fpath.relative_to(src_dir)
            is_test_file = fpath.name == "tests.rs" or "tests" in rel_src.parts
            stripped = strip_rust_comments_and_literals(fpath.read_text(encoding="utf-8"))

            u_hits = len(unsafe_re.findall(stripped))
            c_stats["unsafe_tokens"] += u_hits
            if u_hits and not allowed_unsafe:
                totals["disallowed_unsafe"] += u_hits
                errors.append(f"{rel_file}: {u_hits} disallowed 'unsafe' token(s)")
            if name == "libimg-simd" and rel_src.as_posix() == "scalar.rs":
                if "#![forbid(unsafe_code)]" not in stripped:
                    errors.append(f"{rel_file}: missing #![forbid(unsafe_code)]")
                if u_hits:
                    totals["disallowed_unsafe"] += u_hits
                    errors.append(f"{rel_file}: {u_hits} disallowed 'unsafe' token(s)")

            all_allows = len(allow_re.findall(stripped))
            if is_test_file:
                c_stats["test_allow"] += all_allows
                continue

            prod = strip_cfg_test_items(stripped)
            p_allows = len(allow_re.findall(prod))
            c_stats["prod_allow"] += p_allows
            c_stats["test_allow"] += max(0, all_allows - p_allows)
            if p_allows:
                errors.append(f"{rel_file}: {p_allows} production #[allow(...)] attribute(s)")

            c_stats["prod_unwrap"] += len(unwrap_re.findall(prod))
            c_stats["prod_expect"] += len(expect_re.findall(prod))
            c_stats["prod_unwrap_or_default"] += len(uwd_re.findall(prod))
            c_stats["prod_panic"] += len(panic_re.findall(prod))

        per_crate[name] = c_stats
        for key in (
            "prod_allow",
            "test_allow",
            "prod_unwrap",
            "prod_expect",
            "prod_unwrap_or_default",
            "prod_panic",
        ):
            totals[key] += c_stats[key]

    details: dict[str, Any] = {
        "workspace_crates": len(members),
        "unsafe_allowed_crates": sorted(UNSAFE_ALLOWED_CRATES),
        "totals": totals,
        "per_crate": per_crate,
    }
    if errors:
        details["errors"] = errors
        return "fail", f"{len(errors)} hygiene violation(s)", details
    summary = (
        f"{len(members)} crates: disallowed_unsafe=0, prod_allow=0 "
        f"(test_allow={totals['test_allow']}, prod_unwrap={totals['prod_unwrap']}, "
        f"prod_expect={totals['prod_expect']}, "
        f"prod_unwrap_or_default={totals['prod_unwrap_or_default']}, "
        f"prod_panic={totals['prod_panic']})"
    )
    return "pass", summary, details


def check_wasm_matrix(
    root: pathlib.Path,
    toolchains: list[str],
    target_root: pathlib.Path,
    scratch_dir: pathlib.Path,
    wasm_baseline: dict[tuple[str, str], tuple[int, int]],
) -> tuple[str, str, dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    errors: list[str] = []
    wb_bin = shutil.which("wasm-bindgen")
    brotli_impl = ""
    total = len(toolchains) * len(WASM_PROFILES) * len(WASM_FEATURES)

    for tc in toolchains:
        tdir = target_root / f"wasm-{tc}"
        tdir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(tdir)
        env.pop("RUSTFLAGS", None)
        env["CARGO_ENCODED_RUSTFLAGS"] = f"--remap-path-prefix={root}=/libimg"
        for profile in WASM_PROFILES:
            for feature in WASM_FEATURES:
                cmd = [
                    "cargo",
                    f"+{tc}",
                    "build",
                    "--offline",
                    "--locked",
                    "-p",
                    "libimg-wasm",
                    "--target",
                    "wasm32-unknown-unknown",
                    "--profile",
                    profile,
                    "--no-default-features",
                    "--features",
                    feature,
                ]
                rc, out, err = run_cmd(cmd, root, env=env)
                if rc != 0:
                    errors.append(
                        f"{tc}/{profile}/{feature}: build failed (rc={rc}): {tail_lines(err or out, 4)}"
                    )
                    continue
                wasm_path = tdir / "wasm32-unknown-unknown" / profile / "libimg_wasm.wasm"
                try:
                    raw_bytes = wasm_path.stat().st_size
                    br_bytes, brotli_impl = brotli_q9_size(wasm_path)
                except (RuntimeError, OSError) as exc:
                    return "fail", str(exc), {"cells": cells}

                input_id = f"{feature}_{profile.replace('-', '_')}"
                base = wasm_baseline.get((tc, input_id))
                cell: dict[str, Any] = {
                    "toolchain": tc,
                    "profile": profile,
                    "feature": feature,
                    "raw_bytes": raw_bytes,
                    "brotli_q9_bytes": br_bytes,
                    "delta_raw_vs_sqlite": (raw_bytes - base[0]) if base else None,
                    "delta_brotli_vs_sqlite": (br_bytes - base[1]) if base else None,
                }
                if wb_bin is not None:
                    bg_dir = scratch_dir / f"wb-{tc}-{profile}-{feature}"
                    bg_dir.mkdir(parents=True, exist_ok=True)
                    wrc, wout, werr = run_cmd(
                        [wb_bin, "--target", "web", "--out-dir", str(bg_dir), str(wasm_path)],
                        root,
                    )
                    if wrc != 0:
                        errors.append(
                            f"{tc}/{profile}/{feature}: wasm-bindgen failed (rc={wrc}): {tail_lines(werr or wout, 3)}"
                        )
                    else:
                        try:
                            bg_br, _ = brotli_q9_size(bg_dir / "libimg_wasm_bg.wasm")
                        except (RuntimeError, OSError) as exc:
                            errors.append(
                                f"{tc}/{profile}/{feature}: failed to compress libimg_wasm_bg.wasm: {exc}"
                            )
                        else:
                            cell["bg_brotli_q9_bytes"] = bg_br

                violations = evaluate_wasm_cap(tc, profile, feature, br_bytes)
                errors.extend(violations)
                cell["violations"] = violations
                cells.append(cell)

    details: dict[str, Any] = {
        "expected_cells": total,
        "built_cells": len(cells),
        "brotli": brotli_impl or None,
        "cells": cells,
    }
    if errors:
        details["errors"] = errors
        return "fail", f"{len(errors)} WASM matrix failure(s) ({len(cells)}/{total} built)", details
    return "pass", f"{len(cells)}/{total} WASM builds within Brotli-9 caps ({brotli_impl})", details


def main(argv: list[str]) -> int:
    (
        repo_root_s,
        mode,
        json_out_s,
        offline_s,
        dry_run_s,
        self_test_s,
        repo,
        branch,
        toolchains_s,
        target_dir_s,
        scratch_dir_s,
    ) = argv

    root = pathlib.Path(repo_root_s).resolve()
    if self_test_s == "1":
        return run_self_test(root)
    json_out = json_out_s == "1"
    offline = offline_s == "1"
    dry_run = dry_run_s == "1"
    branch_err = validate_branch(branch)
    if branch_err is not None:
        print(f"error: {branch_err}", file=sys.stderr)
        return 2
    toolchains, tc_err = parse_toolchains(toolchains_s)
    if tc_err is not None:
        print(f"error: {tc_err}", file=sys.stderr)
        return 2
    target_root = pathlib.Path(target_dir_s).resolve()
    scratch_dir = pathlib.Path(scratch_dir_s).resolve()

    if dry_run:
        plan = build_plan(root, mode, offline, repo, branch, toolchains)
        if json_out:
            print(
                json.dumps(
                    {
                        "schema": SCHEMA,
                        "mode": mode,
                        "dry_run": True,
                        "repo": repo,
                        "branch": branch,
                        "toolchains": toolchains if mode == "full" else [],
                        "plan": plan,
                    },
                    indent=2,
                )
            )
        else:
            print(f"libimg maintain --{mode} --dry-run (repo={repo}, branch={branch})")
            for idx, step in enumerate(plan, 1):
                print(f"  {idx:2d}. {step['name']:<22s} {step['action']}")
        return 0

    rc, head_out, _ = run_cmd(["git", "rev-parse", "HEAD"], root)
    head_sha = head_out.strip() if rc == 0 else ""
    checks: list[dict[str, Any]] = []
    intake_summary: dict[str, Any] = {
        "checked": not offline,
        "pending_ci": False,
        "open_issues": None,
        "actionable_open_issues": None,
        "open_prs": None,
        "intake_count": None,
        "actionable_intake_count": None,
    }
    wasm_baseline: dict[tuple[str, str], tuple[int, int]] = {}

    def record(name: str, fn: Any) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            status, summary, details = fn()
        except (OSError, UnicodeDecodeError, sqlite3.Error, tomllib.TOMLDecodeError) as exc:
            status = "fail"
            summary = f"{type(exc).__name__}: {exc}"
            details = {"error": str(exc)}
        dur_ms = int(round((time.monotonic() - t0) * 1000))
        entry = {
            "name": name,
            "status": status,
            "duration_ms": dur_ms,
            "summary": summary,
            "details": details,
        }
        checks.append(entry)
        return entry

    if offline:
        record("github_ci", lambda: ("skip", "skipped (--offline)", {}))
        record("github_intake", lambda: ("skip", "skipped (--offline)", {}))
    else:
        ci_entry = record("github_ci", lambda: check_github_ci(root, repo, branch, head_sha))
        intake_summary["pending_ci"] = bool(ci_entry["details"].get("pending_ci", False))
        gh_entry = record("github_intake", lambda: check_github_intake(root, repo))
        if gh_entry["status"] == "pass":
            d = gh_entry["details"]
            intake_summary["open_issues"] = d["open_issues_count"]
            intake_summary["actionable_open_issues"] = d["actionable_open_issues_count"]
            intake_summary["open_prs"] = d["open_prs_count"]
            intake_summary["intake_count"] = d["intake_count"]
            intake_summary["actionable_intake_count"] = d["actionable_intake_count"]

    record(
        "cleanroom_self_test",
        lambda: check_cmd_sequence(root, [["./scripts/check-cleanroom", "--self-test"]]),
    )
    cleanroom_cmd = (
        ["./scripts/check-cleanroom", "--check-cargo-tree"]
        if mode == "full"
        else ["./scripts/check-cleanroom"]
    )
    record("cleanroom", lambda: check_cmd_sequence(root, [cleanroom_cmd]))
    record(
        "test_subset",
        lambda: check_cmd_sequence(root, [["./scripts/test-subset", "--check"]]),
    )
    record(
        "coverage_fast",
        lambda: check_cmd_sequence(
            root,
            [["./scripts/coverage.sh", "--fast", "--check", "--json"]],
            ok_summary="coverage fast ratchet, configs, baseline & static manifests ok",
        ),
    )

    plugin_manifests = [p.relative_to(root).as_posix() for p in discover_plugin_manifests(root)]
    fmt_cmds = [
        ["cargo", "fmt", "--all", "--", "--check"],
        ["cargo", "fmt", "--manifest-path", "fuzz/Cargo.toml", "--all", "--", "--check"],
        *[
            ["cargo", "fmt", "--manifest-path", pm, "--all", "--", "--check"]
            for pm in plugin_manifests
        ],
    ]
    record(
        "cargo_fmt",
        lambda: check_cmd_sequence(
            root,
            fmt_cmds,
            ok_summary=f"formatted ({len(fmt_cmds)} manifests: workspace, fuzz, {len(plugin_manifests)} plugins)",
        ),
    )
    record("wasm_bindgen_pin", lambda: check_wasm_bindgen_pin(root))
    record("libraries_toml", lambda: check_libraries_toml(root))

    def _run_sqlite() -> tuple[str, str, dict[str, Any]]:
        nonlocal wasm_baseline
        st, summ, det, base = check_sqlite_and_readme(root, full=(mode == "full"))
        wasm_baseline = base
        return st, summ, det

    record("sqlite_and_readme", _run_sqlite)
    record("doc_links", lambda: check_doc_links(root))
    record("hygiene_scan", lambda: check_hygiene_scan(root))

    if mode == "full":
        pyo3_py = os.environ.get("PYO3_PYTHON", sys.executable)
        for tc in toolchains:
            tc_dir = target_root / f"tc-{tc}"
            tc_dir.mkdir(parents=True, exist_ok=True)
            tc_env = os.environ.copy()
            tc_env["CARGO_TARGET_DIR"] = str(tc_dir)
            tc_env["PYO3_PYTHON"] = pyo3_py

            record(
                f"clippy_{tc}",
                lambda tc=tc, env=tc_env: check_cmd_sequence(
                    root,
                    clippy_commands(tc),
                    env=env,
                    ok_summary=(
                        f"rustc {tc} clippy clean "
                        f"({len(CLIPPY_PROFILES)} profiles: workspace + opt-in ai/wgpu)"
                    ),
                ),
            )
            binding_cmds = [
                [
                    "cargo",
                    f"+{tc}",
                    "check",
                    "--offline",
                    "--locked",
                    "-p",
                    "libimg-py",
                    "--features",
                    "extension-module",
                ],
                *[
                    [
                        "cargo",
                        f"+{tc}",
                        "check",
                        "--offline",
                        "--locked",
                        "-p",
                        "libimg-wasm",
                        "--target",
                        "wasm32-unknown-unknown",
                        "--no-default-features",
                        "--features",
                        feat,
                    ]
                    for feat in WASM_FEATURES
                ],
            ]
            record(
                f"bindings_{tc}",
                lambda tc=tc, cmds=binding_cmds, env=tc_env: check_cmd_sequence(
                    root,
                    cmds,
                    env=env,
                    ok_summary=f"rustc {tc} libimg-py + 3 libimg-wasm profiles clean",
                ),
            )
            doc_env = dict(tc_env, RUSTDOCFLAGS="-D warnings")
            record(
                f"rustdoc_{tc}",
                lambda tc=tc, env=doc_env: check_cmd_sequence(
                    root,
                    rustdoc_commands(tc),
                    env=env,
                    ok_summary=(
                        f"rustc {tc} rustdoc clean "
                        "(libimg, libimg-ffi, libimg-py, libimg-ai --all-features)"
                    ),
                ),
            )
            fp_dir = target_root / f"fuzz-plugins-{tc}"
            fp_dir.mkdir(parents=True, exist_ok=True)
            fp_env = dict(tc_env, CARGO_TARGET_DIR=str(fp_dir))
            fp_cmds = [
                [
                    "cargo",
                    f"+{tc}",
                    "check",
                    "--offline",
                    "--locked",
                    "--manifest-path",
                    "fuzz/Cargo.toml",
                    "--all-targets",
                ],
                [
                    "cargo",
                    f"+{tc}",
                    "clippy",
                    "--offline",
                    "--locked",
                    "--manifest-path",
                    "fuzz/Cargo.toml",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
                *[
                    [
                        "cargo",
                        f"+{tc}",
                        "clippy",
                        "--offline",
                        "--locked",
                        "--manifest-path",
                        pm,
                        "--all-targets",
                        "--",
                        "-D",
                        "warnings",
                    ]
                    for pm in plugin_manifests
                ],
            ]
            record(
                f"fuzz_plugins_{tc}",
                lambda tc=tc, cmds=fp_cmds, env=fp_env: check_cmd_sequence(
                    root,
                    cmds,
                    env=env,
                    ok_summary=f"rustc {tc} fuzz + {len(plugin_manifests)} plugins clean",
                ),
            )

        record(
            "wasm_matrix",
            lambda: check_wasm_matrix(root, toolchains, target_root, scratch_dir, wasm_baseline),
        )

    counts = {"pass": 0, "warn": 0, "fail": 0, "skip": 0}
    for c in checks:
        counts[c["status"]] += 1
    overall = "fail" if counts["fail"] > 0 else ("warn" if counts["warn"] > 0 else "pass")
    timestamp_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    report = {
        "schema": SCHEMA,
        "timestamp_utc": timestamp_utc,
        "mode": mode,
        "repo": repo,
        "branch": branch,
        "head_sha": head_sha,
        "overall": overall,
        "counts": counts,
        "intake": intake_summary,
        "checks": checks,
    }

    if json_out:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"libimg maintain --{mode} "
            f"head={head_sha[:12] or 'unknown'} repo={repo} branch={branch} ts={timestamp_utc}"
        )
        for c in checks:
            tag = c["status"].upper()
            print(f"  [{tag:<4s}] {c['name']:<22s} ({c['duration_ms']:>5d} ms) {c['summary']}")
            if c["status"] == "fail":
                det = c["details"]
                for err_line in (det.get("errors") or [])[:10]:
                    print(f"         - {err_line}")
                for key in ("error", "output_tail"):
                    if det.get(key):
                        for ln in str(det[key]).splitlines()[:10]:
                            print(f"         | {ln}")
        print(
            f"OVERALL={overall.upper()} "
            f"pass={counts['pass']} warn={counts['warn']} fail={counts['fail']} skip={counts['skip']} "
            f"intake={intake_summary['intake_count'] if intake_summary['intake_count'] is not None else 'skipped'} "
            f"actionable_intake={intake_summary['actionable_intake_count'] if intake_summary['actionable_intake_count'] is not None else 'skipped'} "
            f"pending_ci={str(intake_summary['pending_ci']).lower()}"
        )

    return 1 if overall == "fail" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
PY
