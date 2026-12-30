#!/usr/bin/env bash
# Host-agnostic, stateless, pure-image Mudroom CLI batch workflow.
#
# Chains:
#   1. `mudroom_pipeline` (Rust example): ingest/probe --agent -> SmartRAW ->
#      .cube LUT -> ICC soft-proof -> srcset export -> contact sheet ->
#      3-way disjoint XMP sidecar merge.
#   2. Standalone `img` CLI: `probe --agent` on the generated/input batch
#      and single-decode `export` (responsive srcset + NDJSON manifest) on
#      every proofed master PNG.
#
# Zero catalogs, project databases, or persistent document state are created.
#
# Usage:
#   ./examples/mudroom_cli_pipeline.sh <out-dir> [input-files...]
#
# Optional env overrides (skip `cargo run` when binaries are already built):
#   IMG_BIN              Path to `img` binary (from `libimg-agent`; falls back to `LIBIMG_BIN`)
#   MUDROOM_EXAMPLE_BIN  Path to `mudroom_pipeline` example binary
#   SRCSET_WIDTHS        Comma-separated widths (default: 128,256)
#   SRCSET_FORMATS       Comma-separated formats (default: jpeg,webp,png)

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <out-dir> [input-files...]" >&2
  exit 2
fi

out_dir="$1"
shift
widths="${SRCSET_WIDTHS:-128,256}"
formats="${SRCSET_FORMATS:-jpeg,webp,png}"

run_img() {
  local bin="${IMG_BIN:-${LIBIMG_BIN:-}}"
  if [[ -n "$bin" ]]; then
    "$bin" "$@"
  else
    cargo run --quiet --locked -p libimg-agent --bin img -- "$@"
  fi
}

run_mudroom() {
  if [[ -n "${MUDROOM_EXAMPLE_BIN:-}" ]]; then
    "$MUDROOM_EXAMPLE_BIN" "$@"
  else
    cargo run --quiet --locked -p libimg-agent --example mudroom_pipeline -- "$@"
  fi
}

mkdir -p "$out_dir"

if [[ $# -eq 0 ]]; then
  run_mudroom --demo --out-dir "$out_dir" --widths "$widths" --formats "$formats" > /dev/null
  inputs=("$out_dir"/inputs/*.dng)
else
  run_mudroom --out-dir "$out_dir" --widths "$widths" --formats "$formats" --inputs "$@" > /dev/null
  inputs=("$@")
fi

# Standalone `img probe --agent` NDJSON over the input batch.
run_img --agent probe "${inputs[@]}" > "$out_dir/cli_probe.ndjson"

# Standalone `img export` responsive srcset fan-out over each proofed master.
mkdir -p "$out_dir/cli_srcset" "$out_dir/cli_manifests"
for master in "$out_dir"/masters/*.png; do
  stem="$(basename "$master" .png)"
  run_img export "$master" \
    --out-dir "$out_dir/cli_srcset" \
    --stem "$stem" \
    --widths "$widths" \
    --formats "$formats" \
    --color-spaces srgb \
    --metadata web-safe \
    --manifest "$out_dir/cli_manifests/${stem}.ndjson" \
    --ndjson > /dev/null
done

printf 'ok: %s (probe=%s, masters=%s, contact_sheet=%s)\n' \
  "$out_dir" \
  "$out_dir/cli_probe.ndjson" \
  "$out_dir/masters" \
  "$out_dir/contact_sheet.png"
