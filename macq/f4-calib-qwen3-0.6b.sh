#!/usr/bin/env bash
# macq: name=f4-calib-qwen3-0.6b
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-vb9ycx
# macq: results=docs/macq/f4-calib-qwen3-0.6b
# macq: min_free_gib=4
# macq: timeout_min=180
# macq: swap_storm_gib=6
# macq: thread=Calibrate Fnords on code
#
# F4: repo-text vs code calibration on Qwen3-0.6B (already in the HF cache; nothing is downloaded).
# Runs recipes/calib-{repos,code,mix}-qwen3-0.6b.yaml one after another in one process at a time.
# Calibration text is built here from this checkout and stays on the Mac; only metrics are pushed.
set -euo pipefail
ROOT="$PWD"
WORK="${TMPDIR:-/tmp}/macq-f4"; rm -rf "$WORK"; mkdir -p "$WORK"
cleanup() { git -C "$ROOT" worktree remove --force "$WORK/soma" 2>/dev/null || true; }
trap cleanup EXIT
git fetch -q origin claude/project-thread-vb9ycx
git worktree add -f --detach "$WORK/soma" FETCH_HEAD
S="$WORK/soma"
PY=""
for c in python3.13 python3.12 python3.11 "$ROOT/.venv-fnords/bin/python"; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3,11))'; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "no python 3.11+"; exit 1; }
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/pip" -q install blake3 -e "$S/packages/soma-contract" -e "$S/packages/mlx-recover" mlx "mlx-lm>=0.32"
F="$WORK/venv/bin/fnords"
export SOMA_EVALS="$S/evals" HF_HUB_OFFLINE=1
cd "$S/packages/mlx-recover"
mkdir -p runs
"$F" calib ../../crates/fnords-rs --out runs/heldout-rust.jsonl --max-rows 300 > "$MACQ_OUT/heldout_summary.json"
echo "commit $(git -C "$S" rev-parse --short HEAD); $("$WORK/venv/bin/python" -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)')" > "$MACQ_OUT/env.txt"
rc=0
for k in repos code mix; do
  R=recipes/calib-$k-qwen3-0.6b.yaml
  "$F" run "$R" > "$MACQ_OUT/$k.log" 2>&1 || { echo "$k: fnords exit $?" >> "$MACQ_OUT/env.txt"; rc=1; }
  W=runs/calib-$k-qwen3-0.6b
  cp "$W/state.json" "$MACQ_OUT/$k.state.json" 2>/dev/null || true
  for g in "$W"/stages/gate_*/code_nll.json; do
    [ -f "$g" ] && cp "$g" "$MACQ_OUT/$k.$(basename "$(dirname "$g")").code_nll.json"
  done
  "$F" compare "$R" > "$MACQ_OUT/$k.compare.txt" 2>&1 || true
done
"$WORK/venv/bin/python" "$S/packages/mlx-recover/scripts/calib_report.py" "$MACQ_OUT" > "$MACQ_OUT/RESULTS.md" || rc=1
cat "$MACQ_OUT/RESULTS.md"
exit $rc
