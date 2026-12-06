#!/usr/bin/env bash
# macq: name=e2-gate-qwen3-0.6b-u4
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-c7630k
# macq: results=evals/reports/mac-qwen3-0.6b-u4-gate
# macq: min_free_gib=5
# macq: timeout_min=180
# macq: thread=Get the first real eval numbers (E2)
#
# Fnords recipe eval-gate-qwen3-0.6b-u4 (plain 4-bit + DWQ + LoRA on Qwen3-0.6B), gated on the
# coding evals with the small-model gate: build_rate, code_nll ratio, thinking off, 4096 tokens.
# Suites are served by mlx_lm.server (adapter applied via default_model). Uses only weights on disk.
set -euo pipefail
ROOT="$PWD"
WORK="${TMPDIR:-/tmp}/macq-e2g"; rm -rf "$WORK"; mkdir -p "$WORK"
cleanup() { git -C "$ROOT" worktree remove --force "$WORK/soma" 2>/dev/null || true; }
trap cleanup EXIT
git fetch -q origin claude/project-thread-c7630k
git worktree add -f --detach "$WORK/soma" FETCH_HEAD
S="$WORK/soma"
PY=""
for c in python3.13 python3.12 python3.11 "$ROOT/.venv-fnords/bin/python"; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3,11))'; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "no python 3.11+"; exit 1; }
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/pip" -q install blake3 jsonschema -e "$S/packages/soma-contract" -e "$S/packages/mlx-recover" mlx "mlx-lm>=0.32"
PY="$WORK/venv/bin/python"
export SOMA_EVALS="$S/evals"
cd "$S/packages/mlx-recover"
mkdir -p runs
if [ -f "$ROOT/packages/mlx-recover/runs/calib.jsonl" ]; then cp "$ROOT/packages/mlx-recover/runs/calib.jsonl" runs/
else "$WORK/venv/bin/fnords" calib "$S" --out runs/calib.jsonl; fi
wc -l runs/calib.jsonl | tee "$MACQ_OUT/calib.txt"
rc=0
"$WORK/venv/bin/fnords" run recipes/eval-gate-qwen3-0.6b-u4.yaml 2>&1 | tee "$MACQ_OUT/run.log" || rc=$?
W=runs/eval-gate-qwen3-0.6b-u4
cp "$W/state.json" "$MACQ_OUT/" 2>/dev/null || true
for g in gate_base gate_final; do
  [ -f "$W/stages/$g/eval_report.json" ] && cp "$W/stages/$g/eval_report.json" "$MACQ_OUT/$g.eval_report.json"
  [ -f "$W/stages/$g/eval_report.server.log" ] && cp "$W/stages/$g/eval_report.server.log" "$MACQ_OUT/$g.server.log"
done
"$WORK/venv/bin/fnords" compare recipes/eval-gate-qwen3-0.6b-u4.yaml > "$MACQ_OUT/compare.txt" 2>&1 || true
[ -d "$W/stages/package" ] && du -sh "$W"/stages/*/ > "$MACQ_OUT/sizes.txt" || true
echo "fnords exit: $rc" | tee -a "$MACQ_OUT/compare.txt"
exit 0  # a failed gate is a result, not a job failure; see state.json
