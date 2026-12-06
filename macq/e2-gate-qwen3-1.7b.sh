#!/usr/bin/env bash
# macq: name=e2-gate-qwen3-1.7b
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-c7630k
# macq: results=evals/reports/mac-qwen3-1.7b-gate
# macq: min_free_gib=6
# macq: timeout_min=180
# macq: swap_storm_gib=6
# macq: thread=Get the first real eval numbers (E2)
#
# The small-model gate (build rate, code loss ratio, thinking off, 4096 tokens) on Qwen3-1.7B and
# two outputs of the fnords-compare-qwen3-1.7b job, reused from ~/Projects/soma/fnords-runs (no
# re-compression): u4 + DWQ + LoRA (4.84 bpw) and planned 3/4-bit + DWQ + LoRA (4.15 bpw).
# Must run after fnords-compare-qwen3-1.7b. Uses only weights on disk.
set -euo pipefail
ROOT="$PWD"
RUNS="$HOME/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages"
[ -d "$RUNS/u4_dwq/model" ] || { echo "no fnords-compare-qwen3-1.7b output at $RUNS; run that job first"; ls "$RUNS" 2>&1; exit 1; }
WORK="${TMPDIR:-/tmp}/macq-e2h"; rm -rf "$WORK"; mkdir -p "$WORK"
cleanup() { git -C "$ROOT" worktree remove --force "$WORK/soma" 2>/dev/null || true; }
trap cleanup EXIT
git fetch -q origin claude/project-thread-c7630k
git worktree add -f --detach "$WORK/soma" FETCH_HEAD
S="$WORK/soma"
PY=""
for c in python3.13 python3.12 python3.11 "$ROOT/.venv-fnords/bin/python"; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3,11))'; then PY="$c"; break; fi
done
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/pip" -q install blake3 jsonschema -e "$S/packages/soma-contract" -e "$S/packages/mlx-recover" mlx "mlx-lm>=0.32"
export SOMA_EVALS="$S/evals"
cat "$RUNS/../state.json" > "$MACQ_OUT/compare-state.json" 2>/dev/null || true
cand=(--cand "u4_dwq_lora=$RUNS/u4_dwq/model,$RUNS/u4_lora/adapter")
[ -d "$RUNS/p40_dwq/model" ] && [ -f "$RUNS/p40_lora/adapter/adapters.safetensors" ] && cand+=(--cand "p40_dwq_lora=$RUNS/p40_dwq/model,$RUNS/p40_lora/adapter")
"$WORK/venv/bin/python" "$S/macq/e2_gate_models.py" --teacher Qwen/Qwen3-1.7B "${cand[@]}" --out "$MACQ_OUT" 2>&1 | tee "$MACQ_OUT/run.log"
