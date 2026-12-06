#!/usr/bin/env bash
# macq: name=e2-gate-qwen3-1.7b-clean
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-c7630k
# macq: results=evals/reports/mac-qwen3-1.7b-gate-clean
# macq: min_free_gib=6
# macq: timeout_min=180
# macq: swap_storm_gib=6
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4_dwq
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4_lora
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40_dwq
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40_lora
# macq: thread=Get the first real eval numbers (E2)
#
# The small-model gate (build rate, code loss ratio, thinking off, 4096 tokens) on Qwen3-1.7B and
# two outputs of the fnords-compare-qwen3-1.7b job, reused from ~/Projects/soma/fnords-runs (no
# re-compression): u4 + DWQ + LoRA (4.84 bpw) and planned 3/4-bit + DWQ + LoRA (4.15 bpw).
# Clean rerun: the compare run rebuilt with calibration that skips the SexOS and eval sources
# (fnords-compare-qwen3-1.7b-clean, soma PR 52). Must run after that job; the four stage folders are
# deleted once results are pushed. Uses only weights on disk.
set -euo pipefail
ROOT="$PWD"
RUNS="$HOME/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages"
[ -f "$RUNS/../state.json" ] || { echo "no fnords-compare-qwen3-1.7b output at $RUNS; run that job first"; ls "$RUNS" 2>&1; exit 1; }
# Guard against the first (contaminated) run's outputs: the clean rebuild must have rewritten
# state.json after it was queued (2026-12-06 12:20 UTC) and finished every stage.
python3 - "$RUNS/../state.json" <<'PY'
import json, os, sys
p = sys.argv[1]
if os.path.getmtime(p) < 1796559600:
    sys.exit(f"{p} predates the clean rebuild (fnords-compare-qwen3-1.7b-clean); refusing stale stages")
bad = [k for k, v in json.load(open(p))["stages"].items() if v.get("status") != "done"]
if bad:
    sys.exit(f"compare run not finished, stages not done: {bad}")
# state.json can be rewritten by a failed rerun that keeps old stages marked done, so every
# weight file the gate reads must itself come from the clean rebuild.
stages = os.path.join(os.path.dirname(p), "stages")
stale = []
for d in ("u4_dwq", "u4_lora", "p40_dwq", "p40_lora"):
    files = [os.path.join(r, f) for r, _, fs in os.walk(os.path.join(stages, d)) for f in fs
             if f.endswith(".safetensors")]
    if files and min(os.path.getmtime(f) for f in files) < 1796559600:  # none = passed through or discarded
        stale.append(d)
if stale:
    sys.exit(f"stages not rebuilt by the clean run (weights older than the clean run): {stale}")
print("clean compare run found:", p)
PY
WORK="${TMPDIR:-/tmp}/macq-e2c"; rm -rf "$WORK"; mkdir -p "$WORK"
cleanup() { git -C "$ROOT" worktree remove --force "$WORK/soma" 2>/dev/null || true; rm -rf "$WORK"; }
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
# Paths come from state.json: DWQ may pass its input through and LoRA may be discarded.
"$WORK/venv/bin/python" "$S/macq/e2_gate_models.py" --teacher Qwen/Qwen3-1.7B --workdir "$RUNS/.." \
  --stage u4_dwq_lora=u4_lora --stage p40_dwq_lora=p40_lora --out "$MACQ_OUT" 2>&1 | tee "$MACQ_OUT/run.log"
