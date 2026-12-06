#!/usr/bin/env bash
# macq: name=f3-eval-gate-llama32-3b
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-8nv2cy
# macq: results=docs/macq/f3-eval-gate-llama32-3b
# macq: min_free_gib=8
# macq: timeout_min=180
# macq: swap_storm_gib=6
# macq: thread=Gate Fnords on real coding evals (F3)
#
# Fnords recipe eval-gate-llama3.2-3b-requant: the 4-bit Llama 3.2 3B (already in the HF cache) is
# the teacher and baseline, MLPs go 4 -> 3 bits, DWQ + LoRA recover, and gate_base / gate_final run
# evals/soma-eval --smoke against mlx_lm.server. One model process at a time: the gate frees its own
# copy before the server loads. Code comes from this branch in its own worktree; the checkout's
# .venv-fnords supplies mlx / mlx_lm. Results: both eval reports, state.json, the run log.
set -euo pipefail
ROOT="$PWD"
WORK="${TMPDIR:-/tmp}/macq-f3"; rm -rf "$WORK"; mkdir -p "$WORK"
git fetch -q origin claude/project-thread-8nv2cy
git worktree add -f --detach "$WORK/soma" FETCH_HEAD
trap 'git -C "$ROOT" worktree remove --force "$WORK/soma" 2>/dev/null || true' EXIT
git -C "$WORK/soma" rev-parse HEAD > "$MACQ_OUT/commit.txt"

PY="$ROOT/.venv-fnords/bin/python"
"$PY" -c 'import mlx_lm, mlx.core as mx; print("mlx_lm", mlx_lm.__version__, mx.default_device())' | tee "$MACQ_OUT/env.txt"
# This branch's mlx_recover + soma_contract first; blake3 for the eval runner (only network step).
export PYTHONPATH="$WORK/soma/packages/mlx-recover/src:$WORK/soma/packages/soma-contract:$WORK/pylib"
"$PY" -c 'import blake3' 2>/dev/null || "$PY" -m pip -q install --target "$WORK/pylib" blake3
"$PY" -c 'import tomli_w' 2>/dev/null || "$PY" -m pip -q install --target "$WORK/pylib" tomli-w
export SOMA_EVALS="$WORK/soma/evals"

# Calibration text stays outside the checkout and out of the results: reuse the file earlier runs
# made (read only), else build one in the scratch folder. Only its hash is kept.
mkdir -p "$WORK/runs"
if [ -s "$ROOT/runs/calib.jsonl" ]; then cp "$ROOT/runs/calib.jsonl" "$WORK/runs/calib.jsonl"
else "$PY" -m mlx_recover.cli calib "$HOME/Projects/soma" --out "$WORK/runs/calib.jsonl" > /dev/null; fi
shasum -a 256 "$WORK/runs/calib.jsonl" | cut -d' ' -f1 > "$MACQ_OUT/calib.sha256"
cd "$WORK"   # the recipe's data.path is runs/calib.jsonl, relative to here

RUN="$WORK/run"
set +e
"$PY" -m mlx_recover.cli run "$WORK/soma/packages/mlx-recover/recipes/eval-gate-llama3.2-3b-requant.yaml" \
  --workdir "$RUN" 2>&1 | tee "$MACQ_OUT/run.log"
rc=${PIPESTATUS[0]}
set -e
cp "$RUN/state.json" "$MACQ_OUT/" 2>/dev/null || true
for g in gate_base gate_final; do
  cp "$RUN/stages/$g/eval_report.json" "$MACQ_OUT/$g.eval_report.json" 2>/dev/null || true
  cp "$RUN/stages/$g/eval_report.server.log" "$MACQ_OUT/$g.server.log" 2>/dev/null || true
done
echo "fnords run exit code: $rc (2 = a gate said no, which is a result, not a job failure)" | tee -a "$MACQ_OUT/run.log"
[ "$rc" = 2 ] && exit 0
exit "$rc"
