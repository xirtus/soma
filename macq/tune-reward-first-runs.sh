#!/usr/bin/env bash
# macq: name=tune-reward-first-runs
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-idg5gx
# macq: results=docs/macq/tune-reward-first-runs
# macq: min_free_gib=4
# macq: timeout_min=300
# macq: swap_storm_gib=4
# macq: thread=Adopt Crusoe Intelligence Foundry features
# macq: scratch=~/Projects/soma/fnords-runs/tune-reward-first-runs
#
# First real reward jobs (`soma tune reward`): fresh struct-layout and frame tasks, the eval suite's
# compiler and hidden tests as the score, one model at a time. Models come from the HF cache only
# (HF_HUB_OFFLINE=1); one that is not cached is skipped and said so. The cache keeps symlinks, which
# the bundle's tree hash refuses, so each snapshot is copied into the scratch folder first and
# deleted after its run. Results per model: the job record, events, metrics, trainer log and every
# sampled answer with its score.
set -uo pipefail
export HF_HUB_OFFLINE=1 SOMA_TUNE_KEEP_ROLLOUTS=1
ROOT="$PWD"
WORK="$HOME/Projects/soma/fnords-runs/tune-reward-first-runs"; rm -rf "$WORK"; mkdir -p "$WORK"
git fetch -q origin claude/project-thread-idg5gx
git worktree add -f --detach "$WORK/soma" FETCH_HEAD
trap 'git -C "$ROOT" worktree remove --force "$WORK/soma" 2>/dev/null || true' EXIT
S="$WORK/soma"
git -C "$S" rev-parse HEAD > "$MACQ_OUT/commit.txt"

PY=""
for c in python3.13 python3.12 python3.11 "$ROOT/.venv-fnords/bin/python"; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3,11))'; then PY="$c"; break; fi
done
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/pip" -q install blake3 -e "$S/packages/soma-contract" -e "$S/packages/soma-harness" mlx "mlx-lm>=0.32" 2>&1 | tail -2
V="$WORK/venv/bin"
"$V/python" -c 'import mlx_lm, mlx.core as mx; print("mlx_lm", mlx_lm.__version__, mx.default_device())' | tee "$MACQ_OUT/env.txt"
cargo --version | tee -a "$MACQ_OUT/env.txt"

status=0
for MODEL in Qwen/Qwen3-1.7B mlx-community/Llama-3.2-3B-Instruct-4bit; do
  TAG=$(echo "$MODEL" | tr '/A-Z' '-a-z')
  CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--$(echo "$MODEL" | sed 's#/#--#g')"
  SNAP=$(ls -d "$CACHE"/snapshots/*/ 2>/dev/null | while read -r d; do [ -f "$d/config.json" ] && ls "$d"/*.safetensors >/dev/null 2>&1 && echo "${d%/}"; done | tail -1)
  if [ -z "$SNAP" ] || [ ! -d "$SNAP" ]; then echo "$MODEL: not in the HF cache, skipped" | tee -a "$MACQ_OUT/summary.txt"; continue; fi
  BASE="$WORK/models/$TAG"; mkdir -p "$BASE"; cp -RL "$SNAP/." "$BASE/"
  B="$WORK/$TAG.soma"
  "$V/soma" init "$B" --name "$TAG" --base-id "$MODEL" --base-path "$BASE" > /dev/null
  "$V/soma" sleep -C "$B" --init --evals-dir "$S/evals" --base-path "$BASE" > /dev/null
  "$V/soma" tune init -C "$B" --base-path "$BASE" --python "$V/python" > /dev/null
  OUT="$MACQ_OUT/$TAG"; mkdir -p "$OUT"
  T0=$(date +%s)
  "$V/soma" tune reward -C "$B" --gen struct-layout:40 --gen frame:40 --name reward-first \
    --set steps=15 --set prompts_per_step=4 --set group_size=4 --set max_new_tokens=768 \
    --set max_seq_length=3072 --set checkpoint_steps=5 2>&1 | tee "$OUT/run.log"
  rc=${PIPESTATUS[0]}
  echo "$MODEL: exit $rc (0 craft made, 3 job failed) in $(( $(date +%s) - T0 )) s" | tee -a "$MACQ_OUT/summary.txt"
  [ "$rc" = 0 ] || status=1
  JOB=$(ls -d "$B"/tune/jobs/*/ 2>/dev/null | tail -1)
  if [ -n "$JOB" ]; then
    for f in job.json events.jsonl metrics.jsonl checkpoints.json; do cp "$JOB/$f" "$OUT/" 2>/dev/null || true; done
    tail -c 20000 "$JOB/train.log" > "$OUT/train.tail.log" 2>/dev/null || true
    cp -R "$JOB/rollouts" "$OUT/rollouts" 2>/dev/null || true   # about 1 MB: every sampled answer and its score
  fi
  rm -rf "$BASE" "$B"
done
exit "$status"
