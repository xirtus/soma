#!/usr/bin/env bash
# macq: name=learn-first-runs
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-c2slst
# macq: results=docs/macq/learn-first-runs
# macq: min_free_gib=4
# macq: timeout_min=120
# macq: swap_storm_gib=4
# macq: thread=Train models live from Vegavis chat
# macq: scratch=~/Projects/soma/fnords-runs/learn-first-runs
#
# `soma learn` on real MLX: the made-up Tarn Ridge handbook, each model as its own teacher, one model
# process at a time (the run starts and stops its own mlx_lm.server). Models come from the HF cache
# only (HF_HUB_OFFLINE=1); one that is not cached is skipped and said so, and the job fails if none ran. The cache keeps symlinks,
# which the bundle's tree hash refuses, so each snapshot is copied into the scratch folder first.
# Results: per model the run's report.json, both gate transcripts, the facts and the trainer log.
set -uo pipefail
ROOT="$PWD"
WORK="$HOME/Projects/soma/fnords-runs/learn-first-runs"; rm -rf "$WORK"; mkdir -p "$WORK"
git fetch -q origin claude/project-thread-c2slst
git worktree add -f --detach "$WORK/soma" FETCH_HEAD
trap 'git -C "$ROOT" worktree remove --force "$WORK/soma" 2>/dev/null || true' EXIT
S="$WORK/soma"
git -C "$S" rev-parse HEAD > "$MACQ_OUT/commit.txt"

PY=""
for c in python3.13 python3.12 python3.11 "$ROOT/.venv-fnords/bin/python"; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/pip" -q install -e "$S/packages/soma-contract" -e "$S/packages/soma-harness" mlx "mlx-lm>=0.32" 2>&1 | tail -2
V="$WORK/venv/bin"
"$V/python" -c 'import mlx_lm, mlx.core as mx; print("mlx_lm", mlx_lm.__version__, mx.default_device())' | tee "$MACQ_OUT/env.txt"

DOC="$S/packages/soma-harness/examples/learn/tarn-ridge.md"
status=0
ran=0
for MODEL in Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B mlx-community/Llama-3.2-3B-Instruct-4bit; do
  TAG=$(echo "$MODEL" | tr '/A-Z' '-a-z')
  # Look in the cache by hand: an offline snapshot_download refuses a cache that lacks README and the like.
  CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--$(echo "$MODEL" | sed 's#/#--#g')"
  SNAP=$(ls -d "$CACHE"/snapshots/*/ 2>/dev/null | while read -r d; do [ -f "$d/config.json" ] && ls "$d"/*.safetensors >/dev/null 2>&1 && echo "${d%/}"; done | tail -1)
  if [ -z "$SNAP" ] || [ ! -d "$SNAP" ]; then echo "$MODEL: not in the HF cache, skipped" | tee -a "$MACQ_OUT/summary.txt"; continue; fi
  BASE="$WORK/models/$TAG"; mkdir -p "$BASE"; cp -RL "$SNAP/." "$BASE/"
  B="$WORK/$TAG.soma"
  "$V/soma" init "$B" --name "$TAG" --base-id "$MODEL" --base-path "$BASE" > /dev/null
  "$V/soma" learn --init --base-path "$BASE" -C "$B" > /dev/null
  OUT="$MACQ_OUT/$TAG"; mkdir -p "$OUT"
  T0=$(date +%s)
  "$V/soma" learn "$DOC" -C "$B" 2>&1 | tee "$OUT/run.log"
  rc=${PIPESTATUS[0]}
  ran=$((ran + 1))
  echo "$MODEL: exit $rc (0 promoted, 3 discarded by the gate, 1 error) in $(( $(date +%s) - T0 )) s" | tee -a "$MACQ_OUT/summary.txt"
  case "$rc" in 0|3) ;; *) status=1 ;; esac
  RUN=$(ls -d "$B"/learn/runs/* 2>/dev/null | tail -1)
  if [ -n "$RUN" ]; then
    for f in report.json report-baseline.json report-candidate.json transcript-baseline.jsonl transcript-candidate.jsonl facts.jsonl heldout.jsonl train.log; do
      cp "$RUN/$f" "$OUT/" 2>/dev/null || true
    done
    tail -c 20000 "$RUN/server-base.log" > "$OUT/server-base.tail.log" 2>/dev/null || true
  fi
  "$V/soma" status -C "$B" > "$OUT/status.txt" 2>&1 || true
  rm -rf "$BASE" "$B"
done
if [ "$ran" = 0 ]; then echo "no model ran: none is in the HF cache" | tee -a "$MACQ_OUT/summary.txt"; exit 1; fi
exit "$status"
