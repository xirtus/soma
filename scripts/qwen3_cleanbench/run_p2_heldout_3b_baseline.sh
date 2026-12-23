#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# P2 Clean Bench v1 Step B baseline: Qwen2.5-Coder-3B-Instruct, sealed held-out split.
# Usage (on the T4, after the held-out directory is delivered privately):
#   HELDOUT_DIR=/content/some-private-path bash run_p2_heldout_3b_baseline.sh
# The held-out suite hash must match the frozen protocol before any generation.
set -euo pipefail

HELDOUT_DIR=${HELDOUT_DIR:-${1:-}}
COMMIT=15d6abd7571142ea34c6af799165c0d7685eab04
MODEL=Qwen/Qwen2.5-Coder-3B-Instruct
REVISION=488639f1ff808d1d3d0ba301aef8c11461451ec5
HELDOUT_HASH='blake3:9b4622f21aa4141264ae74689c0e863a9a9d6fb1e39c53ad6ab6f4260880d1dd'
OUT=${OUT:-/content/soma-cleanbench-v1-p2-heldout-3b-baseline-$(date -u +%Y%m%dT%H%M%SZ)}
REPO=/content/clean-bench-v1-15d6abd
SERVER=/content/soma-scripts/qwen3_cleanbench/serve_spine_scan_fp16.py
PORT=8123
SPID=''

die() { echo "P2 BLOCKED: $*" >&2; exit 1; }
cleanup() { if [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; fi; }
trap cleanup EXIT

[ -n "$HELDOUT_DIR" ] || die "pass HELDOUT_DIR (private held-out directory)"
[ -d "$HELDOUT_DIR" ] || die "missing held-out directory $HELDOUT_DIR"
[ -f "$SERVER" ] || die "missing $SERVER"
[ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null || true)" ] && die "non-empty output directory $OUT; use fresh OUT"
mkdir -p "$OUT"

if [ ! -d "$REPO/.git" ]; then
  git clone -q --depth 1 --branch clean-bench/v1 --single-branch https://github.com/xirtus/soma "$REPO"
fi
git -C "$REPO" fetch -q --depth 1 origin "$COMMIT" || true
git -C "$REPO" checkout -q --detach "$COMMIT"
[ "$(git -C "$REPO" rev-parse HEAD)" = "$COMMIT" ] || die "repo is not at $COMMIT"

cd "$REPO/evals"
python3 soma-eval list --suite-dir "$HELDOUT_DIR" > "$OUT/suite_list.txt"
# Exact frozen sum check before any model generation.
grep -F "64 tasks, suite hash $HELDOUT_HASH" "$OUT/suite_list.txt" >/dev/null \
  || die "held-out suite hash does not match the frozen protocol (64 tasks, $HELDOUT_HASH)"

printf '%s\n' "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" "commit=$COMMIT" "model=$MODEL" "revision=$REVISION" "suite_hash=$HELDOUT_HASH" "passes=greedy,seed1,seed2,seed3,seed4" "max_tokens=2048" "samples=1" "request_timeout=300" "sandbox=none" > "$OUT/command.txt"

if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then die "port $PORT already serves a model"; fi
SPINE_MODEL_ID="$MODEL" SPINE_REVISION="$REVISION" \
  python3 -u "$SERVER" --host 127.0.0.1 --port "$PORT" \
    --allow-sampling --no-enforce-protocol > "$OUT/server.log" 2>&1 &
SPID=$!

for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/healthz" > "$OUT/healthz.json"; then break; fi
  if ! kill -0 "$SPID" 2>/dev/null; then echo 'server died:'; tail -80 "$OUT/server.log"; exit 1; fi
  sleep 5
done
[ -s "$OUT/healthz.json" ] || die "server did not become ready"
python3 - "$OUT/healthz.json" "$MODEL" "$REVISION" <<'PY'
import json,sys
h=json.load(open(sys.argv[1])); assert h.get('ok') is True
assert h.get('model_id')==sys.argv[2] and h.get('revision')==sys.argv[3]
assert str(h.get('served_model_id','')).endswith('+fp16')
print('healthz ok:', h.get('served_model_id'), h.get('device'))
PY

for SEED in 0 1 2 3 4; do
  if [ "$SEED" = 0 ]; then TEMP=0.0; LABEL=greedy; else TEMP=0.8; LABEL=seed$SEED; fi
  D="$OUT/$LABEL"; mkdir -p "$D/transcripts"
  echo "=== $LABEL temperature $TEMP ==="
  python3 soma-eval run --suite-dir "$HELDOUT_DIR" --split hidden --hidden-detail \
    --endpoint "http://127.0.0.1:$PORT/v1" --model "$MODEL" \
    --temperature "$TEMP" --seed "$SEED" --max-tokens 2048 --samples 1 --jobs 1 \
    --request-timeout 300 --sandbox none --transcripts "$D/transcripts" \
    --out "$D/report.json" > "$D/run.log" 2>&1
  python3 - "$D/report.json" "$HELDOUT_HASH" "$SEED" "$TEMP" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); expected,seed,temp=sys.argv[2],int(sys.argv[3]),float(sys.argv[4])
assert r['suite']['hash']==expected, r['suite']['hash']
assert r['target']['sampling']['temperature']==temp and r['target']['sampling']['seed']==seed
assert r['ext']['soma_evals']['total']==64
print('seed',seed,'passed',r['ext']['soma_evals']['passed'],'of 64')
PY
done

tar -C /content -czf "/content/soma-cleanbench-v1-p2-heldout-3b-baseline.tar.gz" "$(basename "$OUT")"
printf '%s\n' "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/finished.txt"
echo "P2 DONE: $OUT"
