#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# P3 Clean Bench v1 Step C1: H1 Rust-hygiene preamble arm, Qwen2.5-Coder-3B fp16.
# Requires the private held-out directory and the P2 baseline root (with greedy/report.json).
# Usage: HELDOUT_DIR=/private/heldout BASELINE_DIR=/content/...p2... bash run_p3_h1_3b.sh
set -euo pipefail

HELDOUT_DIR=${HELDOUT_DIR:-${1:-}}
BASELINE_DIR=${BASELINE_DIR:-${2:-}}
COMMIT=15d6abd7571142ea34c6af799165c0d7685eab04
MODEL=Qwen/Qwen2.5-Coder-3B-Instruct
REVISION=488639f1ff808d1d3d0ba301aef8c11461451ec5
HELDOUT_HASH='blake3:9b4622f21aa4141264ae74689c0e863a9a9d6fb1e39c53ad6ab6f4260880d1dd'
OUT=${OUT:-/content/soma-cleanbench-v1-p3-h1-heldout-3b-$(date -u +%Y%m%dT%H%M%SZ)}
REPO=/content/clean-bench-v1-15d6abd
SERVER=/content/soma-scripts/qwen3_cleanbench/serve_h1_preamble_qwen25_coder_3b_fp16.py
PORT=8123
SPID=''

die() { echo "P3 BLOCKED: $*" >&2; exit 1; }
cleanup() { if [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; fi; }
trap cleanup EXIT

[ -n "$HELDOUT_DIR" ] && [ -d "$HELDOUT_DIR" ] || die "HELDOUT_DIR must point to the private held-out directory"
[ -n "$BASELINE_DIR" ] && [ -f "$BASELINE_DIR/greedy/report.json" ] || die "BASELINE_DIR must contain greedy/report.json from P2"
[ -f "$SERVER" ] || die "missing $SERVER"
[ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null || true)" ] && die "non-empty output directory $OUT; use fresh OUT"
mkdir -p "$OUT"

if [ ! -d "$REPO/.git" ]; then
  git clone -q --depth 1 --branch clean-bench/v1 --single-branch https://github.com/xirtus/soma "$REPO"
fi
git -C "$REPO" checkout -q --detach "$COMMIT"
[ "$(git -C "$REPO" rev-parse HEAD)" = "$COMMIT" ] || die "repo is not at $COMMIT"

cd "$REPO/evals"
python3 soma-eval list --suite-dir "$HELDOUT_DIR" > "$OUT/suite_list.txt"
grep -F "64 tasks, suite hash $HELDOUT_HASH" "$OUT/suite_list.txt" >/dev/null \
  || die "held-out suite hash does not match the frozen protocol"

python3 - "$BASELINE_DIR/greedy/report.json" "$HELDOUT_HASH" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); assert r['suite']['hash']==sys.argv[2]
assert r['target']['sampling']['temperature']==0.0 and r['target']['sampling']['seed']==0
assert r['ext']['soma_evals']['total']==64
print('P2 greedy baseline verified:', r['ext']['soma_evals']['passed'], '/ 64')
PY

printf '%s\n' "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" "commit=$COMMIT" "model=$MODEL" "revision=$REVISION" "arm=H1-Rust-hygiene-preamble" "suite_hash=$HELDOUT_HASH" "temperature=0.0" "seed=0" "max_tokens=2048" "samples=1" "request_timeout=300" "sandbox=none" > "$OUT/command.txt"

if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then die "port $PORT already serves a model"; fi
SPINE_MODEL_ID="$MODEL" SPINE_REVISION="$REVISION" \
  python3 -u "$SERVER" --host 127.0.0.1 --port "$PORT" > "$OUT/server.log" 2>&1 &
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
print('H1 server healthz ok:', h.get('served_model_id'), h.get('device'))
PY

mkdir -p "$OUT/transcripts"
python3 soma-eval run --suite-dir "$HELDOUT_DIR" --split hidden --hidden-detail \
  --endpoint "http://127.0.0.1:$PORT/v1" --model "$MODEL" \
  --temperature 0.0 --seed 0 --max-tokens 2048 --samples 1 --jobs 1 \
  --request-timeout 300 --sandbox none --transcripts "$OUT/transcripts" \
  --out "$OUT/report.json" > "$OUT/run.log" 2>&1
python3 - "$OUT/report.json" "$HELDOUT_HASH" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); assert r['suite']['hash']==sys.argv[2]
assert r['target']['sampling']['temperature']==0.0 and r['target']['sampling']['seed']==0
assert r['ext']['soma_evals']['total']==64
print('P3 H1 greedy passed', r['ext']['soma_evals']['passed'], 'of 64')
PY

tar -C /content -czf "/content/soma-cleanbench-v1-p3-h1-heldout-3b.tar.gz" "$(basename "$OUT")"
printf '%s\n' "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/finished.txt"
echo "P3 H1 DONE: $OUT (still requires the exact paired gate / independent review)"
