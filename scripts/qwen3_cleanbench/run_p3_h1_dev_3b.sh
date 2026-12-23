#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# P3-PRE: dev-only validation of the exact H1 preamble serving wrapper on the 32 dev tasks.
# Exploratory only, never a capability claim. Not the held-out H1 arm.
set -euo pipefail

COMMIT=15d6abd7571142ea34c6af799165c0d7685eab04
MODEL=Qwen/Qwen2.5-Coder-3B-Instruct
REVISION=488639f1ff808d1d3d0ba301aef8c11461451ec5
DEV_HASH='blake3:62572767d1846fb93ef6de824fef34f03f1b3cd49fad68f1980b76115a9435be'
OUT=${OUT:-/content/soma-cleanbench-v1-p3-h1-dev-3b-20261223}
REPO=/content/clean-bench-v1-15d6abd
SERVER=/content/soma-scripts/qwen3_cleanbench/serve_h1_preamble_qwen25_coder_3b_fp16.py
PORT=8123
SPID=''

die() { echo "H1 DEV BLOCKED: $*" >&2; exit 1; }
cleanup() { if [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; fi; }
trap cleanup EXIT

[ -f "$SERVER" ] || die "missing $SERVER"
[ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null || true)" ] && die "non-empty output directory $OUT; use fresh OUT"
mkdir -p "$OUT"
cd "$REPO/evals"
python3 soma-eval list --suite-dir tasks/clean-v1-dev > "$OUT/suite_list.txt"
grep -F "32 tasks, suite hash $DEV_HASH" "$OUT/suite_list.txt" >/dev/null || die "dev suite hash mismatch"

printf '%s\n' "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" "commit=$COMMIT" "model=$MODEL" "revision=$REVISION" "arm=H1-Rust-hygiene-preamble" "scope=DEV-ONLY-exploratory" "suite_hash=$DEV_HASH" "temperature=0.0" "seed=0" "max_tokens=2048" "samples=1" "request_timeout=300" "sandbox=none" > "$OUT/command.txt"

if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then die "port $PORT already serves a model"; fi
SPINE_MODEL_ID="$MODEL" SPINE_REVISION="$REVISION" \
  python3 -u "$SERVER" --host 127.0.0.1 --port "$PORT" > "$OUT/server.log" 2>&1 &
SPID=$!

for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:$PORT/healthz" > "$OUT/healthz.json"; then break; fi
  if ! kill -0 "$SPID" 2>/dev/null; then echo 'server died:'; tail -80 "$OUT/server.log"; exit 1; fi
  sleep 5
done
[ -s "$OUT/healthz.json" ] || die "server did not become ready"
python3 - "$OUT/healthz.json" "$MODEL" "$REVISION" <<'PY'
import json,sys
h=json.load(open(sys.argv[1])); assert h.get('ok') is True
assert h.get('model_id')==sys.argv[2] and h.get('revision')==sys.argv[3]
print('H1 dev server healthz ok:', h.get('served_model_id'), h.get('device'))
PY

mkdir -p "$OUT/transcripts"
python3 soma-eval run --suite-dir tasks/clean-v1-dev \
  --endpoint "http://127.0.0.1:$PORT/v1" --model "$MODEL" \
  --temperature 0.0 --seed 0 --max-tokens 2048 --samples 1 --jobs 1 \
  --request-timeout 300 --sandbox none --transcripts "$OUT/transcripts" \
  --out "$OUT/report.json" > "$OUT/run.log" 2>&1
python3 - "$OUT/report.json" "$DEV_HASH" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); assert r['suite']['hash']==sys.argv[2]
assert r['target']['sampling']['temperature']==0.0 and r['target']['sampling']['seed']==0
assert r['ext']['soma_evals']['total']==32
print('H1 dev greedy passed', r['ext']['soma_evals']['passed'], 'of 32 (DEV ONLY)')
PY

tar -C /content -czf "/content/soma-cleanbench-v1-p3-h1-dev-3b.tar.gz" "$(basename "$OUT")"
printf '%s\n' "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/finished.txt"
echo "H1 DEV DONE: $OUT (exploratory only; not a claim)"
