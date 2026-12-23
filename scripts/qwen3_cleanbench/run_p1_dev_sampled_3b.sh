#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# P1 dev-only calibration for the Qwen2.5-Coder-3B-Instruct Clean Bench spine.
# Four sampled passes (temperature 0.8, seeds 1-4), same prompt/parser/verifier.
# Exploratory/dev-only: never a capability claim.
set -euo pipefail

COMMIT=15d6abd7571142ea34c6af799165c0d7685eab04
MODEL=Qwen/Qwen2.5-Coder-3B-Instruct
REVISION=488639f1ff808d1d3d0ba301aef8c11461451ec5
SUITE_HASH='blake3:62572767d1846fb93ef6de824fef34f03f1b3cd49fad68f1980b76115a9435be'
OUT=${OUT:-/content/soma-cleanbench-v1-p1-3b-dev-sampled-20261222}
REPO=/content/clean-bench-v1-15d6abd
SERVER=/content/soma-scripts/qwen3_cleanbench/serve_spine_scan_fp16.py
PORT=8123
SPID=''

die() { echo "P1 BLOCKED: $*" >&2; exit 1; }
cleanup() { if [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; fi; }
trap cleanup EXIT

[ -f "$SERVER" ] || die "missing $SERVER"
[ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null || true)" ] && die "non-empty output directory $OUT; use fresh OUT"
mkdir -p "$OUT"

if [ ! -d "$REPO/.git" ]; then
  git clone -q --depth 1 --branch clean-bench/v1 --single-branch https://github.com/xirtus/soma "$REPO"
fi
git -C "$REPO" fetch -q --depth 1 origin "$COMMIT" || true
git -C "$REPO" checkout -q --detach "$COMMIT"
[ "$(git -C "$REPO" rev-parse HEAD)" = "$COMMIT" ] || die "repo is not at $COMMIT"
[ -f "$REPO/evals/clean/PROTOCOL.md" ] || die "missing clean-bench protocol"

printf '%s\n' "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" "commit=$COMMIT" "model=$MODEL" "revision=$REVISION" "temperature=0.8" "seeds=1,2,3,4" "max_tokens=2048" "samples=1" "request_timeout=300" "sandbox=none" > "$OUT/command.txt"

# The sample-run server is the existing spine-scan shim; sampling is deliberately
# enabled only for this dev calibration via its documented dev flags.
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
h=json.load(open(sys.argv[1])); m,r=sys.argv[2],sys.argv[3]
print('healthz ok:', h.get('ok'), 'served:', h.get('served_model_id'), 'gpu:', h.get('device'))
assert h.get('ok') is True
assert h.get('model_id')==m and h.get('revision')==r
assert str(h.get('served_model_id','')).endswith('+fp16')
PY

cd "$REPO/evals"
for SEED in 1 2 3 4; do
  D="$OUT/seed$SEED"; mkdir -p "$D/transcripts"
  echo "=== seed $SEED ==="
  python3 soma-eval run --suite-dir tasks/clean-v1-dev \
    --endpoint "http://127.0.0.1:$PORT/v1" --model "$MODEL" \
    --temperature 0.8 --seed "$SEED" --max-tokens 2048 --samples 1 --jobs 1 \
    --request-timeout 300 --sandbox none --transcripts "$D/transcripts" \
    --out "$D/report.json" > "$D/run.log" 2>&1
  python3 - "$D/report.json" "$SUITE_HASH" "$SEED" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); expected,seed=sys.argv[2],int(sys.argv[3])
assert r['suite']['hash']==expected, r['suite']['hash']
assert r['target']['sampling']['temperature']==0.8
assert r['target']['sampling']['seed']==seed
assert r['ext']['soma_evals']['total']==32
print('seed',seed,'passed',r['ext']['soma_evals']['passed'],'of 32')
PY
done

tar -C /content -czf "/content/soma-cleanbench-v1-p1-3b-dev-sampled-20261222.tar.gz" "$(basename "$OUT")"
printf '%s\n' "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/finished.txt"
echo "P1 DONE: $OUT"
