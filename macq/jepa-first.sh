#!/usr/bin/env bash
# macq: name=jepa-first
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-27msx8
# macq: results=docs/macq/jepa-first
# macq: min_free_gib=4
# macq: timeout_min=300
# macq: swap_storm_gib=4
# macq: thread=Design .soma as a trainable GGUF alternative
# macq: scratch=~/Projects/soma/fnords-runs/jepa-first
#
# First world-model (JEPA) experiment for .soma, docs/soma-weights-v0.3-proposal.md section 4a.
# Llama 3.2 3B Instruct MLX 4-bit on Zebra answers every task 4 times at temperature 0.8; a real
# verifier grades each answer; the same frozen model gives the states (/v1/embeddings, CPU).
# egm/jepa/fit.py then asks, on held-out tasks: does picking the answer by the predicted outcome
# beat picking by the model's own log-probability?
#   struct  up to 400 struct-recovery tasks (one hidden field type, a layout checker as verifier)
#   evals   the 21 smoke tasks of the coding eval suite (patches, cargo as verifier)
# Each part has a time budget and stops cleanly when it is used up; what was collected is fitted.
# Nothing stays on the Mac: worktrees, the build, the venv and the GGUF are in the scratch folder.
set -uo pipefail
REPO=$PWD
BRANCH=claude/project-thread-27msx8
ZEBRA_SHA=1ec284d7e1f95b0ce5124b1b7fc34133b6983b44
WORK=$HOME/Projects/soma/fnords-runs/jepa-first
ZREPO=$HOME/Projects/Sex/sexwork/zebra-serve
MODEL_ID=mlx-community/Llama-3.2-3B-Instruct-4bit
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')  # a free port
rm -rf "$WORK"; mkdir -p "$WORK"
cleanup() {
  [ "${ZPID:-0}" -gt 0 ] && kill "$ZPID" 2>/dev/null
  [ -x "${PY:-}" ] && "$PY" "$WORK/soma/macq/redact_paths.py" "$MACQ_OUT" "$WORK=\$WORK" "$HOME=~" 2>/dev/null
  git -C "$REPO" worktree remove --force "$WORK/soma" 2>/dev/null
  git -C "$ZREPO" worktree remove --force "$WORK/zebra" 2>/dev/null
  true
}
trap cleanup EXIT
R="$MACQ_OUT/RESULTS.md"
fail() { echo; echo "**Stopped: $***" | tee -a "$R"; exit 1; }
echo "# First world-model experiment: Llama 3.2 3B on the MacBook" > "$R"; echo >> "$R"

git fetch -q origin "$BRANCH" || fail "git fetch soma"
git worktree add -q -f --detach "$WORK/soma" FETCH_HEAD || fail "soma worktree"
S=$WORK/soma
git -C "$ZREPO" fetch -q origin main || fail "git fetch zebra"
git -C "$ZREPO" worktree add -q -f --detach "$WORK/zebra" "$ZEBRA_SHA" || fail "zebra worktree"
(cd "$WORK/zebra" && cargo build --release --locked -p zebra-cli 2>&1 | tail -2) || fail "zebra build"
Z=$WORK/zebra/target/release/zebra
[ -x "$Z" ] || fail "zebra binary missing"

PY0=""
for c in "$REPO/.venv-fnords/bin/python" python3.13 python3.12 python3.11; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3,11))'; then PY0="$c"; break; fi
done
[ -n "$PY0" ] || fail "no python 3.11+"
"$PY0" -m venv "$WORK/venv" || fail "venv"
"$WORK/venv/bin/pip" -q install numpy blake3 jsonschema -e "$S/packages/soma-contract" 2>&1 | tail -2
PY=$WORK/venv/bin/python
"$PY" -c 'import numpy, blake3, soma_contract' || fail "python packages"

# Model: the MLX folder from the Hugging Face cache, imported to a GGUF in the scratch folder;
# else the GGUF Zebra made earlier. No download.
HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
SNAP=""
for d in "$HUB_CACHE/models--${MODEL_ID//\//--}"/snapshots/*/; do
  if [ -f "$d/config.json" ] && [ -f "$d/tokenizer.json" ] && ls "$d"/*.safetensors > /dev/null 2>&1; then SNAP=${d%/}; fi
done
if [ -n "$SNAP" ]; then
  "$Z" import "$SNAP" "$WORK/llama32-3b-mlx4.gguf" 2>&1 | tail -1 || fail "zebra import"
  MODEL=$WORK/llama32-3b-mlx4.gguf
elif [ -f "$HOME/Projects/Sex/models/llama32-3b-mlx4.gguf" ]; then
  MODEL=$HOME/Projects/Sex/models/llama32-3b-mlx4.gguf
else
  fail "Llama 3.2 3B is neither in the Hugging Face cache nor in ~/Projects/Sex/models"
fi
shasum -a 256 "$MODEL" | awk '{print $1}' > "$MACQ_OUT/model.sha256"

"$Z" serve "$MODEL" --port $PORT -c 8192 --timeout 1800 > "$MACQ_OUT/zebra-serve.log" 2>&1 &
ZPID=$!
for i in $(seq 90); do curl -sf localhost:$PORT/v1/models >/dev/null && break; sleep 2; done
kill -0 "$ZPID" 2>/dev/null && curl -sf localhost:$PORT/v1/models >/dev/null || fail "zebra did not come up"
URL=http://127.0.0.1:$PORT

# How fast is the encoder? (Embeddings are read on the CPU.)
SPEED=$("$PY" - "$URL" <<'PYEOF'
import json, sys, time, urllib.request
text = ("fn layout(types: &[u8]) -> usize { let mut off = 0; for t in types { off += *t as usize; } off }\n" * 40)[:4000]
t0 = time.time()
req = urllib.request.Request(sys.argv[1] + "/v1/embeddings", json.dumps({"model": "x", "input": text, "pooling": "last"}).encode(), {"Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
dt = time.time() - t0
print(f"{r['usage']['prompt_tokens'] / dt:.0f} tokens/s ({r['usage']['prompt_tokens']} tokens in {dt:.1f} s), vector size {len(r['data'][0]['embedding'])}")
PYEOF
) || SPEED="probe failed"
{
  echo "Commit: soma $(git -C "$S" rev-parse --short HEAD), Zebra $(git -C "$WORK/zebra" rev-parse --short HEAD). $(sw_vers -productName) $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB."
  echo "Model: $MODEL_ID as a Zebra GGUF. Encoder speed: $SPEED."
  echo
} >> "$R"

cd "$S"
run() {  # name, minutes, collect arguments...
  local name=$1 budget=$2; shift 2
  local t0=$(date +%s)
  "$PY" egm/jepa/collect.py "$name" --url "$URL" --out "$WORK/$name" --budget-min "$budget" "$@" 2>&1 | tee "$MACQ_OUT/collect-$name.log" | tail -3
  if [ -f "$WORK/$name/vectors.npz" ]; then
    "$PY" egm/jepa/fit.py "$WORK/$name" --out "$MACQ_OUT/$name.json" --save "$WORK/$name-predictor.egm.safetensors" \
      --reduced-out "$MACQ_OUT/$name-run" > "$MACQ_OUT/fit-$name.log" 2>&1
    # Verifier logs name folders of this machine.
    [ -f "$MACQ_OUT/$name-run/rows.jsonl" ] && sed -i '' -e "s#$WORK#\$WORK#g" -e "s#$HOME#~#g" "$MACQ_OUT/$name-run/rows.jsonl"
    # The predictor file (about 3 MB) is kept only when it won.
    grep -q '^ "verdict": "jepa beats logprob"' "$MACQ_OUT/$name.json" 2>/dev/null && cp "$WORK/$name-predictor.egm.safetensors" "$MACQ_OUT/"
    cat "$MACQ_OUT/$name.md" >> "$R" 2>/dev/null || echo "### $name: fit failed, see fit-$name.log" >> "$R"
  else
    echo "### $name: nothing collected, see collect-$name.log" >> "$R"
  fi
  echo "Collecting took $(( ($(date +%s) - t0) / 60 )) min." >> "$R"; echo >> "$R"
}
run struct 80 --n 400
run evals 110 --smoke
tail -40 "$R"
