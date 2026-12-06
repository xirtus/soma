#!/usr/bin/env bash
# macq: name=e2-llama32-3b-smoke-4k
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-c7630k
# macq: results=evals/reports/mac-llama32-3b-4k
# macq: min_free_gib=5
# macq: timeout_min=60
# macq: thread=Get the first real eval numbers (E2)
#
# Soma coding evals, --smoke, on Llama 3.2 3B Instruct MLX 4-bit served by Zebra
# (Metal) on the 16 GB MacBook. Uses only weights already on disk.
set -euo pipefail
ROOT="$PWD"
WORK="${TMPDIR:-/tmp}/macq-e2"; rm -rf "$WORK"; mkdir -p "$WORK"

# 1. The eval runner, from this thread's branch, in its own worktree.
git fetch -q origin claude/project-thread-c7630k
git worktree add -f --detach "$WORK/soma" FETCH_HEAD
trap '[ "${ZPID:-0}" -gt 0 ] && kill "$ZPID" 2>/dev/null || true; git -C "$ROOT" worktree remove --force "$WORK/soma" 2>/dev/null || true; git -C "${ZREPO:-/nonexistent}" worktree remove --force "$WORK/zebra" 2>/dev/null || true' EXIT

# 2. Zebra main at the commit the cloud runs used.
ZREPO="$HOME/Projects/Sex/sexwork/zebra-serve"
git -C "$ZREPO" fetch -q origin main
git -C "$ZREPO" worktree add -f --detach "$WORK/zebra" c9980da
(cd "$WORK/zebra" && cargo build --release --locked -p zebra-cli 2>&1 | tail -3)
Z="$WORK/zebra/target/release/zebra"

# 3. The model: re-import from the mlx-community folder if it is in the HF cache,
#    else use the GGUF Zebra already made from it.
SNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/* 2>/dev/null | head -1 || true)
if [ -n "$SNAP" ]; then "$Z" import "$SNAP" "$WORK/llama32-3b-mlx4.gguf"; MODEL="$WORK/llama32-3b-mlx4.gguf"
else MODEL="$HOME/Projects/Sex/models/llama32-3b-mlx4.gguf"; fi
shasum -a 256 "$MODEL" > "$MACQ_OUT/model.sha256"

# 4. Python 3.11+ with blake3 for the runner.
PY=""
for c in "$ROOT/.venv-fnords/bin/python" python3.13 python3.12 python3.11; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3,11))'; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "no python 3.11+"; exit 1; }
"$PY" -m venv "$WORK/venv"; "$WORK/venv/bin/pip" -q install blake3 jsonschema -e "$WORK/soma/packages/soma-contract"
PY="$WORK/venv/bin/python"

# 5. Serve and run.
"$Z" serve "$MODEL" --port 8093 -c 8192 --timeout 1800 > "$MACQ_OUT/zebra-serve.log" 2>&1 &
ZPID=$!
for i in $(seq 60); do curl -sf localhost:8093/v1/models >/dev/null && break; sleep 2; done
cd "$WORK/soma"
"$PY" evals/soma-eval run --smoke --jobs 1 --max-tokens 4096 --temperature 0 --request-timeout 1800 \
  --endpoint http://127.0.0.1:8093/v1 --model llama32-3b-mlx4 \
  --out "$MACQ_OUT/llama32-3b-mlx4.smoke.4k.json" --transcripts "$MACQ_OUT/transcripts" \
  2>&1 | tee "$MACQ_OUT/run.log"
