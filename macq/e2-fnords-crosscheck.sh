#!/usr/bin/env bash
# macq: name=e2-fnords-crosscheck
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-c7630k
# macq: results=evals/reports/mac-qwen3-0.6b-crosscheck
# macq: min_free_gib=5
# macq: timeout_min=90
# macq: thread=Get the first real eval numbers (E2)
#
# The Fnords smoke-qwen3-0.6b output collapsed on Zebra (0 builds, 13 no_patch) while its loss on
# the reference fixes is only 1.34x the teacher's. Is that the model or Zebra's mixed-bit + LoRA path?
#   A. the same model + adapter served by mlx_lm.server (MLX's own kernels), thinking off
#   B. Zebra, mixed-bit import with NO adapter mounted (DWQ only)
set -euo pipefail
ROOT="$PWD"
WORK="${TMPDIR:-/tmp}/macq-e2x"; rm -rf "$WORK"; mkdir -p "$WORK"
ZREPO="$HOME/Projects/Sex/sexwork/zebra-serve"
cleanup() {
  [ "${ZPID:-0}" -gt 0 ] && kill "$ZPID" 2>/dev/null || true
  git -C "$ROOT" worktree remove --force "$WORK/soma" 2>/dev/null || true
  git -C "$ZREPO" worktree remove --force "$WORK/zebra" 2>/dev/null || true
}
trap cleanup EXIT
git fetch -q origin claude/project-thread-c7630k
git worktree add -f --detach "$WORK/soma" FETCH_HEAD
S="$WORK/soma"
git -C "$ZREPO" fetch -q origin main
git -C "$ZREPO" worktree add -f --detach "$WORK/zebra" FETCH_HEAD
(cd "$WORK/zebra" && cargo build --release --locked -p zebra-cli 2>&1 | tail -3)
Z="$WORK/zebra/target/release/zebra"
PY=""
for c in python3.13 python3.12 python3.11 "$ROOT/.venv-fnords/bin/python"; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3,11))'; then PY="$c"; break; fi
done
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/pip" -q install blake3 jsonschema -e "$S/packages/soma-contract" mlx "mlx-lm>=0.32"
PY="$WORK/venv/bin/python"
WD="$ROOT/packages/mlx-recover/runs/smoke-qwen3-0.6b"
M="$WD/stages/recover_dwq/model"; A="$WD/stages/recover_lora/adapter"
"$PY" -m mlx_lm --version 2>/dev/null | tee "$MACQ_OUT/versions.txt" || true

evalrun() {  # name port
  for i in $(seq 90); do curl -sf "localhost:$2/v1/models" >/dev/null && break; sleep 2; done
  (cd "$S" && "$PY" evals/soma-eval run --smoke --jobs 1 --max-tokens 2048 --temperature 0 --request-timeout 1800 \
    --endpoint "http://127.0.0.1:$2/v1" --model "$1" --out "$MACQ_OUT/$1.smoke.json" \
    --transcripts "$MACQ_OUT/transcripts-$1" 2>&1 | tee "$MACQ_OUT/run-$1.log") || true
  kill "$ZPID"; wait "$ZPID" 2>/dev/null || true; ZPID=0
}

# A. mlx_lm.server, model + adapter.
"$PY" -m mlx_lm server --model "$M" --adapter-path "$A" --port 8096 --temp 0 \
  --chat-template-args '{"enable_thinking": false}' > "$MACQ_OUT/mlx-server.log" 2>&1 &
ZPID=$!
evalrun fnords-5.1bpw-lora-mlxlm 8096

# B. Zebra, no adapter.
"$Z" import "$M" "$WORK/fnords-5.1bpw-dwq.gguf"
"$Z" serve "$WORK/fnords-5.1bpw-dwq.gguf" --port 8097 -c 8192 --timeout 1800 --no-think --no-cache > "$MACQ_OUT/zebra-dwq.log" 2>&1 &
ZPID=$!
evalrun fnords-5.1bpw-dwq-zebra 8097

"$PY" "$S/evals/reports/partial.py" "mlxlm+lora=$MACQ_OUT/transcripts-fnords-5.1bpw-lora-mlxlm" "zebra-dwq-only=$MACQ_OUT/transcripts-fnords-5.1bpw-dwq-zebra" > "$MACQ_OUT/partial.md" || true
