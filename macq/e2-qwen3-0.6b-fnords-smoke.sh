#!/usr/bin/env bash
# macq: name=e2-qwen3-0.6b-fnords-smoke
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-c7630k
# macq: results=evals/reports/mac-qwen3-0.6b
# macq: min_free_gib=5
# macq: timeout_min=180
# macq: thread=Get the first real eval numbers (E2)
#
# Soma coding evals, --smoke, through Zebra (Metal), thinking off:
#   1. Qwen3-0.6B bf16 (the Fnords teacher), from the HF cache
#   2. the Fnords smoke-qwen3-0.6b output already on this Mac (5.1 bpw + DWQ + LoRA),
#      dequantized and LoRA-fused by mlx_lm (same function, float weights), because
#      Zebra cannot load MLX mixed-bit folders yet.
#   3. teacher-forced loss of the reference fixes under both (evals/reports/solution_nll.py),
#      a finer signal than pass rate for models this small.
# Uses only weights already on disk.
set -euo pipefail
ROOT="$PWD"
WORK="${TMPDIR:-/tmp}/macq-e2q"; rm -rf "$WORK"; mkdir -p "$WORK"
ZREPO="$HOME/Projects/Sex/sexwork/zebra-serve"
cleanup() {
  kill ${ZPID:-0} 2>/dev/null || true
  git -C "$ROOT" worktree remove --force "$WORK/soma" 2>/dev/null || true
  git -C "$ZREPO" worktree remove --force "$WORK/zebra" 2>/dev/null || true
}
trap cleanup EXIT

git fetch -q origin claude/project-thread-c7630k
git worktree add -f --detach "$WORK/soma" FETCH_HEAD
S="$WORK/soma"

# Zebra with --no-think (xirtus/zebra branch claude/project-thread-c7630k).
git -C "$ZREPO" fetch -q origin claude/project-thread-c7630k
git -C "$ZREPO" worktree add -f --detach "$WORK/zebra" c2b6ea1
(cd "$WORK/zebra" && cargo build --release --locked -p zebra-cli 2>&1 | tail -3)
Z="$WORK/zebra/target/release/zebra"

PY=""
for c in python3.13 python3.12 python3.11 "$ROOT/.venv-fnords/bin/python"; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3,11))'; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "no python 3.11+"; exit 1; }
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/pip" -q install blake3 gguf safetensors numpy mlx "mlx-lm>=0.32"
PY="$WORK/venv/bin/python"

# Teacher.
SNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/* | head -1)
"$PY" "$S/macq/hf_qwen3_to_gguf.py" "$SNAP" "$WORK/qwen3-0.6b-bf16.gguf"

# Fnords output: newest smoke-qwen3-0.6b workdir on this Mac.
WD=$(find "$ROOT" "$HOME/Projects/soma" -maxdepth 8 -type f -path '*smoke-qwen3-0.6b/state.json' -print0 2>/dev/null \
     | xargs -0 ls -t 2>/dev/null | head -1 | xargs -I{} dirname {})
[ -n "$WD" ] || { echo "no smoke-qwen3-0.6b workdir found"; exit 1; }
echo "fnords workdir: $WD" | tee "$MACQ_OUT/fnords-source.txt"
cp "$WD/state.json" "$MACQ_OUT/fnords-state.json"
M="$WD/stages/recover_dwq/model"; A="$WD/stages/recover_lora/adapter"
[ -d "$M" ] || { echo "missing $M"; ls "$WD/stages"; exit 1; }
du -sh "$M" "$A" 2>/dev/null | tee -a "$MACQ_OUT/fnords-source.txt"
if [ -f "$A/adapters.safetensors" ]; then
  "$PY" -m mlx_lm fuse --model "$M" --adapter-path "$A" --save-path "$WORK/fnords-float" --dequantize
else
  echo "no LoRA adapter (discarded by its gate): DWQ model only" | tee -a "$MACQ_OUT/fnords-source.txt"
  "$PY" -m mlx_lm convert --hf-path "$M" --mlx-path "$WORK/fnords-float" -d
fi
"$PY" "$S/macq/hf_qwen3_to_gguf.py" "$WORK/fnords-float" "$WORK/qwen3-0.6b-fnords-5.1bpw.gguf"

run() {  # name gguf
  "$Z" serve "$2" --port 8094 -c 8192 --timeout 1800 --no-think --no-cache > "$MACQ_OUT/zebra-$1.log" 2>&1 &
  ZPID=$!
  for i in $(seq 60); do curl -sf localhost:8094/v1/models >/dev/null && break; sleep 2; done
  (cd "$S" && "$PY" evals/soma-eval run --smoke --jobs 1 --max-tokens 2048 --temperature 0 --request-timeout 1800 \
    --endpoint http://127.0.0.1:8094/v1 --model "$1" --out "$MACQ_OUT/$1.smoke.json" \
    --transcripts "$MACQ_OUT/transcripts-$1" 2>&1 | tee "$MACQ_OUT/run-$1.log") || true
  kill $ZPID; wait $ZPID 2>/dev/null || true; ZPID=0
}
run qwen3-0.6b-bf16 "$WORK/qwen3-0.6b-bf16.gguf"
run qwen3-0.6b-fnords-5.1bpw "$WORK/qwen3-0.6b-fnords-5.1bpw.gguf"

# Loss on the reference fixes (MLX, Metal), teacher vs Fnords output as it ships (quantized + adapter).
ADAPTER_ARG=(); [ -f "$A/adapters.safetensors" ] && ADAPTER_ARG=(--adapter "$A")
(cd "$S" && "$PY" evals/reports/solution_nll.py --smoke --name qwen3-0.6b-bf16 --model "$SNAP" --out "$MACQ_OUT/nll-qwen3-0.6b-bf16.json") 2>&1 | tee "$MACQ_OUT/nll.log"
(cd "$S" && "$PY" evals/reports/solution_nll.py --smoke --name qwen3-0.6b-fnords-5.1bpw --model "$M" ${ADAPTER_ARG[@]+"${ADAPTER_ARG[@]}"} --out "$MACQ_OUT/nll-qwen3-0.6b-fnords-5.1bpw.json") 2>&1 | tee -a "$MACQ_OUT/nll.log"
"$PY" "$S/evals/reports/partial.py" "qwen3-0.6b-bf16=$MACQ_OUT/transcripts-qwen3-0.6b-bf16" "fnords-5.1bpw=$MACQ_OUT/transcripts-qwen3-0.6b-fnords-5.1bpw" > "$MACQ_OUT/partial.md" || true
