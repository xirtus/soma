# macq: name=fnords-compare-qwen3-1.7b
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-95a2lm
# macq: results=docs/macq/fnords-compare-qwen3-1.7b
# macq: min_free_gib=6
# macq: timeout_min=240
# macq: swap_storm_gib=6
# macq: thread=Build Fnords compression pipeline v0
#
# Repeats the Qwen3-0.6B comparison on Qwen3-1.7B: does plain 4-bit + DWQ + LoRA still win, and
# do measured bit plans still only pay off below 4.5 bits per weight? Downloads Qwen/Qwen3-1.7B
# (open weights, about 3.4 GB; approved by Andreas) if it is not cached. Calibration text is the
# existing file built from ~/Projects and stays on the Mac: only counts and metrics go to $MACQ_OUT.
set -uo pipefail
REPO=$PWD
SRC=$HOME/Projects/soma/fnords-compare-src
WORK=$HOME/Projects/soma/fnords-runs
mkdir -p "$WORK"

git fetch -q origin claude/project-thread-95a2lm
git worktree remove --force "$SRC" 2>/dev/null
git worktree add -q --detach "$SRC" FETCH_HEAD || exit 1
source "$REPO/.venv-fnords/bin/activate"
export PYTHONPATH="$SRC/packages/mlx-recover/src:$SRC/packages/soma-contract"
cd "$SRC/packages/mlx-recover" || exit 1
fnords() { python -m mlx_recover.cli "$@"; }

{
  echo "# Fnords comparison on Qwen3-1.7B"
  echo
  echo "Commit: $(git rev-parse --short HEAD). $(python -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)')"
  echo
} > "$MACQ_OUT/RESULTS.md"

# Model: fetch once if missing, then stay offline.
if ! HF_HUB_OFFLINE=1 python -c 'from huggingface_hub import snapshot_download as d; d("Qwen/Qwen3-1.7B")' 2>/dev/null; then
  free_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}')
  if [ "$free_gb" -lt 15 ]; then echo "Only ${free_gb} GB disk free, not downloading." >> "$MACQ_OUT/RESULTS.md"; exit 3; fi
  HF_HUB_OFFLINE=0 python -c 'from huggingface_hub import snapshot_download as d; d("Qwen/Qwen3-1.7B", allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"])' || exit 1
fi
export HF_HUB_OFFLINE=1

# The teacher dump is tied to the exact calibration rows, so an existing calib file is reused:
# finished stages are skipped and only new branches of the recipe run.
if [ ! -s "$WORK/calib.jsonl" ]; then
  fnords calib "$HOME/Projects" --skip 'Sex*/*' --skip 'sex*/*' --skip 'soma/*' --skip '*/evals/*' --out "$WORK/calib.jsonl" --max-rows 1500 > "$MACQ_OUT/calib_summary.json" || exit 1
fi
mkdir -p runs && ln -sf "$WORK/calib.jsonl" runs/calib.jsonl

RECIPE=recipes/compare-qwen3-1.7b.yaml
OUT="$WORK/compare-qwen3-1.7b"
fnords run "$RECIPE" --workdir "$OUT" --traceback
code=$?

{
  echo "Run exit code: $code"
  echo
  echo '```'
  fnords compare "$RECIPE" --workdir "$OUT"
  echo '```'
  echo
  echo "## Per-stage results"
  echo
  echo '```'
  fnords status "$RECIPE" --workdir "$OUT" -v
  echo '```'
} >> "$MACQ_OUT/RESULTS.md"
cp "$OUT/state.json" "$MACQ_OUT/state.json" 2>/dev/null
for p in plan_45 plan_40; do
  cp "$OUT/stages/$p/bit_plan.json" "$MACQ_OUT/$p.bit_plan.json" 2>/dev/null
done
exit $code
