# macq: name=release-qwen3-1.7b
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-omzmqo
# macq: results=docs/macq/release-qwen3-1.7b
# macq: min_free_gib=4
# macq: timeout_min=150
# macq: swap_storm_gib=6
# macq: thread=Ship the first community release
# macq: scratch=~/Projects/soma/fnords-runs/release-src-1.7b
# macq: scratch=~/Projects/soma/fnords-runs/release-qwen3-1.7b
#
# Rehearsal of the release recipe (uniform 4-bit, DWQ, unfused LoRA, .craft) on Qwen3-1.7B with
# public calibration text only (allenai/tulu-3-sft-mixture, first rows, fetched once). Checks that
# what the quickstart tells people to run works on a 16 GB Mac, and records the numbers a model
# card would quote. Nothing is kept on the Mac: the worktree and the run folder are scratch.
set -uo pipefail
REPO=$PWD
WORK=$HOME/Projects/soma/fnords-runs
SRC=$WORK/release-src-1.7b
OUT=$WORK/release-qwen3-1.7b
mkdir -p "$WORK"

git fetch -q origin claude/project-thread-omzmqo
git worktree remove --force "$SRC" 2>/dev/null
git worktree add -q --detach "$SRC" FETCH_HEAD || exit 1
source "$REPO/.venv-fnords/bin/activate"
export PYTHONPATH="$SRC/packages/mlx-recover/src:$SRC/packages/soma-contract"
cd "$SRC/packages/mlx-recover" || exit 1
fnords() { python -m mlx_recover.cli "$@"; }
python -c 'import datasets' 2>/dev/null || pip -q install datasets || exit 1

{
  echo "# Release recipe rehearsal: Qwen3-1.7B"
  echo
  echo "Commit: $(git rev-parse --short HEAD). $(python -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)'). $(sw_vers -productName) $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string)."
  echo
} > "$MACQ_OUT/RESULTS.md"

# Model: fetch once if missing (open weights, download approved earlier), then stay offline.
if ! HF_HUB_OFFLINE=1 python -c 'from huggingface_hub import snapshot_download as d; d("Qwen/Qwen3-1.7B")' 2>/dev/null; then
  free_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}')
  if [ "$free_gb" -lt 15 ]; then echo "Only ${free_gb} GB disk free, not downloading." >> "$MACQ_OUT/RESULTS.md"; exit 3; fi
  HF_HUB_OFFLINE=0 python -c 'from huggingface_hub import snapshot_download as d; d("Qwen/Qwen3-1.7B", allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"])' || exit 1
fi
export HF_HUB_OFFLINE=1
export FNORDS_DATA_CACHE="$OUT/calib-cache"   # inside the scratch run folder
mkdir -p "$FNORDS_DATA_CACHE"

RECIPE=recipes/release-qwen3-1.7b.yaml
start=$(date +%s)
fnords run "$RECIPE" --workdir "$OUT" --traceback
code=$?
secs=$(( $(date +%s) - start ))

{
  echo "Run exit code: $code, ${secs} s wall."
  echo
  echo '```'
  fnords compare "$RECIPE" --workdir "$OUT"
  echo '```'
  echo
  echo "## Sizes"
  echo
  echo '```'
  du -sh "$OUT/stages/u4_dwq/model" "$OUT"/*.craft 2>&1
  ls -l "$OUT/stages/u4_dwq/model" 2>&1
  echo '```'
  echo
  echo "## Per-stage results"
  echo
  echo '```'
  fnords status "$RECIPE" --workdir "$OUT" -v
  echo '```'
} >> "$MACQ_OUT/RESULTS.md"
cp "$OUT/state.json" "$OUT/base.json" "$MACQ_OUT/" 2>/dev/null
CRAFT=$(ls -d "$OUT"/*.craft 2>/dev/null | head -1)
if [ -n "$CRAFT" ]; then
  mkdir -p "$MACQ_OUT/craft"
  cp "$CRAFT/craft.toml" "$CRAFT/recipe.json" "$MACQ_OUT/craft/" 2>/dev/null
  cp -R "$CRAFT/receipts" "$MACQ_OUT/craft/" 2>/dev/null
  # What a user does next: load the 4-bit base with the adapter in stock mlx-lm and generate.
  {
    echo
    echo "## Generation check (stock mlx_lm, base + adapter)"
    echo
    echo '```'
    python -m mlx_lm generate --model "$OUT/stages/u4_dwq/model" --adapter-path "$CRAFT/adapters" \
      --prompt "Write a Rust function that returns the nth Fibonacci number." --max-tokens 200 2>&1 | tail -40
    echo '```'
    echo
    echo "## Craft verification"
    echo
    echo '```'
    python -c "import soma_contract as sc, json, sys; b=json.load(open('$OUT/base.json')); sc.verify_craft_dir('$CRAFT', base_hash=b['hash']); print('verify_craft_dir: ok'); print('craft hash', sc.craft_hash('$CRAFT')); print('base hash', b['hash'])" 2>&1
    echo '```'
  } >> "$MACQ_OUT/RESULTS.md"
fi
exit $code
