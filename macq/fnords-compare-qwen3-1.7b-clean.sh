# macq: name=fnords-compare-qwen3-1.7b-clean
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-95a2lm
# macq: results=docs/macq/fnords-compare-qwen3-1.7b-clean
# macq: min_free_gib=5
# macq: timeout_min=240
# macq: swap_storm_gib=8
# macq: thread=Build Fnords compression pipeline v0
# macq: scratch=~/Projects/soma/fnords-runs/calib.jsonl
# macq: scratch=~/Projects/soma/fnords-runs/calib-clean.jsonl
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-0.6b
# macq: scratch=~/Projects/soma/fnords-compare-src
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/teacher_dump
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u4
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p45
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p45_dwq
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/p40
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u3g32
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/u3g32_dwq
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/plan_45
# macq: scratch=~/Projects/soma/fnords-runs/compare-qwen3-1.7b/stages/plan_40
#
# Reruns the Qwen3-1.7B comparison with clean calibration. The first run calibrated on all of
# ~/Projects, which holds the SexOS sources and soma/evals that the coding eval tasks and their
# reference fixes come from, so code-loss gates on its outputs were not meaningful. This builds
# calib-clean.jsonl without those folders and reruns in the same workdir (stages are overwritten). Calibration text stays on the Mac: only counts and metrics go to $MACQ_OUT.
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

# Model: must already be in the Hugging Face cache (config plus weights); this job never downloads.
SNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/*/ 2>/dev/null | head -1)
if [ -z "$SNAP" ] || [ ! -s "$SNAP/config.json" ] || ! ls "$SNAP"/*.safetensors >/dev/null 2>&1; then
  echo "Qwen/Qwen3-1.7B is not in the Hugging Face cache." >> "$MACQ_OUT/RESULTS.md"; exit 3
fi
export HF_HUB_OFFLINE=1
# Memory: layer-by-layer teacher dump and a small MLX buffer cache. Neither changes results.
export FNORDS_LAYERWISE=1 FNORDS_CACHE_GB=0.5

# Calibration without the eval sources. The teacher dump depends on the calibration rows, so every
# stage reruns.
CALIB="$WORK/calib-clean.jsonl"
if [ ! -s "$CALIB" ]; then
  fnords calib "$HOME/Projects" --skip 'Sex*/*' --skip 'sex*/*' --skip 'soma/*' --skip '*/evals/*' --out "$CALIB" --max-rows 1500 > "$MACQ_OUT/calib_summary.json" || exit 1
fi
# Audit: no row may contain an eval task's prompt or reference fix.
python - "$CALIB" "$SRC" > "$MACQ_OUT/calib_audit.json" <<'PY' || exit 4
import json, sys
from pathlib import Path
rows = [json.loads(l).get("text", "") for l in open(sys.argv[1]) if l.strip()]
hay = "\n".join(rows)
hits, probes = 0, 0
for f in Path(sys.argv[2], "evals", "tasks").rglob("*"):
    if not f.is_file() or f.suffix not in {".rs", ".md", ".txt", ".patch", ".diff", ".toml"}:
        continue
    lines = [l.strip() for l in f.read_text("utf-8", errors="replace").splitlines() if len(l.strip()) >= 60]
    for l in lines[:: max(1, len(lines) // 20)][:20]:
        probes += 1
        hits += l in hay
print(json.dumps({"rows": len(rows), "probe_lines": probes, "probe_hits": hits}))
sys.exit(1 if probes and hits / probes > 0.05 else 0)
PY
mkdir -p runs && ln -sf "$CALIB" runs/calib.jsonl

RECIPE=recipes/compare-qwen3-1.7b.yaml
OUT="$WORK/compare-qwen3-1.7b"
# Leftovers of the first (leaked calibration) run and of the killed rerun must not be mistaken for
# results of this one.
rm -rf "$OUT"

report() {
  cp "$OUT/state.json" "$MACQ_OUT/state.json" 2>/dev/null  # first: the queue allows 20 s after TERM
  {
    echo "Run exit code: $1"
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
  } >> "$MACQ_OUT/RESULTS.md" 2>&1
}
# If the queue stops the job (time or swap limit), still write what finished.
trap 'kill $pid 2>/dev/null; report "stopped by the queue"; exit 143' TERM

# One process per stage, so each stage starts from an empty heap. Finished stages are skipped.
code=0
for id in $(python -c 'import sys; from mlx_recover.recipe import load_recipe; from mlx_recover import runner; print(" ".join(p.id for p in runner.plan(load_recipe(sys.argv[1]))))' "$RECIPE"); do
  fnords run "$RECIPE" --workdir "$OUT" --until "$id" --traceback &
  pid=$!
  wait $pid
  code=$?
  [ $code -ne 0 ] && break
done
report "$code"
for p in plan_45 plan_40; do
  cp "$OUT/stages/$p/bit_plan.json" "$MACQ_OUT/$p.bit_plan.json" 2>/dev/null
done
# Cleanup is in the scratch= headers: calibration text, the teacher dump and every stage except
# u4_dwq, u4_lora, p40_dwq and p40_lora, which the coding eval gate reads next.
exit $code
