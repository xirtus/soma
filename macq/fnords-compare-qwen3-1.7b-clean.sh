# macq: name=fnords-compare-qwen3-1.7b-clean
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-95a2lm
# macq: results=docs/macq/fnords-compare-qwen3-1.7b-clean
# macq: min_free_gib=6
# macq: timeout_min=240
# macq: swap_storm_gib=6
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

# Model: fetch once if missing, then stay offline.
if ! HF_HUB_OFFLINE=1 python -c 'from huggingface_hub import snapshot_download as d; d("Qwen/Qwen3-1.7B")' 2>/dev/null; then
  free_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}')
  if [ "$free_gb" -lt 15 ]; then echo "Only ${free_gb} GB disk free, not downloading." >> "$MACQ_OUT/RESULTS.md"; exit 3; fi
  HF_HUB_OFFLINE=0 python -c 'from huggingface_hub import snapshot_download as d; d("Qwen/Qwen3-1.7B", allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"])' || exit 1
fi
export HF_HUB_OFFLINE=1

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
# Cleanup is in the scratch= headers: calibration text, the teacher dump and every stage except
# u4_dwq, u4_lora, p40_dwq and p40_lora, which the coding eval gate reads next.
exit $code
