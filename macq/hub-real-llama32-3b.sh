#!/usr/bin/env bash
# macq: name=hub-real-llama32-3b
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-wqb2l6
# macq: results=docs/macq/hub-real-llama32-3b
# macq: min_free_gib=5
# macq: timeout_min=200
# macq: swap_storm_gib=4
# macq: thread=Run the hub on v0.2 crafts with a real model
# macq: scratch=~/Projects/soma/fnords-runs/hub-real
#
# The whole community loop once, with a real model, on the 16 GB MacBook:
#   1. `soma work` + `soma sleep`: one night on Llama 3.2 3B Instruct MLX 4-bit makes a nightly
#      craft (soma.craft/0.2) that passed the bundle's own held-out gate (mlx-lm trains and serves).
#   2. macq/hub_real_run.sh: the author signs it; soma-hub serves the base with Zebra (Metal),
#      measures base and base + craft on its own held-out tasks from the eval suite, signs a hub
#      receipt and publishes; a second node pulls the craft and runs its own gate, also on Zebra.
# Nothing is kept on the Mac: worktrees, builds, the bundle, the hub and the GGUF are scratch.
# The model stays in the Hugging Face cache (downloaded once if missing; open weights).
set -uo pipefail
REPO=$PWD
BRANCH=claude/project-thread-wqb2l6
WORK=$HOME/Projects/soma/fnords-runs/hub-real
ZREPO=$HOME/Projects/Sex/sexwork/zebra-serve
MODEL_ID=mlx-community/Llama-3.2-3B-Instruct-4bit
rm -rf "$WORK"; mkdir -p "$WORK"
redact() { [ -x "${PY:-}" ] && [ -f "${SOMA:-/nonexistent}/macq/redact_paths.py" ] && "$PY" "$SOMA/macq/redact_paths.py" "$MACQ_OUT" "$WORK=\$WORK" "$HOME=~"; }
cleanup() {
  redact
  git -C "$REPO" worktree remove --force "$WORK/soma" 2>/dev/null
  git -C "$ZREPO" worktree remove --force "$WORK/zebra" 2>/dev/null
  pkill -f "$WORK/" 2>/dev/null
  true
}
trap cleanup EXIT
R="$MACQ_OUT/RESULTS.md"
fail() { echo; echo "**Stopped: $***" | tee -a "$R"; exit 1; }
echo "# The hub with a real model: Llama 3.2 3B, Zebra, held-out eval tasks" > "$R"; echo >> "$R"

# Code: this branch of soma, Zebra main.
git fetch -q origin "$BRANCH" || fail "git fetch soma"
git worktree add -q -f --detach "$WORK/soma" FETCH_HEAD || fail "soma worktree"
SOMA=$WORK/soma
git -C "$ZREPO" fetch -q origin main || fail "git fetch zebra"
git -C "$ZREPO" worktree add -q -f --detach "$WORK/zebra" FETCH_HEAD || fail "zebra worktree"
(cd "$WORK/zebra" && cargo build --release --locked -p zebra-cli 2>&1 | tail -2) || fail "zebra build"
(cd "$SOMA" && cargo build --release -p soma-hub 2>&1 | tail -2) || fail "soma-hub build"
ZEBRA=$WORK/zebra/target/release/zebra
HUB=$SOMA/target/release/soma-hub
[ -x "$ZEBRA" ] && [ -x "$HUB" ] || fail "binaries missing"

# Python: the shared MLX venv, plus the few small packages the harness and the eval runner need.
PY=$REPO/.venv-fnords/bin/python
[ -x "$PY" ] || fail "no .venv-fnords"
"$PY" -c 'import mlx_lm' 2>/dev/null || "$PY" -m pip -q install mlx-lm || fail "mlx-lm"
"$PY" -c 'import blake3, jsonschema, tomli_w' 2>/dev/null || "$PY" -m pip -q install blake3 jsonschema tomli-w || fail "pip"
export PYTHONPATH="$SOMA/packages/soma-harness:$SOMA/packages/soma-contract"
soma() { "$PY" -m soma.cli "$@"; }

# Model: from the Hugging Face cache, found by hand (an offline snapshot_download refuses a
# snapshot that lacks README.md or .gitattributes, although the weights are all there). Fetched
# once only if no snapshot has a config and weights.
HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
snap() {
  local d
  for d in "$HUB_CACHE/models--${MODEL_ID//\//--}"/snapshots/*/; do
    if [ -f "$d/config.json" ] && [ -f "$d/tokenizer.json" ] && ls "$d"/*.safetensors > /dev/null 2>&1; then echo "${d%/}"; return 0; fi
  done
  return 1
}
SNAP=$(snap)
if [ -z "$SNAP" ]; then
  free_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}')
  [ "$free_gb" -ge 8 ] || fail "only ${free_gb} GB disk free, not downloading the model"
  HF_HUB_OFFLINE=0 "$PY" -c 'import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1])' "$MODEL_ID" || fail "model download"
  SNAP=$(snap)
fi
[ -n "$SNAP" ] || fail "model not found"
export HF_HUB_OFFLINE=1
# A plain folder of hard links: a cache snapshot is symlinks, which the tree hash refuses.
BASE=$WORK/base
"$PY" - "$SNAP" "$BASE" <<'PYEOF' || fail "base folder"
import os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst)
for n in sorted(os.listdir(src)):
    p = os.path.realpath(os.path.join(src, n))
    if n.startswith(".") or not os.path.isfile(p):
        continue
    try:
        os.link(p, os.path.join(dst, n))
    except OSError:
        shutil.copy(p, os.path.join(dst, n))
PYEOF

{
  echo "Commit: soma $(git -C "$SOMA" rev-parse --short HEAD), Zebra $(git -C "$WORK/zebra" rev-parse --short HEAD). $("$PY" -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__ + ", mlx-lm", mlx_lm.__version__)'). $(sw_vers -productName) $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB."
  echo
  echo "## The night that made the craft"
  echo
} >> "$R"

# 1. One day and one night, as in packages/soma-harness/README.md (mlx-lm serves and trains).
B=$WORK/demo.soma
soma init "$B" --name demo --base-id "$MODEL_ID" --base-path "$BASE" --quantization mlx-4bit > /dev/null || fail "soma init"
soma sleep -C "$B" --init --evals-dir "$SOMA/evals" --base-path "$BASE" > /dev/null || fail "sleep --init"
sed -i '' 's/^max_tasks = 40/max_tasks = 48/' "$B/sleep.toml"
t0=$(date +%s)
(cd "$SOMA" && soma work -C "$B" --gen struct-layout:10 --gen frame:10 --serve) 2>&1 | tail -4 | tee "$MACQ_OUT/day.txt"
(cd "$SOMA" && soma sleep -C "$B") 2>&1 | tee "$MACQ_OUT/night.txt" | tail -15
NIGHT=${PIPESTATUS[0]}
NIGHT_S=$(( $(date +%s) - t0 ))
REPORT=$(ls -d "$B"/sleep/nights/*/report.json 2>/dev/null | tail -1)
[ -n "$REPORT" ] && cp "$REPORT" "$MACQ_OUT/night-report.json"
"$PY" - "${REPORT:-/nonexistent}" "$NIGHT" "$NIGHT_S" >> "$R" <<'PYEOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except OSError:
    print(f"No night report (soma sleep exit {sys.argv[2]})."); sys.exit(0)
g = r.get("gate", {})
print(f"`soma work` (20 generated tasks) then `soma sleep`: outcome **{r.get('outcome')}** ({r.get('detail', '')}), exit {sys.argv[2]}, {int(sys.argv[3]) // 60} min for day and night.\n")
bc = g.get("by_category", {})
if bc:
    fams = sorted({f for v in bc.values() for f in v})
    print("The bundle's own held-out gate (mlx_lm.server, tasks passed):\n")
    print("| | " + " | ".join(fams) + " |\n|---|" + "---|" * len(fams))
    for who in ("baseline", "candidate"):
        print(f"| {'base alone' if who == 'baseline' else 'base + craft'} | " + " | ".join(f"{bc[who][f]['passed']}/{bc[who][f]['total']}" if f in bc.get(who, {}) else "-" for f in fams) + " |")
    print()
PYEOF
CRAFT=$(ls -d "$B"/crafts/*.craft 2>/dev/null | head -1)
if [ "$NIGHT" != 0 ] || [ -z "$CRAFT" ]; then
  fail "the night did not promote a craft (exit $NIGHT), so there is nothing to submit; see night.txt"
fi
cp "$CRAFT/craft.toml" "$MACQ_OUT/nightly-craft.toml"

# 2. The hub, the second node. Zebra serves everything from here on.
SOMA=$SOMA PY=$PY HUB=$HUB ZEBRA=$ZEBRA BASE_DIR=$BASE MODEL=$WORK/llama32-3b-mlx4.gguf BASE_ID=$MODEL_ID QUANT=mlx-4bit \
  CRAFT=$CRAFT WORK=$WORK/hubrun OUT=$MACQ_OUT N_PER_FAMILY=12 NODE_N=6 MAX_TOKENS=1024 \
  bash "$SOMA/macq/hub_real_run.sh"
