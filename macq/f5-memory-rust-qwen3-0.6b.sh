# macq: name=f5-memory-rust-qwen3-0.6b
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-8z20ds
# macq: results=docs/macq/f5-memory-rust-qwen3-0.6b
# macq: min_free_gib=5
# macq: timeout_min=45
# macq: swap_storm_gib=6
# macq: thread=Cut Fnords memory use (F5)
#
# F5 gate: the Qwen3-0.6B smoke recipe must peak under 6 GB. Runs recipes/smoke-qwen3-0.6b.yaml
# (cached Qwen/Qwen3-0.6B, no download) from this branch in its own worktree, one process at a
# time, under /usr/bin/time -l:
#   A  python, memory fixes off (runs last) (full logits, no checkpointing, uncapped MLX cache): the old shape
#   B  python, defaults (chunked logits, checkpointed blocks, 1 GB cache cap)
#   C  python, defaults + layerwise teacher dump
#   D  rust fnords-rs (--features mlx), defaults
# Only metrics go into $MACQ_OUT; calibration text stays on the Mac.
set -uo pipefail
F5_VARIANTS=D  # Rust only: the Python variants are in docs/macq/f5-memory-qwen3-0.6b
REPO=$PWD
SRC=$HOME/Projects/soma/f5-memory-src
WORK=$HOME/Projects/soma/fnords-runs/f5-memory
mkdir -p "$WORK"
export HF_HUB_OFFLINE=1
R="$MACQ_OUT/RESULTS.md"
note() { echo "$*" | tee -a "$R"; }

git fetch -q origin claude/project-thread-8z20ds || { note "FAILED: git fetch"; exit 1; }
git worktree remove --force "$SRC" 2>/dev/null
git worktree add -q --detach "$SRC" FETCH_HEAD || exit 1
source "$REPO/.venv-fnords/bin/activate"
export PYTHONPATH="$SRC/packages/mlx-recover/src:$SRC/packages/soma-contract"
cd "$SRC/packages/mlx-recover" || exit 1

note "# F5: Fnords memory on Qwen3-0.6B ($(date -u +%FT%TZ))"
note ""
note "Commit $(git rev-parse --short HEAD). $(python -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)'). $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB."

CAL=$HOME/Projects/soma/fnords-runs/calib.jsonl
if [ ! -s "$CAL" ]; then
  python -m mlx_recover.cli calib "$HOME/Projects" --out "$CAL" --max-rows 1500 > /dev/null || { note "FAILED: calib"; exit 1; }
fi
mkdir -p runs && ln -sf "$CAL" runs/calib.jsonl
RECIPE=recipes/smoke-qwen3-0.6b.yaml

summary() {  # $1 = variant, $2 = workdir, $3 = time -l output, $4 = exit code, $5 = seconds
  python - "$1" "$2" "$3" "$4" "$5" >> "$R" <<'PY'
import json, re, sys
name, wd, tl, code, secs = sys.argv[1:]
txt = open(tl).read() if tl else ""
def grab(label):
    m = re.search(r"(\d+)\s+" + label, txt)
    return int(m.group(1)) / 2**30 if m else None
fp, rss = grab("peak memory footprint"), grab("maximum resident set size")
print(f"\n## {name}\n\nexit {code}, {secs} s wall; process peak footprint "
      f"{fp:.2f} GB, max RSS {rss:.2f} GB\n" if fp is not None else f"\n## {name}\n\nexit {code}, {secs} s (no time -l output)\n")
try:
    st = json.load(open(wd + "/state.json"))
except OSError:
    print("no state.json"); sys.exit()
print("| stage | status | s | MLX peak GB | footprint GB (lifetime max) | RSS GB |\n|---|---|---|---|---|---|")
for k, v in st["stages"].items():
    print(f"| {k} | {v['status']} | {v.get('seconds')} | {v.get('peak_memory_gb')} | {v.get('max_footprint_gb', '')} | {v.get('max_rss_gb', '')} |")
g = st["stages"].get("gate_final", {}).get("result", {}).get("metrics", {})
if g:
    print(f"\ngate_final: ppl_ratio {g.get('ppl_ratio'):.3f}, kl {g.get('kl'):.4f}, top1 {g.get('top1_agreement'):.3f}, bpw {g.get('bits_per_weight')}")
for s in ("recover_dwq", "recover_lora"):
    r = st["stages"].get(s, {}).get("result", {})
    if r:
        print(f"{s}: kl {r.get('kl_before'):.4f} -> {r.get('kl_after'):.4f} (improved {r.get('improved')})")
if fp is not None:
    print(f"\n**F5 gate (peak footprint < 6 GB): {'PASS' if fp < 6 else 'FAIL'}**")
PY
}

run_py() {  # $1 = variant name, then env assignments
  local name=$1; shift
  local wd="$WORK/$name"; rm -rf "$wd"
  local t0=$(date +%s)
  env "$@" /usr/bin/time -l python -m mlx_recover.cli run "$RECIPE" --workdir "$wd" --traceback > "$MACQ_OUT/$name.log" 2> "$MACQ_OUT/$name.time"
  local code=$?
  summary "$name" "$wd" "$MACQ_OUT/$name.time" "$code" "$(( $(date +%s) - t0 ))"
  cp "$wd/state.json" "$MACQ_OUT/$name.state.json" 2>/dev/null
}

VARIANTS=${F5_VARIANTS:-B C D A}  # the D-only job sets this
want() { case " $VARIANTS " in *" $1 "*) return 0;; esac; return 1; }
want B && run_py B-python-fixed FNORDS_LAYERWISE=0
want C && run_py C-python-layerwise FNORDS_LAYERWISE=1

# D: the Rust pipeline, same recipe.
if want D; then
cd "$SRC/crates/fnords-rs" || exit 1
if cargo build --release --features mlx > "$MACQ_OUT/D-rust-build.log" 2>&1; then
  BIN="$SRC/target/release/fnords"; [ -x "$BIN" ] || BIN="$SRC/crates/fnords-rs/target/release/fnords"
  cd "$SRC/packages/mlx-recover"
  wd="$WORK/D-rust-fixed"; rm -rf "$wd"; t0=$(date +%s)
  /usr/bin/time -l "$BIN" run "$RECIPE" --workdir "$wd" > "$MACQ_OUT/D-rust-fixed.log" 2> "$MACQ_OUT/D-rust-fixed.time"
  code=$?
  summary D-rust-fixed "$wd" "$MACQ_OUT/D-rust-fixed.time" "$code" "$(( $(date +%s) - t0 ))"
  cp "$wd/state.json" "$MACQ_OUT/D-rust-fixed.state.json" 2>/dev/null
else
  note ""; note "## D-rust-fixed"; note ""; note "cargo build failed: see D-rust-build.log"
fi
fi
# A last: with the fixes off and the cache uncapped it swaps (macq's swap guard stopped it on
# 2026-12-06 at +6.9 GiB swap, which is itself the "before" number).
cd "$SRC/packages/mlx-recover"
want A && run_py A-python-unfixed FNORDS_LOGIT_CHUNK=0 FNORDS_GRAD_CHECKPOINT=0 FNORDS_LAYERWISE=0 FNORDS_CACHE_GB=64
git -C "$REPO" worktree remove --force "$SRC" 2>/dev/null
exit 0
