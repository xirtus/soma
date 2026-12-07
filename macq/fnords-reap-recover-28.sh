#!/usr/bin/env bash
# macq: name=fnords-reap-recover-28
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-234mlb
# macq: results=docs/macq/fnords-reap-recover-28
# macq: min_free_gib=4
# macq: timeout_min=180
# macq: swap_storm_gib=6
# macq: thread=Recover quality after REAP pruning
# macq: scratch=~/Projects/soma/fnords-runs/reap-recover-28
#
# Two follow-ups to the recovery sweep on IBM Granite 3.1 1B-A400M (already on disk; nothing
# is downloaded):
#   A. 32 -> 28 experts recovered with DWQ at 5e-6 (the best rate so far) plus LoRA on the
#      attention layers. The sweep only tried 28 experts at 2e-5.
#   B. 32 -> 24 experts with a second seed (other calibration split and batches): DWQ at 2e-5
#      twice from the same input, and DWQ at 5e-6. In the sweep Rust and Python disagreed at
#      2e-5 (ratio 1.571 against 1.359) but agreed at 5e-6. The repeat shows how much one side
#      differs from itself; the second seed shows whether the gap is tied to one split.
# Python runs everything; Rust redoes the recovery stages and their gates on the same inputs.
# Calibration text stays on the Mac; only counts and metrics go into $MACQ_OUT.
# Builds its own worktree of this branch; never pushes code. Deletes its scratch folder.
#
# For a dry run off the Mac: REAPG_HERE=1 (use the current checkout), REAPG_PY, REAPG_MODEL,
# REAPG_WORK, REAPG_SEQ, REAPG_BATCHES, REAPG_SAMPLES, REAPG_LR1 (low), REAPG_LR2 (high),
# REAPG_LORA_LR.
set -uo pipefail
OUT="$MACQ_OUT"; SUM="$OUT/RESULTS.md"
log() { echo "$*" | tee -a "$SUM"; }
REPO="$PWD"
WORK="${REAPG_WORK:-$HOME/Projects/soma/fnords-runs}"; mkdir -p "$WORK"
if [ -z "${REAPG_HERE:-}" ]; then
  # A fixed worktree path, so cargo reuses the MLX build (a fresh path rebuilt it: 13 minutes).
  WT="$HOME/Projects/soma/reap-src"
  git fetch -q origin claude/project-thread-234mlb || { log "FAILED: git fetch"; exit 1; }
  git worktree remove --force "$WT" >/dev/null 2>&1
  git worktree add -q --detach "$WT" FETCH_HEAD || { log "FAILED: worktree"; exit 1; }
  cd "$WT"
  export CARGO_TARGET_DIR="$HOME/Projects/soma/.cargo-target-fnords"
else
  WT="$REPO"
fi
log "# Recovery after REAP pruning on Granite 3.1 1B-A400M: 28 experts at the best rate, and a second seed"
log ""
log "Commit $(git rev-parse --short HEAD), $(date)."

command -v cargo >/dev/null || { log "FAILED: cargo not installed"; exit 1; }
PY="${REAPG_PY:-$REPO/.venv-fnords/bin/python}"
[ -x "$PY" ] || { log "FAILED: $PY missing"; exit 1; }
export PYTHONPATH="$WT/packages/mlx-recover/src:$WT/packages/soma-contract"
log "$("$PY" -c 'import mlx.core as mx, mlx_lm; print("Python: mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)')"

MODEL="${REAPG_MODEL:-$WORK/granite-3.1-1b-a400m-mlx}"
[ -s "$MODEL/config.json" ] || { log "FAILED: $MODEL missing (run fnords-reap-granite first)"; exit 1; }
[ -s "$WORK/calib.jsonl" ] || { log "FAILED: $WORK/calib.jsonl missing"; exit 1; }
SEQ="${REAPG_SEQ:-513}"; NB="${REAPG_BATCHES:-32}"; NS="${REAPG_SAMPLES:-512}"
LO="${REAPG_LR1:-5.0e-6}"; HI="${REAPG_LR2:-2.0e-5}"; LLR="${REAPG_LORA_LR:-2.0e-5}"
# Blocks are recomputed in the backward pass: slower, but keeps training well inside 16 GB.
export FNORDS_GRAD_CHECKPOINT=1

RUN="$WORK/reap-recover-28"; rm -rf "${RUN:?}"; mkdir -p "$RUN/a" "$RUN/b"
recipe_head() {  # recipe_head LETTER SEED PRUNE_RATIO
  cat <<Y
name: reap-recover-28-$1-1b-a400m
base: $MODEL
workdir: $RUN/$1/py
seed: $2
data: {path: $WORK/calib.jsonl, num_samples: $NS, num_valid: 16, num_test: 32, max_seq_length: $SEQ, batch_size: 4}
stages:
  - {stage: teacher_dump, top_k: 64}
  - {stage: validate_gate, id: gate_base}
  - stage: quantize_mixed
    id: q4
    input: base
    default_bits: 4
    rules:
      - {match: "*embed_tokens", bits: 8}
      - {match: "*.router.layer", bits: 8}
  - {stage: validate_gate, id: gate_q4, baseline: gate_base, on_fail: warn}
  - {stage: reap_prune, id: reap, input: q4, prune_ratio: $3, num_batches: $NB}
  - {stage: validate_gate, id: gate_reap, baseline: gate_base, on_fail: warn}
Y
}
{ recipe_head a 123 0.125; cat <<Y; } >"$RUN/a/recipe.yaml"
  - {stage: recover_dwq, id: dwq_lo, input: reap, learning_rate: $LO}
  - {stage: validate_gate, id: gate_dwq_lo, baseline: gate_base, on_fail: warn}
  - {stage: recover_lora, id: lora, input: dwq_lo, max_bits: 4, match: ["*.self_attn.*"], rank: 16, scale: 2.0, learning_rate: $LLR}
  - {stage: validate_gate, id: gate_lora, baseline: gate_base, on_fail: warn}
Y
{ recipe_head b 124 0.25; cat <<Y; } >"$RUN/b/recipe.yaml"
  - {stage: recover_dwq, id: dwq_hi, input: reap, learning_rate: $HI}
  - {stage: validate_gate, id: gate_dwq_hi, baseline: gate_base, on_fail: warn}
  - {stage: recover_dwq, id: dwq_hi2, input: reap, learning_rate: $HI}
  - {stage: validate_gate, id: gate_dwq_hi2, baseline: gate_base, on_fail: warn}
  - {stage: recover_dwq, id: dwq_lo, input: reap, learning_rate: $LO}
  - {stage: validate_gate, id: gate_dwq_lo, baseline: gate_base, on_fail: warn}
Y

T0=$(date +%s)
cargo build --release --manifest-path crates/fnords-rs/Cargo.toml --features mlx --example mlx_dwq >"$OUT/build.log" 2>&1 \
  || { log "FAILED: cargo build (see build.log)"; tail -30 "$OUT/build.log"; exit 1; }
log "Rust build: $(( $(date +%s) - T0 ))s."
BIN="${CARGO_TARGET_DIR:-$WT/target}/release/examples/mlx_dwq"
TIME=(/usr/bin/time -l); /usr/bin/time -l true >/dev/null 2>&1 || TIME=()

# Each recipe runs a stretch at a time, and a model folder is deleted as soon as nothing later
# reads it (state.json keeps every gate's numbers). Scratch stays around 2 GB.
steps() {  # steps LETTER SIDE "until:drop,drop ..."
  local r=$1 side=$2 item until drops d
  for item in $3; do
    until=${item%%:*}; drops=${item#*:}
    if [ "$side" = py ]; then
      "${TIME[@]}" "$PY" -m mlx_recover.cli run "$RUN/$r/recipe.yaml" --traceback --until "$until" >>"$OUT/python.$r.log" 2>&1 || return 1
    else
      "${TIME[@]}" "$BIN" run "$RUN/$r/recipe.yaml" --workdir "$RUN/$r/rs" --until "$until" $REDO_ARG >>"$OUT/rust.$r.log" 2>&1 || return 1
      REDO_ARG=""
    fi
    for d in ${drops//,/ }; do
      rm -rf "${RUN:?}/${r:?}/${side:?}/stages/${d:?}/model" "${RUN:?}/${r:?}/${side:?}/stages/${d:?}/adapter"
    done
  done
}
peak() { awk '/maximum resident/ {if ($1 > m) m = $1} END {if (m) printf "%.1f GB", m/1073741824}' "$1"; }
FAIL=0
both() {  # both LETTER "arm steps" "stages Rust redoes"
  local r=$1 t0 code
  t0=$(date +%s)
  steps "$r" py "gate_reap:q4 $2"; code=$?
  log "Recipe $r, Python (all stages): exit $code in $(( $(date +%s) - t0 ))s, peak $(peak "$OUT/python.$r.log")."
  if [ $code -ne 0 ]; then tail -30 "$OUT/python.$r.log"; FAIL=1; return; fi
  # Rust: recovery stages and their gates, on Python's teacher dump and pruned 4-bit model
  # (linked, not copied).
  mkdir -p "$RUN/$r/rs/stages"
  for d in teacher_dump reap; do ln -s "$RUN/$r/py/stages/$d" "$RUN/$r/rs/stages/$d"; done
  sed "s|$RUN/$r/py/|$RUN/$r/rs/|g" "$RUN/$r/py/state.json" >"$RUN/$r/rs/state.json"
  REDO_ARG="--redo $3"
  t0=$(date +%s)
  steps "$r" rs "$2"; code=$?
  log "Recipe $r, Rust (recovery stages and their gates): exit $code in $(( $(date +%s) - t0 ))s, peak $(peak "$OUT/rust.$r.log")."
  if [ $code -ne 0 ]; then tail -30 "$OUT/rust.$r.log"; FAIL=1; fi
  log "Recipe $r scratch before cleanup: $(du -sh "$RUN/$r" | cut -f1)."
  cp "$RUN/$r/py/state.json" "$OUT/python.$r.state.json" 2>/dev/null
  cp "$RUN/$r/rs/state.json" "$OUT/rust.$r.state.json" 2>/dev/null
  rm -rf "${RUN:?}/${r:?}/py/stages" "${RUN:?}/${r:?}/rs/stages"
}
REDO_A="dwq_lo,gate_dwq_lo,lora,gate_lora"
REDO_B="dwq_hi,gate_dwq_hi,dwq_hi2,gate_dwq_hi2,dwq_lo,gate_dwq_lo"
both a "gate_dwq_lo: gate_lora:dwq_lo,lora" "$REDO_A"
both b "gate_dwq_hi:dwq_hi gate_dwq_hi2:dwq_hi2 gate_dwq_lo:dwq_lo" "$REDO_B"

log ""
"$PY" - "$OUT" "$LO" "$HI" <<'PYEOF' | tee -a "$SUM"
import json, os, re, sys
out, lo, hi = sys.argv[1:4]
def load(side, r):
    p = f"{out}/{side}.{r}.state.json"
    return json.load(open(p))["stages"] if os.path.exists(p) else {}
def m(side, g):
    e = side.get(g, {})
    return e.get("result", {}).get("metrics") if e.get("status") == "done" else None
recipes = {
    "a": ("A. 28 experts, seed 123", {"dwq_lo", "gate_dwq_lo", "lora", "gate_lora"},
          [("gate_base", "float, 32 experts (teacher)"), ("gate_q4", "4-bit, 32 experts"),
           ("gate_reap", "4-bit, 28 experts (pruned, no recovery)"), ("gate_dwq_lo", f"28 experts + DWQ {lo}"),
           ("gate_lora", f"28 experts + DWQ {lo} + LoRA on attention")],
          ["dwq_lo", "lora"]),
    "b": ("B. 24 experts, seed 124", {"dwq_hi", "gate_dwq_hi", "dwq_hi2", "gate_dwq_hi2", "dwq_lo", "gate_dwq_lo"},
          [("gate_base", "float, 32 experts (teacher)"), ("gate_q4", "4-bit, 32 experts"),
           ("gate_reap", "4-bit, 24 experts (pruned, no recovery)"), ("gate_dwq_hi", f"24 experts + DWQ {hi}"),
           ("gate_dwq_hi2", f"24 experts + DWQ {hi}, repeated"), ("gate_dwq_lo", f"24 experts + DWQ {lo}")],
          ["dwq_hi", "dwq_hi2", "dwq_lo"]),
}
f = lambda x, base: f"{x['ppl']:.3f} | {x['ppl'] / base:.3f} | {x.get('kl', 0):.4f} | {x.get('top1_agreement', 1):.4f}" if x else "- | - | - | -"
for r, (title, redo, rows, stages) in recipes.items():
    py, rs = load("python", r), load("rust", r)
    if not m(py, "gate_base"):
        print(f"## {title}: no results"); print(); continue
    base = m(py, "gate_base")
    print(f"## {title}: quality on the held-out split (ratio = perplexity / unpruned float perplexity)")
    print()
    print("| model | bits/weight | Python: ppl | ratio | KL | top-1 | Rust: ppl | ratio | KL | top-1 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for g, name in rows:
        p = m(py, g); x = m(rs, g) if g in redo else None
        print(f"| {name} | {p.get('bits_per_weight') if p else '-'} | {f(p, base['ppl'])} | {f(x, base['ppl'])} |")
    print()
    print(f"Split: {base['eval_split']}, {base.get('tokens')} tokens.")
    print()
    print("| stage | side | seconds | KL on valid before | after | kept |")
    print("|---|---|---|---|---|---|")
    for s in stages:
        for side, label in ((py, "Python"), (rs, "Rust")):
            e = side.get(s)
            if not e or e.get("status") != "done":
                continue
            x = e["result"]
            kept = x.get("improved", x.get("adapter") is not None)
            print(f"| {s} | {label} | {e.get('seconds')} | {x.get('kl_before', 0):.4f} | {x.get('kl_after', 0):.4f} | {'yes' if kept else 'no (input passed through)'} |")
    print()
# Training loss of the three DWQ stages in recipe B, in the order they ran.
def traces(path, pat):
    runs = []
    if os.path.exists(path):
        last = None
        for line in open(path, errors="replace"):
            g = re.search(pat, line)
            if not g:
                continue
            it = int(g.group(1))
            if last is None or it <= last:
                runs.append({})
            runs[-1][it] = float(g.group(2)); last = it
    return runs
tp = traces(f"{out}/python.b.log", r"dwq: it=(\d+) loss=([0-9.eE+-]+)")
tr = traces(f"{out}/rust.b.log", r"^it=(\d+), avg_loss=([0-9.eE+-]+)")
tr = [{i + 1: v for i, v in t.items()} for t in tr]  # Rust counts steps from 0
names = [f"DWQ {hi}", f"DWQ {hi} repeated", f"DWQ {lo}"]
if tp or tr:
    print("## B. Training loss during DWQ (average since the last report)")
    print()
    print("| step | " + " | ".join(f"{n}: Python | Rust" for n in names) + " |")
    print("|---|" + "---|---|" * len(names))
    its = sorted({i for t in tp + tr for i in t})
    for i in its:
        cells = []
        for k in range(len(names)):
            for t in (tp, tr):
                v = t[k].get(i) if k < len(t) else None
                cells.append(f"{v:.4f}" if v is not None else "-")
        print(f"| {i} | " + " | ".join(cells) + " |")
PYEOF
rm -rf "${RUN:?}"   # models, adapters and the teacher dumps; the converted base model stays
exit $FAIL
