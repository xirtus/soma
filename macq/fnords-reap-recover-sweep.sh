#!/usr/bin/env bash
# macq: name=fnords-reap-recover-sweep
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-234mlb
# macq: results=docs/macq/fnords-reap-recover-sweep
# macq: min_free_gib=4
# macq: timeout_min=180
# macq: swap_storm_gib=6
# macq: thread=Recover quality after REAP pruning
#
# Tuning sweep for recovery after REAP pruning on IBM Granite 3.1 1B-A400M (already on disk;
# nothing is downloaded). The first recovery run (fnords-reap-recover-granite) brought the
# pruned 4-bit model from 1.562x to 1.142x the float model's perplexity, with the higher of
# two DWQ learning rates winning. This run tries, for 32 -> 24 and for 32 -> 28 experts:
#   - DWQ at two higher learning rates
#   - a second DWQ pass on top of the first
#   - LoRA on the attention layers on top of the two passes
# with a gate after every step, and DWQ on the unpruned 4-bit model as the reference.
# Python runs everything; Rust redoes the recovery stages and their gates on the same inputs.
# Calibration text stays on the Mac; only counts and metrics go into $MACQ_OUT.
# Builds its own worktree of this branch; never pushes code.
#
# For a dry run off the Mac: REAPG_HERE=1 (use the current checkout), REAPG_PY, REAPG_MODEL,
# REAPG_WORK, REAPG_SEQ, REAPG_BATCHES, REAPG_SAMPLES, REAPG_LR1, REAPG_LR2, REAPG_LORA_LR.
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
log "# Recovery after REAP pruning on Granite 3.1 1B-A400M: tuning sweep"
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
LR1="${REAPG_LR1:-2.0e-5}"; LR2="${REAPG_LR2:-6.0e-5}"; LLR="${REAPG_LORA_LR:-2.0e-5}"
# Blocks are recomputed in the backward pass: slower, but keeps training well inside 16 GB.
export FNORDS_GRAD_CHECKPOINT=1

RUN="$WORK/reap-recover-sweep"; rm -rf "$RUN"; mkdir -p "$RUN"
cat >"$RUN/recipe.yaml" <<Y
name: reap-recover-sweep-1b-a400m
base: $MODEL
workdir: $RUN/py
seed: 123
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
  - {stage: recover_dwq, id: dwq_q4, input: q4, learning_rate: $LR1}
  - {stage: validate_gate, id: gate_dwq_q4, baseline: gate_base, on_fail: warn}
  - {stage: reap_prune, id: reap24, input: q4, prune_ratio: 0.25, num_batches: $NB}
  - {stage: validate_gate, id: gate_reap24, baseline: gate_base, on_fail: warn}
  - {stage: reap_prune, id: reap28, input: q4, prune_ratio: 0.125, num_batches: $NB}
  - {stage: validate_gate, id: gate_reap28, baseline: gate_base, on_fail: warn}
  - {stage: recover_dwq, id: dwq24_a, input: reap24, learning_rate: $LR1}
  - {stage: validate_gate, id: gate_dwq24_a, baseline: gate_base, on_fail: warn}
  - {stage: recover_dwq, id: dwq24_b, input: reap24, learning_rate: $LR2}
  - {stage: validate_gate, id: gate_dwq24_b, baseline: gate_base, on_fail: warn}
  - {stage: recover_dwq, id: dwq24_a2, input: dwq24_a, learning_rate: $LR1}
  - {stage: validate_gate, id: gate_dwq24_a2, baseline: gate_base, on_fail: warn}
  - {stage: recover_lora, id: lora24, input: dwq24_a2, max_bits: 4, match: ["*.self_attn.*"], rank: 16, scale: 2.0, learning_rate: $LLR}
  - {stage: validate_gate, id: gate_lora24, baseline: gate_base, on_fail: warn}
  - {stage: recover_dwq, id: dwq28_a, input: reap28, learning_rate: $LR1}
  - {stage: validate_gate, id: gate_dwq28_a, baseline: gate_base, on_fail: warn}
  - {stage: recover_dwq, id: dwq28_b, input: reap28, learning_rate: $LR2}
  - {stage: validate_gate, id: gate_dwq28_b, baseline: gate_base, on_fail: warn}
  - {stage: recover_dwq, id: dwq28_a2, input: dwq28_a, learning_rate: $LR1}
  - {stage: validate_gate, id: gate_dwq28_a2, baseline: gate_base, on_fail: warn}
  - {stage: recover_lora, id: lora28, input: dwq28_a2, max_bits: 4, match: ["*.self_attn.*"], rank: 16, scale: 2.0, learning_rate: $LLR}
  - {stage: validate_gate, id: gate_lora28, baseline: gate_base, on_fail: warn}
Y

T0=$(date +%s)
cargo build --release --manifest-path crates/fnords-rs/Cargo.toml --features mlx --example mlx_dwq >"$OUT/build.log" 2>&1 \
  || { log "FAILED: cargo build (see build.log)"; tail -30 "$OUT/build.log"; exit 1; }
log "Rust build: $(( $(date +%s) - T0 ))s."
BIN="${CARGO_TARGET_DIR:-$WT/target}/release/examples/mlx_dwq"
TIME=(/usr/bin/time -l); /usr/bin/time -l true >/dev/null 2>&1 || TIME=()

# The Mac is short on disk, so the recipe runs a stretch at a time and each model folder is
# deleted as soon as nothing later reads it (state.json keeps every gate's numbers). Scratch
# peaks around 3 GB: the teacher dump, the 4-bit model, the two pruned models and two DWQ outputs.
ARMS=""
for n in 24 28; do
  ARMS="$ARMS gate_dwq${n}_a: gate_dwq${n}_b:dwq${n}_b gate_dwq${n}_a2:dwq${n}_a gate_lora${n}:dwq${n}_a2,lora${n}"
done
steps() {  # steps SIDE "until:drop,drop ..." -- runs the recipe up to each gate, then drops models
  local side=$1 item until drops d
  for item in $2; do
    until=${item%%:*}; drops=${item#*:}
    if [ "$side" = py ]; then
      "${TIME[@]}" "$PY" -m mlx_recover.cli run "$RUN/recipe.yaml" --traceback --until "$until" >>"$OUT/python.log" 2>&1 || return 1
    else
      "${TIME[@]}" "$BIN" run "$RUN/recipe.yaml" --workdir "$RUN/rs" --until "$until" $REDO_ARG >>"$OUT/rust.log" 2>&1 || return 1
      REDO_ARG=""
    fi
    for d in ${drops//,/ }; do rm -rf "$RUN/$side/stages/$d/model" "$RUN/$side/stages/$d/adapter"; done
  done
}
peak() { awk '/maximum resident/ {if ($1 > m) m = $1} END {if (m) printf "%.1f GB", m/1073741824}' "$1"; }

T0=$(date +%s)
steps py "gate_dwq_q4:dwq_q4 gate_reap28:q4 $ARMS"
PYCODE=$?
log "Python run (all stages): exit $PYCODE in $(( $(date +%s) - T0 ))s, peak $(peak "$OUT/python.log")."
[ $PYCODE -eq 0 ] || { tail -30 "$OUT/python.log"; exit 1; }

# Rust: recovery stages and their gates, on Python's teacher dump and pruned 4-bit models
# (linked, not copied).
REDO=$(for n in 24 28; do printf "dwq${n}_a,gate_dwq${n}_a,dwq${n}_b,gate_dwq${n}_b,dwq${n}_a2,gate_dwq${n}_a2,lora${n},gate_lora${n},"; done); REDO=${REDO%,}
mkdir -p "$RUN/rs/stages"
for d in teacher_dump reap24 reap28; do ln -s "$RUN/py/stages/$d" "$RUN/rs/stages/$d"; done
sed "s|$RUN/py/|$RUN/rs/|g" "$RUN/py/state.json" >"$RUN/rs/state.json"
REDO_ARG="--redo $REDO"
T0=$(date +%s)
steps rs "$ARMS"
RSCODE=$?
log "Rust run (recovery stages and their gates): exit $RSCODE in $(( $(date +%s) - T0 ))s, peak $(peak "$OUT/rust.log")."
[ $RSCODE -eq 0 ] || tail -30 "$OUT/rust.log"
log "Scratch left before cleanup: $(du -sh "$RUN" | cut -f1)."

log ""
"$PY" - "$RUN" "$REDO" "$LR1" "$LR2" <<'PYEOF' | tee -a "$SUM"
import json, os, sys
run, redo, lr1, lr2 = sys.argv[1], set(sys.argv[2].split(",")), sys.argv[3], sys.argv[4]
py = json.load(open(f"{run}/py/state.json"))["stages"]
rs = json.load(open(f"{run}/rs/state.json"))["stages"] if os.path.exists(f"{run}/rs/state.json") else {}
base = py["gate_base"]["result"]["metrics"]["ppl"]
rows = [("gate_base", "float, 32 experts (teacher)"), ("gate_q4", "4-bit, 32 experts"), ("gate_dwq_q4", f"4-bit, 32 experts + DWQ {lr1}")]
arms = {}
for n in (24, 28):
    arms[n] = [(f"gate_dwq{n}_a", f"{n} experts + DWQ {lr1}"), (f"gate_dwq{n}_b", f"{n} experts + DWQ {lr2}"),
               (f"gate_dwq{n}_a2", f"{n} experts + DWQ {lr1}, two passes"), (f"gate_lora{n}", f"{n} experts + two passes + LoRA on attention")]
    rows += [(f"gate_reap{n}", f"4-bit, {n} experts (pruned, no recovery)")] + arms[n]
def m(side, g):
    e = side.get(g, {})
    return e.get("result", {}).get("metrics") if e.get("status") == "done" else None
print("## Quality on the held-out split (ratio = perplexity / unpruned float perplexity)")
print()
print("| model | bits/weight | Python: ppl | ratio | KL | top-1 | Rust: ppl | ratio | KL | top-1 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for g, name in rows:
    p = m(py, g); r = m(rs, g) if g in redo else None
    f = lambda x: f"{x['ppl']:.3f} | {x['ppl'] / base:.3f} | {x.get('kl', 0):.4f} | {x.get('top1_agreement', 1):.4f}" if x else "- | - | - | -"
    print(f"| {name} | {p.get('bits_per_weight') if p else '-'} | {f(p)} | {f(r)} |")
print()
print(f"Split: {py['gate_base']['result']['metrics']['eval_split']}, {py['gate_base']['result']['metrics'].get('tokens')} tokens.")
print()
q = m(py, "gate_dwq_q4")
print("## How much of the pruning loss comes back")
print()
print("Pruning loss = perplexity of the pruned 4-bit model minus the unpruned 4-bit model after DWQ.")
print()
print("| recovery | side | share of the pruning loss recovered |")
print("|---|---|---|")
for n in (24, 28):
    pr = m(py, f"gate_reap{n}")
    for g, name in arms[n]:
        for side, label in ((py, "Python"), (rs, "Rust")):
            x = m(side, g)
            if x and pr and q and pr["ppl"] > q["ppl"]:
                print(f"| {name} | {label} | {100 * (pr['ppl'] - x['ppl']) / (pr['ppl'] - q['ppl']):.0f}% |")
print()
print("## Recovery stages")
print()
print("| stage | side | seconds | KL on valid before | after | kept |")
print("|---|---|---|---|---|---|")
names = ["dwq_q4"] + [f"{k}{n}{sfx}" for n in (24, 28) for k, sfx in (("dwq", "_a"), ("dwq", "_b"), ("dwq", "_a2"), ("lora", ""))]
for sname in names:
    for side, label in ((py, "Python"), (rs, "Rust")):
        e = side.get(sname)
        if not e or e.get("status") != "done" or (side is rs and sname not in redo):
            continue
        r = e["result"]
        kept = r.get("improved", r.get("adapter") is not None)
        print(f"| {sname} | {label} | {e.get('seconds')} | {r.get('kl_before', 0):.4f} | {r.get('kl_after', 0):.4f} | {'yes' if kept else 'no (input passed through)'} |")
PYEOF
cp "$RUN/py/state.json" "$OUT/python.state.json" 2>/dev/null
cp "$RUN/rs/state.json" "$OUT/rust.state.json" 2>/dev/null
rm -rf "$RUN"   # models, adapters and the teacher dump; the converted base model stays
[ $RSCODE -eq 0 ] || exit 1
exit 0
