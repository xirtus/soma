#!/usr/bin/env bash
# macq: name=fnords-reap-recover-granite
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-234mlb
# macq: results=docs/macq/fnords-reap-recover-granite
# macq: min_free_gib=4
# macq: timeout_min=180
# macq: swap_storm_gib=6
# macq: thread=Recover quality after REAP pruning
#
# How much of the quality lost to REAP pruning comes back with a recovery step? On IBM
# Granite 3.1 1B-A400M (already on disk; nothing is downloaded), pruning 32 -> 24 experts on
# 4-bit weights took perplexity to 1.72x the unpruned float model. This job distills the
# pruned 4-bit model against the unpruned float teacher's top-k:
#   - recover_dwq at two learning rates (tunes quantization scales and biases, experts included)
#   - recover_lora on the attention layers, on top of the better-supported DWQ result
# with a gate after every step, and the same DWQ on the unpruned 4-bit model as the reference.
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
log "# Recovery after REAP pruning on Granite 3.1 1B-A400M"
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
LR1="${REAPG_LR1:-1.0e-6}"; LR2="${REAPG_LR2:-5.0e-6}"; LLR="${REAPG_LORA_LR:-2.0e-5}"
# Blocks are recomputed in the backward pass: slower, but keeps training well inside 16 GB.
export FNORDS_GRAD_CHECKPOINT=1

RUN="$WORK/reap-recover-granite"; rm -rf "$RUN"; mkdir -p "$RUN"
cat >"$RUN/recipe.yaml" <<Y
name: reap-recover-granite-1b-a400m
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
  - {stage: reap_prune, id: reap_q4, input: q4, prune_ratio: 0.25, num_batches: $NB}
  - {stage: validate_gate, id: gate_reap_q4, baseline: gate_base, on_fail: warn}
  - {stage: recover_dwq, id: dwq_reap, input: reap_q4, learning_rate: $LR1}
  - {stage: validate_gate, id: gate_dwq_reap, baseline: gate_base, on_fail: warn}
  - {stage: recover_dwq, id: dwq_reap_hi, input: reap_q4, learning_rate: $LR2}
  - {stage: validate_gate, id: gate_dwq_reap_hi, baseline: gate_base, on_fail: warn}
  - {stage: recover_lora, id: lora_reap, input: dwq_reap_hi, max_bits: 4, match: ["*.self_attn.*"], rank: 16, scale: 2.0, learning_rate: $LLR}
  - {stage: validate_gate, id: gate_lora_reap, baseline: gate_base, on_fail: warn}
Y

T0=$(date +%s)
cargo build --release --manifest-path crates/fnords-rs/Cargo.toml --features mlx --example mlx_dwq >"$OUT/build.log" 2>&1 \
  || { log "FAILED: cargo build (see build.log)"; tail -30 "$OUT/build.log"; exit 1; }
log "Rust build: $(( $(date +%s) - T0 ))s."
BIN="${CARGO_TARGET_DIR:-$WT/target}/release/examples/mlx_dwq"
TIME=(/usr/bin/time -l); /usr/bin/time -l true >/dev/null 2>&1 || TIME=()

T0=$(date +%s)
"${TIME[@]}" "$PY" -m mlx_recover.cli run "$RUN/recipe.yaml" --traceback >"$OUT/python.log" 2>&1
PYCODE=$?
log "Python run (all stages): exit $PYCODE in $(( $(date +%s) - T0 ))s, peak $(awk '/maximum resident/ {printf "%.1f GB", $1/1073741824}' "$OUT/python.log")."
[ $PYCODE -eq 0 ] || { tail -30 "$OUT/python.log"; exit 1; }

# Rust: recovery stages and their gates, on Python's teacher dump and pruned 4-bit model.
REDO=dwq_reap,gate_dwq_reap,dwq_reap_hi,gate_dwq_reap_hi,lora_reap,gate_lora_reap
mkdir -p "$RUN/rs/stages"
cp -R "$RUN/py/stages/teacher_dump" "$RUN/py/stages/reap_q4" "$RUN/rs/stages/"
sed "s|$RUN/py/|$RUN/rs/|g" "$RUN/py/state.json" >"$RUN/rs/state.json"
T0=$(date +%s)
"${TIME[@]}" "$BIN" run "$RUN/recipe.yaml" --workdir "$RUN/rs" --redo "$REDO" >"$OUT/rust.log" 2>&1
RSCODE=$?
log "Rust run (recovery stages and their gates): exit $RSCODE in $(( $(date +%s) - T0 ))s, peak $(awk '/maximum resident/ {printf "%.1f GB", $1/1073741824}' "$OUT/rust.log")."
[ $RSCODE -eq 0 ] || tail -30 "$OUT/rust.log"

log ""
"$PY" - "$RUN" "$REDO" <<'PYEOF' | tee -a "$SUM"
import json, os, sys
run, redo = sys.argv[1], set(sys.argv[2].split(","))
py = json.load(open(f"{run}/py/state.json"))["stages"]
rs = json.load(open(f"{run}/rs/state.json"))["stages"] if os.path.exists(f"{run}/rs/state.json") else {}
base = py["gate_base"]["result"]["metrics"]["ppl"]
rows = [
    ("gate_base", "float, 32 experts (teacher)"),
    ("gate_q4", "4-bit, 32 experts"),
    ("gate_dwq_q4", "4-bit, 32 experts + DWQ"),
    ("gate_reap_q4", "4-bit, 24 experts (pruned, no recovery)"),
    ("gate_dwq_reap", "pruned + DWQ, low learning rate"),
    ("gate_dwq_reap_hi", "pruned + DWQ, high learning rate"),
    ("gate_lora_reap", "pruned + DWQ (high) + LoRA on attention"),
]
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
pr, q = m(py, "gate_reap_q4"), m(py, "gate_dwq_q4")
print("## How much of the pruning loss comes back")
print()
print("Pruning loss = perplexity of the pruned 4-bit model minus the unpruned 4-bit model after DWQ.")
print()
print("| recovery | side | share of the pruning loss recovered |")
print("|---|---|---|")
for g, name in rows[4:]:
    for side, label in ((py, "Python"), (rs, "Rust")):
        x = m(side, g)
        if x and pr and q and pr["ppl"] > q["ppl"]:
            print(f"| {name} | {label} | {100 * (pr['ppl'] - x['ppl']) / (pr['ppl'] - q['ppl']):.0f}% |")
print()
print("## Recovery stages")
print()
print("| stage | side | seconds | KL on valid before | after | kept |")
print("|---|---|---|---|---|---|")
for sname in ("dwq_q4", "dwq_reap", "dwq_reap_hi", "lora_reap"):
    for side, label in ((py, "Python"), (rs, "Rust")):
        e = side.get(sname)
        if not e or e.get("status") != "done" or (side is rs and sname not in redo):
            continue
        r = e["result"]
        kept = r.get("improved", r.get("adapter") is not None)
        print(f"| {sname} | {label} | {e.get('seconds')} | {r.get('kl_before', 0):.4f} | {r.get('kl_after', 0):.4f} | {'yes' if kept else 'no (input passed through)'} |")
print()
mem = [(k, e.get("max_footprint_gb")) for k, e in py.items() if e.get("max_footprint_gb")]
if mem:
    print(f"Python peak footprint per stage, GB: " + ", ".join(f"{k} {v}" for k, v in mem) + ".")
PYEOF
cp "$RUN/py/state.json" "$OUT/python.state.json" 2>/dev/null
cp "$RUN/rs/state.json" "$OUT/rust.state.json" 2>/dev/null
rm -rf "$RUN"   # models, adapters and the teacher dump; the converted base model stays
[ $RSCODE -eq 0 ] || exit 1
exit 0
