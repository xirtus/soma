#!/usr/bin/env bash
# macq: name=fnords-reap-granite
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-234mlb
# macq: results=docs/macq/fnords-reap-granite
# macq: min_free_gib=6
# macq: timeout_min=150
# macq: swap_storm_gib=6
# macq: thread=Port REAP saliency to Rust
#
# First REAP run on real MoE weights, on Metal: IBM Granite 3.1 1B-A400M (24 layers,
# 32 experts, top-8; Apache-2.0; about 2.7 GB). Download approved by Andreas 2026-12-06.
#   1. download the model once and convert it to the MLX layout (float, no quantization)
#   2. Python: reap_prune on float weights, quantize to 4 bits, reap_prune on the 4-bit model
#   3. Rust (mlx-rs): the two reap_prune stages again on the same inputs
#   4. compare: experts kept per layer, saliency differences, pruned weights, time
# Calibration text is built from ~/Projects and stays on the Mac; only counts and metrics
# go into $MACQ_OUT. Builds its own worktree of main; never pushes code.
set -uo pipefail
OUT="$MACQ_OUT"; SUM="$OUT/RESULTS.md"
log() { echo "$*" | tee -a "$SUM"; }
REPO="$PWD"
WORK="$HOME/Projects/soma/fnords-runs"; mkdir -p "$WORK"
WT="$(mktemp -d /tmp/reapg.XXXX)/wt"
git fetch -q origin main || { log "FAILED: git fetch"; exit 1; }
git worktree add -q --detach "$WT" FETCH_HEAD || { log "FAILED: worktree"; exit 1; }
trap 'cd "$REPO"; git worktree remove --force "$WT" >/dev/null 2>&1; rm -rf "$(dirname "$WT")"' EXIT
cd "$WT"
log "# REAP on Granite 3.1 1B-A400M, Python vs Rust on Metal"
log ""
log "Commit $(git rev-parse --short HEAD), $(date)."

command -v cargo >/dev/null || { log "FAILED: cargo not installed on this Mac"; exit 1; }
PY="$REPO/.venv-fnords/bin/python"
[ -x "$PY" ] || { log "FAILED: $REPO/.venv-fnords missing"; exit 1; }
export PYTHONPATH="$WT/packages/mlx-recover/src:$WT/packages/soma-contract"
log "$("$PY" -c 'import mlx.core as mx, mlx_lm; print("Python: mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)')"

# 1. Model: one download (about 2.7 GB), converted to the MLX layout the Rust loader reads.
HF=ibm-granite/granite-3.1-1b-a400m-instruct
MODEL="$WORK/granite-3.1-1b-a400m-mlx"
if [ ! -s "$MODEL/config.json" ]; then
  rm -rf "$MODEL"
  T0=$(date +%s)
  HF_HUB_OFFLINE=0 "$PY" -m mlx_lm convert --hf-path "$HF" --mlx-path "$MODEL" >"$OUT/convert.log" 2>&1 \
    || { log "FAILED: download or convert of $HF (see convert.log)"; tail -20 "$OUT/convert.log"; exit 1; }
  log "Downloaded and converted $HF in $(( $(date +%s) - T0 ))s."
fi
log "Model folder: $(du -sh "$MODEL" | cut -f1) on disk, $("$PY" -c "import json;c=json.load(open('$MODEL/config.json'));print(c['model_type'], c['num_hidden_layers'], 'layers,', c['num_local_experts'], 'experts, top', c['num_experts_per_tok'])")."

# Calibration rows (reused if another job already built them).
if [ ! -s "$WORK/calib.jsonl" ]; then
  "$PY" -m mlx_recover.cli calib "$HOME/Projects" --out "$WORK/calib.jsonl" --max-rows 1500 >"$OUT/calib_summary.json" || { log "FAILED: calib"; exit 1; }
fi
log "Calibration rows: $(wc -l <"$WORK/calib.jsonl" | tr -d ' ')."

RUN="$WORK/reap-granite"; rm -rf "$RUN"; mkdir -p "$RUN"
cat >"$RUN/recipe.yaml" <<Y
name: reap-granite-1b-a400m
base: $MODEL
workdir: $RUN/py
seed: 123
data: {path: $WORK/calib.jsonl, num_samples: 256, num_valid: 16, num_test: 16, max_seq_length: 513, batch_size: 4}
stages:
  - {stage: reap_prune, id: reap, input: base, prune_ratio: 0.25, num_batches: 32}
  - stage: quantize_mixed
    id: q4
    input: base
    default_bits: 4
    rules:
      - {match: "*embed_tokens", bits: 8}
      - {match: "*.router.layer", bits: 8}
  - {stage: reap_prune, id: reap_q4, input: q4, prune_ratio: 0.25, num_batches: 32}
Y

# 2. Python.
T0=$(date +%s)
/usr/bin/time -l "$PY" -m mlx_recover.cli run "$RUN/recipe.yaml" --traceback >"$OUT/python.log" 2>&1
PYCODE=$?; PYS=$(( $(date +%s) - T0 ))
log "Python run: exit $PYCODE in ${PYS}s, peak $(awk '/maximum resident/ {printf "%.1f GB", $1/1073741824}' "$OUT/python.log")."
[ $PYCODE -eq 0 ] || { tail -30 "$OUT/python.log"; exit 1; }

# 3. Rust: same recipe, same quantized input, both reap stages redone.
export CARGO_TARGET_DIR="$HOME/Projects/soma/.cargo-target-fnords"
T0=$(date +%s)
cargo build --release --manifest-path crates/fnords-rs/Cargo.toml --features mlx --example mlx_dwq >"$OUT/build.log" 2>&1 \
  || { log "FAILED: cargo build (see build.log)"; tail -30 "$OUT/build.log"; exit 1; }
log "Rust build: $(( $(date +%s) - T0 ))s."
mkdir -p "$RUN/rs/stages"
cp "$RUN/py/state.json" "$RUN/rs/state.json"
cp -R "$RUN/py/stages/q4" "$RUN/rs/stages/q4"
T0=$(date +%s)
/usr/bin/time -l "$CARGO_TARGET_DIR/release/examples/mlx_dwq" run "$RUN/recipe.yaml" --workdir "$RUN/rs" --redo reap,reap_q4 >"$OUT/rust.log" 2>&1
RSCODE=$?; RSS=$(( $(date +%s) - T0 ))
log "Rust run (two reap stages): exit $RSCODE in ${RSS}s, peak $(awk '/maximum resident/ {printf "%.1f GB", $1/1073741824}' "$OUT/rust.log")."
[ $RSCODE -eq 0 ] || { tail -30 "$OUT/rust.log"; exit 1; }

# 4. Compare.
log ""
"$PY" - "$RUN" "$OUT" <<'PYEOF' | tee -a "$SUM"
import glob, json, sys
import mlx.core as mx
run, out = sys.argv[1], sys.argv[2]
state = {k: json.load(open(f"{run}/{k}/state.json"))["stages"] for k in ("py", "rs")}
print("| stage | experts | layers with the same kept set | experts that differ | saliency max rel diff | smallest keep/drop margin (rel) | never routed py/rs | pruned weights | seconds py/rs |")
print("|---|---|---|---|---|---|---|---|---|")
bad = False
for stage in ("reap", "reap_q4"):
    p, r = (json.load(open(f"{run}/{k}/stages/{stage}/reap.json")) for k in ("py", "rs"))
    sp, sr = (state[k][stage] for k in ("py", "rs"))
    same = sum(a == b for a, b in zip(p["kept"], r["kept"]))
    differ = sum(len(set(a) ^ set(b)) // 2 for a, b in zip(p["kept"], r["kept"]))
    rel = max(abs(a - b) / max(abs(a), 1e-12) for x, y in zip(p["saliency"], r["saliency"]) for a, b in zip(x, y))
    margin = min((min(s[i] for i in k) - max(v for i, v in enumerate(s) if i not in k)) / max(s) for s, k in zip(p["saliency"], p["kept"]))
    w = "n/a"
    if differ == 0:
        ok = True
        for f in sorted(glob.glob(f"{run}/py/stages/{stage}/model/*.safetensors")):
            a, b = mx.load(f), mx.load(f.replace("/py/", "/rs/"))
            ok = ok and set(a) == set(b) and all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and mx.array_equal(a[k], b[k]).item() for k in a)
        w = "identical" if ok else "DIFFER"
        bad = bad or not ok
    rp, rr = sp["result"], sr["result"]
    print(f"| {stage} | {rp['experts_before']} to {rp['experts_after']} | {same} of {len(p['kept'])} | {differ} | {rel:.1e} | {margin:.1e} | {rp['experts_never_routed']}/{rr['experts_never_routed']} | {w} | {sp.get('seconds')}/{sr.get('seconds')} |")
    json.dump({"python": p, "rust": r}, open(f"{out}/{stage}.reap.json", "w"))
    # A different kept set is only acceptable when the saliencies agree and the choice was a near tie.
    bad = bad or rel > 1e-2 or (differ > 0 and margin > 10 * rel)
print()
print("FAILED: Rust and Python disagree beyond a near tie." if bad else "OK: Rust and Python agree.")
sys.exit(1 if bad else 0)
PYEOF
CODE=${PIPESTATUS[0]}
cp "$RUN/py/state.json" "$OUT/python.state.json" 2>/dev/null
cp "$RUN/rs/state.json" "$OUT/rust.state.json" 2>/dev/null
# Keep the converted model and the calibration rows; drop the pruned copies (about 6 GB).
rm -rf "$RUN"
exit "$CODE"
