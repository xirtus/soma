#!/usr/bin/env bash
# macq: name=fnords-quant-parity-3
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-v76xe8
# macq: results=docs/macq/fnords-quant-parity-3
# macq: min_free_gib=6
# macq: timeout_min=120
# macq: thread=Port Fnords quantization to Rust
#
# Rust vs Python on real Qwen3-0.6B (cached; nothing is downloaded), Python on Metal:
#  A) quantize_mixed, default 4-bit            -> tensors bit for bit, bpw, logits in mlx_lm
#  B) quantize_mixed, mixed rules              -> same
#  C) plan_bits (gradients on mlx-rs / Metal)  -> same bit plan, sensitivity diffs
# Run 3: Rust now quantizes through MLX's own kernels (--features mlx), so it should match Python on Metal too.
# Builds its own worktree of this branch; never pushes.
set -uo pipefail
OUT="$MACQ_OUT"; SUM="$OUT/summary.md"
log() { echo "$*" | tee -a "$SUM"; }
REPO="$PWD"
WT="$(mktemp -d /tmp/fnq.XXXX)/wt"
git fetch -q origin claude/project-thread-v76xe8 || { log "FAILED: git fetch"; exit 1; }
git worktree add -q --detach "$WT" FETCH_HEAD || { log "FAILED: worktree"; exit 1; }
trap 'cd "$REPO"; git worktree remove --force "$WT" >/dev/null 2>&1; rm -rf "$(dirname "$WT")"' EXIT
cd "$WT"
log "# fnords quantization parity on Qwen3-0.6B ($(git rev-parse --short HEAD), $(date))"

command -v cargo >/dev/null || { log "FAILED: cargo not installed on this Mac (install rustup first)"; exit 1; }
VENV="$REPO/.venv-fnords"
[ -x "$VENV/bin/python" ] || { log "FAILED: $VENV missing"; exit 1; }
PY="$VENV/bin/python"
"$PY" -c "import mlx_recover" 2>/dev/null || "$PY" -m pip install -q -e "$WT/packages/mlx-recover" >>"$OUT/build.log" 2>&1
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/ 2>/dev/null | head -1)
[ -n "$SNAP" ] || { log "FAILED: Qwen3-0.6B not in the HF cache"; exit 1; }
log "model: $SNAP"

T0=$(date +%s)
cargo build --release -p fnords-rs --features mlx >"$OUT/build.log" 2>&1 || { log "FAILED: cargo build (see build.log)"; tail -30 "$OUT/build.log"; exit 1; }
log "build: $(( $(date +%s) - T0 ))s"
RQ="$WT/target/release/fnords-quant"; RF="$WT/target/release/fnords"

echo '{"default_bits": 4, "group_size": 64}' > "$OUT/stage_a.json"
cat > "$OUT/stage_b.json" <<'J'
{"default_bits": 4, "group_size": 64, "rules": [
 {"match": "*.mlp.down_proj", "bits": 6}, {"match": "*.self_attn.v_proj", "bits": 8},
 {"match": "re:layers\\.(1|2)\\d\\..*mlp\\.(gate|up)_proj", "bits": 3},
 {"match": "model.embed_tokens", "bits": 5, "group_size": 32}]}
J
cp "$OUT/stage_a.json" "$OUT/stage_a-cpu.json"
for X in a b a-cpu; do
  log ""; log "## quantize_mixed stage $X"
  T0=$(date +%s)
  DEV=""; [ "$X" = a-cpu ] && DEV=cpu
  FNQ_DEVICE=$DEV "$PY" crates/fnords-rs/scripts/compare_quantize.py --model "$SNAP" --stage "$OUT/stage_$X.json" --rust "$RQ" --work "/tmp/fnq_cmp_$X" >"$OUT/quant_$X.log" 2>&1
  log "exit $? in $(( $(date +%s) - T0 ))s"
  grep -E "^python:|^rust:|DIFF|differs|differing|logit diff|Error" "$OUT/quant_$X.log" | head -12 | tee -a "$SUM"
  grep -E "^tensors:|logit diff" "$OUT/quant_$X.log" | tee -a "$SUM"
  ( cd /tmp && /usr/bin/time -l "$RQ" quantize --model "$SNAP" --out /tmp/fnq_time --config "$OUT/stage_$X.json" ) >/dev/null 2>"$OUT/rust_time_$X.txt"
  log "rust alone: $(grep -E 'real|maximum resident' "$OUT/rust_time_$X.txt" | tr -s ' ' | tr '\n' ';')"
  rm -rf "/tmp/fnq_cmp_$X" /tmp/fnq_time
done

log ""; log "## plan_bits (Python teacher dump; Python vs Rust gradients)"
W=/tmp/fnq_pb; rm -rf $W; mkdir -p $W
"$PY" - "$W" "$SNAP" "$WT" <<'P' >>"$OUT/plan_bits.log" 2>&1
import json, sys, pathlib, random, yaml
w, snap, wt = sys.argv[1:]
rows = []
for p in sorted(pathlib.Path(wt, "packages/mlx-recover/src").rglob("*.py")):
    t = p.read_text()
    for i in range(0, len(t), 1200):
        rows.append({"text": t[i:i+1200]})
random.Random(0).shuffle(rows)
with open(f"{w}/calib.jsonl", "w") as f:
    for r in rows[:120]: f.write(json.dumps(r) + "\n")
spec = {"name": "pb06", "base": snap, "seed": 1,
        "data": {"path": f"{w}/calib.jsonl", "num_samples": 48, "num_valid": 8, "num_test": 8, "max_seq_length": 256, "batch_size": 4},
        "stages": [{"stage": "teacher_dump", "top_k": 32}, {"stage": "plan_bits", "num_batches": 4, "target_bpw": 4.5}]}
pathlib.Path(w, "recipe.yaml").write_text(yaml.safe_dump(spec))
from mlx_recover import runner
from mlx_recover.recipe import Recipe
ctx = runner.run(Recipe.model_validate(spec), workdir=f"{w}/py", log=print)
print("PY", ctx.result("plan_bits"))
P
log "python exit $?"
cp -r $W/py $W/rs && rm -rf $W/rs/stages/plan_bits
"$PY" -c "import json,sys; p=sys.argv[1]; s=json.load(open(p)); s['stages'].pop('plan_bits',None); json.dump(s,open(p,'w'))" $W/rs/state.json
( /usr/bin/time -l "$RF" run $W/recipe.yaml --workdir $W/rs ) >>"$OUT/plan_bits.log" 2>"$OUT/rust_time_plan.txt"
log "rust exit $?; $(grep -E 'real|maximum resident' "$OUT/rust_time_plan.txt" | tr -s ' ' | tr '\n' ';')"
"$PY" - $W <<'P' 2>&1 | tee -a "$SUM"
import json, sys
w = sys.argv[1]
p = json.load(open(f"{w}/py/stages/plan_bits/bit_plan.json")); r = json.load(open(f"{w}/rs/stages/plan_bits/bit_plan.json"))
diff = [k for k in p["layers"] if p["layers"][k] != r["layers"].get(k)]
print(f"same plan: {not diff}  ({len(diff)} of {len(p['layers'])} layers differ)  planned_bpw py {p['planned_bpw']:.4f} rs {r['planned_bpw']:.4f}")
rs = {x["path"]: x["sensitivity"] for x in r["sensitivity"]}
rel = sorted(abs(x["sensitivity"] - rs[x["path"]]) / max(abs(x["sensitivity"]), 1e-12) for x in p["sensitivity"])
print(f"sensitivity rel diff: median {rel[len(rel)//2]:.2e}, max {rel[-1]:.2e}")
for k in diff[:10]: print("  differs:", k, p["layers"][k], r["layers"].get(k))
P
cp $W/py/stages/plan_bits/bit_plan.json "$OUT/bit_plan_py.json" 2>/dev/null
cp $W/rs/stages/plan_bits/bit_plan.json "$OUT/bit_plan_rs.json" 2>/dev/null
rm -rf $W
