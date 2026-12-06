#!/usr/bin/env bash
# macq: name=fnords-reap-granite-2
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-234mlb
# macq: results=docs/macq/fnords-reap-granite-2
# macq: min_free_gib=6
# macq: timeout_min=120
# macq: swap_storm_gib=6
# macq: thread=Port REAP saliency to Rust
#
# Second REAP run on IBM Granite 3.1 1B-A400M (already converted by fnords-reap-granite;
# nothing is downloaded). Two questions the first run left open:
#   1. Quality: what does pruning 32 -> 24 experts cost? Gates (perplexity, KL and top-1
#      agreement against the unpruned model's own top-k) before and after pruning, on float
#      and on 4-bit weights, in Python and in Rust.
#   2. Speed: Rust took 25 s where Python took 17 s on float weights. Both stages now log
#      their phases (model load, calibration data, forward passes, writing the pruned model).
# Calibration text stays on the Mac; only counts and metrics go into $MACQ_OUT.
# Builds its own worktree of this branch; never pushes code.
#
# For a dry run off the Mac: REAPG_HERE=1 (use the current checkout), REAPG_PY, REAPG_MODEL,
# REAPG_WORK, REAPG_SEQ, REAPG_BATCHES.
set -uo pipefail
OUT="$MACQ_OUT"; SUM="$OUT/RESULTS.md"
log() { echo "$*" | tee -a "$SUM"; }
REPO="$PWD"
WORK="${REAPG_WORK:-$HOME/Projects/soma/fnords-runs}"; mkdir -p "$WORK"
if [ -z "${REAPG_HERE:-}" ]; then
  WT="$(mktemp -d /tmp/reapg.XXXX)/wt"
  git fetch -q origin claude/project-thread-234mlb || { log "FAILED: git fetch"; exit 1; }
  git worktree add -q --detach "$WT" FETCH_HEAD || { log "FAILED: worktree"; exit 1; }
  trap 'cd "$REPO"; git worktree remove --force "$WT" >/dev/null 2>&1; rm -rf "$(dirname "$WT")"' EXIT
  cd "$WT"
  export CARGO_TARGET_DIR="$HOME/Projects/soma/.cargo-target-fnords"
else
  WT="$REPO"
fi
log "# REAP on Granite 3.1 1B-A400M: quality after pruning, and where the time goes"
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
SEQ="${REAPG_SEQ:-513}"; NB="${REAPG_BATCHES:-32}"

RUN="$WORK/reap-granite-2"; rm -rf "$RUN"; mkdir -p "$RUN"
cat >"$RUN/recipe.yaml" <<Y
name: reap-granite-1b-a400m-quality
base: $MODEL
workdir: $RUN/py
seed: 123
data: {path: $WORK/calib.jsonl, num_samples: 256, num_valid: 16, num_test: 32, max_seq_length: $SEQ, batch_size: 4}
stages:
  - {stage: teacher_dump, top_k: 64}
  - {stage: validate_gate, id: gate_base}
  - {stage: reap_prune, id: reap, input: base, prune_ratio: 0.25, num_batches: $NB}
  - {stage: validate_gate, id: gate_reap, baseline: gate_base, on_fail: warn}
  - stage: quantize_mixed
    id: q4
    input: base
    default_bits: 4
    rules:
      - {match: "*embed_tokens", bits: 8}
      - {match: "*.router.layer", bits: 8}
  - {stage: validate_gate, id: gate_q4, baseline: gate_base, on_fail: warn}
  - {stage: reap_prune, id: reap_q4, input: q4, prune_ratio: 0.25, num_batches: $NB}
  - {stage: validate_gate, id: gate_reap_q4, baseline: gate_base, on_fail: warn}
Y

T0=$(date +%s)
cargo build --release --manifest-path crates/fnords-rs/Cargo.toml --features mlx --example mlx_dwq >"$OUT/build.log" 2>&1 \
  || { log "FAILED: cargo build (see build.log)"; tail -30 "$OUT/build.log"; exit 1; }
log "Rust build: $(( $(date +%s) - T0 ))s."
BIN="${CARGO_TARGET_DIR:-$WT/target}/release/examples/mlx_dwq"
TIME=(/usr/bin/time -l); /usr/bin/time -l true >/dev/null 2>&1 || TIME=()
warm() { cat "$MODEL"/*.safetensors >/dev/null; }   # same file-cache state for both

# Python: every stage.
warm; T0=$(date +%s)
"${TIME[@]}" "$PY" -m mlx_recover.cli run "$RUN/recipe.yaml" --traceback >"$OUT/python.log" 2>&1
PYCODE=$?
log "Python run: exit $PYCODE in $(( $(date +%s) - T0 ))s, peak $(awk '/maximum resident/ {printf "%.1f GB", $1/1073741824}' "$OUT/python.log")."
[ $PYCODE -eq 0 ] || { tail -30 "$OUT/python.log"; exit 1; }

# Rust: same teacher dump and same 4-bit model as Python; gates and both REAP stages redone.
mkdir -p "$RUN/rs/stages"
cp "$RUN/py/state.json" "$RUN/rs/state.json"
cp -R "$RUN/py/stages/teacher_dump" "$RUN/py/stages/q4" "$RUN/rs/stages/"
"$PY" - "$RUN" <<'PYEOF'
import json, sys
f = f"{sys.argv[1]}/rs/state.json"; s = json.load(open(f)); t = json.dumps(s).replace(f"{sys.argv[1]}/py/", f"{sys.argv[1]}/rs/")
open(f, "w").write(t)
PYEOF
warm; T0=$(date +%s)
"${TIME[@]}" "$BIN" run "$RUN/recipe.yaml" --workdir "$RUN/rs" --redo gate_base,reap,gate_reap,gate_q4,reap_q4,gate_reap_q4 >"$OUT/rust.log" 2>&1
RSCODE=$?
log "Rust run (gates and REAP stages): exit $RSCODE in $(( $(date +%s) - T0 ))s, peak $(awk '/maximum resident/ {printf "%.1f GB", $1/1073741824}' "$OUT/rust.log")."
[ $RSCODE -eq 0 ] || { tail -30 "$OUT/rust.log"; exit 1; }

log ""
"$PY" - "$RUN" "$OUT" <<'PYEOF' | tee -a "$SUM"
import glob, json, re, sys
import mlx.core as mx
run, out = sys.argv[1], sys.argv[2]
state = {k: json.load(open(f"{run}/{k}/state.json"))["stages"] for k in ("py", "rs")}
bad = False

print("## Quality (held-out split)")
print()
print("| model | bits/weight | perplexity py / rs | ratio to unpruned float | KL vs unpruned float py / rs | top-1 agreement py / rs |")
print("|---|---|---|---|---|---|")
base = state["py"]["gate_base"]["result"]["metrics"]["ppl"]
for g, name in (("gate_base", "float, 32 experts"), ("gate_reap", "float, 24 experts"), ("gate_q4", "4-bit, 32 experts"), ("gate_reap_q4", "4-bit, 24 experts")):
    p, r = (state[k][g]["result"]["metrics"] for k in ("py", "rs"))
    print(f"| {name} | {p.get('bits_per_weight')} | {p['ppl']:.3f} / {r['ppl']:.3f} | {p['ppl'] / base:.3f} | {p.get('kl', 0):.4f} / {r.get('kl', 0):.4f} | {p.get('top1_agreement', 1):.4f} / {r.get('top1_agreement', 1):.4f} |")
    bad = bad or abs(p["ppl"] - r["ppl"]) / p["ppl"] > 1e-2 or p["eval_split"] != r["eval_split"]
print()
print(f"Split: {state['py']['gate_base']['result']['metrics']['eval_split']}, {state['py']['gate_base']['result']['metrics'].get('tokens')} tokens.")
print()

print("## Experts kept")
print()
print("| stage | experts | layers with the same kept set | saliency max rel diff | smallest keep/drop margin (rel) | never routed py/rs | pruned weights |")
print("|---|---|---|---|---|---|---|")
for stage in ("reap", "reap_q4"):
    p, r = (json.load(open(f"{run}/{k}/stages/{stage}/reap.json")) for k in ("py", "rs"))
    rp, rr = (state[k][stage]["result"] for k in ("py", "rs"))
    same = sum(a == b for a, b in zip(p["kept"], r["kept"]))
    rel = max(abs(a - b) / max(abs(a), 1e-12) for x, y in zip(p["saliency"], r["saliency"]) for a, b in zip(x, y))
    margin = min((min(s[i] for i in k) - max(v for i, v in enumerate(s) if i not in k)) / max(s) for s, k in zip(p["saliency"], p["kept"]))
    w = "n/a"
    if same == len(p["kept"]):
        ok = True
        for f in sorted(glob.glob(f"{run}/py/stages/{stage}/model/*.safetensors")):
            a, b = mx.load(f), mx.load(f.replace("/py/", "/rs/"))
            ok = ok and set(a) == set(b) and all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and mx.array_equal(a[k], b[k]).item() for k in a)
        w = "identical" if ok else "DIFFER"
        bad = bad or not ok
    print(f"| {stage} | {rp['experts_before']} to {rp['experts_after']} | {same} of {len(p['kept'])} | {rel:.1e} | {margin:.1e} | {rp['experts_never_routed']}/{rr['experts_never_routed']} | {w} |")
    bad = bad or rel > 1e-2 or (same != len(p["kept"]) and margin > 10 * rel)
    json.dump({"python": p, "rust": r}, open(f"{out}/{stage}.reap.json", "w"))
print()

print("## Time per phase, seconds")
print()
print("| stage | side | whole stage | model load | calibration data | forward passes | write pruned model |")
print("|---|---|---|---|---|---|---|")
def phases(path):
    rows, cur = [], {}
    for line in open(path, errors="replace"):
        if "reap_prune:" not in line:
            continue
        for key, pat in (("load", r"model load ([\d.]+)s"), ("data", r"calibration data ([\d.]+)s"), ("fwd", r"forward passes ([\d.]+)s"), ("write", r"pruned model written in ([\d.]+)s")):
            m = re.search(pat, line)
            if m:
                cur[key] = m.group(1)
        if "write" in cur:
            rows.append(cur); cur = {}
    return rows
ph = {"py": phases(f"{out}/python.log"), "rs": phases(f"{out}/rust.log")}
for i, stage in enumerate(("reap", "reap_q4")):
    for k, side in (("py", "Python"), ("rs", "Rust")):
        d = ph[k][i] if i < len(ph[k]) else {}
        print(f"| {stage} | {side} | {state[k][stage].get('seconds')} | {d.get('load', '?')} | {d.get('data', '?')} | {d.get('fwd', '?')} | {d.get('write', '?')} |")
print()
print("| gate | seconds py / rs |")
print("|---|---|")
for g in ("gate_base", "gate_reap", "gate_q4", "gate_reap_q4"):
    print(f"| {g} | {state['py'][g].get('seconds')} / {state['rs'][g].get('seconds')} |")
print()
print("FAILED: Rust and Python disagree." if bad else "OK: Rust and Python agree.")
sys.exit(1 if bad else 0)
PYEOF
CODE=${PIPESTATUS[0]}
cp "$RUN/py/state.json" "$OUT/python.state.json" 2>/dev/null
cp "$RUN/rs/state.json" "$OUT/rust.state.json" 2>/dev/null
rm -rf "$RUN"   # pruned copies and the teacher dump; the converted model stays
exit "$CODE"
