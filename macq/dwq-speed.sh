# macq: name=dwq-speed
# macq: repo=~/Projects/soma/soma-repo
# macq: branch=claude/project-thread-w326fw
# macq: results=docs/bench/dwq-speed
# macq: min_free_gib=6
# macq: timeout_min=150
# macq: swap_storm_gib=4
# macq: thread=Port Fnords DWQ recovery to Rust
#
# Rust (mlx-rs, vendored mlx-sys on MLX 0.32.5) vs Python (mlx_recover) on Qwen3-0.6B:
# per-step micro-benchmark, then the full teacher_dump / quantize / DWQ / LoRA / gates recipe
# on a larger calibration set. Uses the existing worktree ~/Projects/soma/soma-dwq-rs.
set -euo pipefail
OUT="$MACQ_OUT"
REPO="$PWD"
WT="$HOME/Projects/soma/soma-dwq-rs"
git fetch -q origin claude/project-thread-w326fw
SHA=$(git rev-parse FETCH_HEAD)   # FETCH_HEAD is per worktree: resolve it here
[ -d "$WT" ] || git worktree add --detach "$WT" "$SHA"
git -C "$WT" checkout -q --detach "$SHA"
cd "$WT"
echo "commit $(git rev-parse --short HEAD)" | tee "$OUT/versions.txt"
source "$REPO/.venv-fnords/bin/activate"
export PYTHONPATH="$WT/packages/mlx-recover/src"
python -c "import mlx.core as mx, mlx_lm; print('python mlx', mx.__version__, 'mlx_lm', mlx_lm.__version__)" | tee -a "$OUT/versions.txt"
sw_vers | tee -a "$OUT/versions.txt"; sysctl -n machdep.cpu.brand_string | tee -a "$OUT/versions.txt"

# 1. build (first MLX 0.32.5 Metal build takes a while)
/usr/bin/time -l cargo build --release --features mlx --example mlx_dwq > "$OUT/build.log" 2>&1
BIN="$WT/target/release/examples/mlx_dwq"

# 2. micro-benchmark on the 4-bit Qwen3-0.6B from the earlier run (B=4, T=256)
U4=runs/bench-py/stages/u4/model
if [ -d "$U4" ]; then
  python crates/fnords-rs/scripts/bench_step.py "$U4" 4 256 10 2>&1 | grep -v Warning | tee "$OUT/step_python.txt"
  "$BIN" bench "$U4" 4 256 10 | tee "$OUT/step_rust.txt"
fi

# 3. bigger calibration set from the local repos
CAL="$WT/runs/calib-big.jsonl"
[ -s "$CAL" ] || python -m mlx_recover.cli calib "$HOME/Projects" --out "$CAL" --max-rows 1500
echo "calibration rows: $(wc -l < "$CAL")" | tee -a "$OUT/versions.txt"
cat > runs/bench2.yaml <<YAML
name: bench2-dwq
base: Qwen/Qwen3-0.6B
workdir: runs/bench2-py
seed: 123
data: {path: $CAL, num_samples: 512, num_valid: 32, num_test: 64, max_seq_length: 257, batch_size: 4}
stages:
  - {stage: teacher_dump, top_k: 256}
  - {stage: validate_gate, id: gate_base}
  - {stage: quantize_mixed, id: u4, input: base, default_bits: 4}
  - {stage: validate_gate, id: gate_u4, baseline: gate_base}
  - {stage: recover_dwq, id: u4_dwq}
  - {stage: validate_gate, id: gate_dwq, baseline: gate_base}
  - {stage: recover_lora, id: u4_lora, max_bits: 4, match: ["model.layers.*"], rank: 8, scale: 2.0, learning_rate: 2.0e-5}
  - {stage: validate_gate, id: gate_lora, baseline: gate_base}
YAML
cp runs/bench2.yaml "$OUT/"
rm -rf runs/bench2-py runs/bench2-rs
/usr/bin/time -l python -m mlx_recover.cli run runs/bench2.yaml > "$OUT/python_run.log" 2>&1
cp -R runs/bench2-py runs/bench2-rs
/usr/bin/time -l "$BIN" run runs/bench2.yaml --workdir runs/bench2-rs \
  --redo teacher_dump,gate_base,gate_u4,u4_dwq,gate_dwq,u4_lora,gate_lora > "$OUT/rust_run.log" 2>&1
cp runs/bench2-py/state.json "$OUT/state_python.json"
cp runs/bench2-rs/state.json "$OUT/state_rust.json"

python - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
st = {k: json.load(open(f"{out}/state_{k}.json"))["stages"] for k in ("python", "rust")}
rows = ["| stage | python s | rust s | python | rust |", "|---|---|---|---|---|"]
for sid in st["python"]:
    p, r = st["python"][sid], st["rust"].get(sid, {})
    def brief(e):
        res = e.get("result", {})
        if "metrics" in res:
            m = res["metrics"]; return f"ppl {m.get('ppl', 0):.3f} ratio {m.get('ppl_ratio', 1):.4f} kl {m.get('kl', 0):.4f}"
        if "kl_after" in res:
            return f"kl {res['kl_before']:.4f} -> {res['kl_after']:.4f}"
        return ""
    rows.append(f"| {sid} | {p.get('seconds', '')} | {r.get('seconds', '')} | {brief(p)} | {brief(r)} |")
open(f"{out}/RESULTS.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
PY
for f in python_run rust_run; do grep -E "maximum resident|peak memory footprint|real" "$OUT/$f.log" | sed "s/^/$f: /" >> "$OUT/RESULTS.md" || true; done
