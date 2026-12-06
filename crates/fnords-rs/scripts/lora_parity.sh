#!/usr/bin/env bash
# Python vs Rust parity for recover_lora on tiny random models (CPU is fine; about a minute).
#
# For each case the Python stages run first (teacher_dump, quantize_mixed, recover_lora, gate).
# Rust then redoes recover_lora and the gate on the same quantized model, the same teacher dump
# and the same LoRA start (FNORDS_LORA_INIT = the start Python wrote), and the script checks:
#   - same targets, trainable parameters, steps and training tokens;
#   - KL before and after training within 1e-4, every step's loss within 1e-4 (relative);
#   - the Rust adapter loads in stock mlx-lm and scores the same there;
#   - the gate (with the adapter) reports the same metrics on both sides.
# A last case trains with LoRA dropout in Rust alone (random masks cannot match Python's).
#
# Needs: pip install -e packages/mlx-recover (with mlx, mlx-lm), and the `mlx` feature built
# (on Linux: apt install libopenblas-dev liblapack-dev liblapacke-dev cmake). Usage: scripts/lora_parity.sh [workdir]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
W=${1:-/tmp/fnords-lora-parity}; rm -rf "$W"; mkdir -p "$W"
cargo build -q --release --manifest-path "$HERE/../Cargo.toml" --features mlx --example mlx_dwq
BIN="$ROOT/target/release/examples/mlx_dwq"
unset FNORDS_LORA_INIT

python3 - "$W" "$ROOT" <<'PY'
import sys, pathlib, yaml
w, root = pathlib.Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, f"{root}/packages/mlx-recover/tests")
from conftest import build_tiny_model, write_corpus
base = {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "vocab_size": 128, "max_position_embeddings": 256, "eos_token_id": 1}
llama3 = {"factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0, "original_max_position_embeddings": 64, "rope_type": "llama3"}
models = {
    # llama3 rope scaling, tied head on a quantized embedding
    "llama": {**base, "model_type": "llama", "rope_theta": 500000.0, "rope_scaling": llama3, "tie_word_embeddings": True},
    # q/k norms, untied 8-bit lm_head
    "qwen3": {**base, "model_type": "qwen3", "head_dim": 16, "rope_theta": 1e6, "tie_word_embeddings": False},
    # linear rope scaling
    "llama-linear": {**base, "model_type": "llama", "rope_theta": 10000.0, "rope_scaling": {"type": "linear", "factor": 4.0}, "tie_word_embeddings": True},
}
lora = {"stage": "recover_lora", "id": "lora", "max_bits": 3, "rank": 4, "scale": 2.0, "learning_rate": 1.0e-3,
        "epochs": 2, "temperature": 2.0, "keep_if_worse": True}
cases = {
    "llama": ("llama", lora),
    "qwen3": ("qwen3", lora),
    "llama-linear": ("llama-linear", {**lora, "epochs": 1}),
    # cross-entropy mixed in, two globs (attention at 4 bits joins the MLPs at 3)
    "qwen3-ce": ("qwen3", {**lora, "max_bits": 4, "match": ["*.mlp.*", "*.self_attn.q_proj"], "ce_weight": 0.5, "epochs": 1}),
    "qwen3-dropout": ("qwen3", {**lora, "dropout": 0.1, "epochs": 1}),
}
write_corpus(w / "calib.jsonl", n=300)
for m, cfg in models.items():
    build_tiny_model(w / "models" / m, cfg)
for name, (m, stage) in cases.items():
    d = w / name; d.mkdir()
    (d / "recipe.yaml").write_text(yaml.safe_dump({
        "name": f"lora-parity-{name}", "base": str(w / "models" / m), "workdir": str(d / "py"), "seed": 1,
        "data": {"path": str(w / "calib.jsonl"), "num_samples": 64, "num_valid": 16, "num_test": 8, "max_seq_length": 48, "batch_size": 4},
        "stages": [
            {"stage": "teacher_dump", "top_k": 32, "dtype": "float32"},
            {"stage": "validate_gate", "id": "gate_base"},
            {"stage": "quantize_mixed", "id": "q", "input": "base", "default_bits": 4, "group_size": 32,
             "rules": [{"match": "lm_head", "bits": 8}, {"match": "*.mlp.*", "bits": 3}]},
            stage,
            {"stage": "validate_gate", "id": "gate_lora", "baseline": "gate_base"},
        ]}))
PY

for c in llama qwen3 llama-linear qwen3-ce qwen3-dropout; do
  D="$W/$c"
  python3 -m mlx_recover.cli run "$D/recipe.yaml" > "$D/py.log" 2>&1 || { tail -20 "$D/py.log"; exit 1; }
  cp -r "$D/py" "$D/rs"
  FNORDS_LORA_INIT="$D/py/stages/lora/adapter_init.safetensors" \
    "$BIN" run "$D/recipe.yaml" --workdir "$D/rs" --redo lora,gate_lora > "$D/rs.log" 2>&1 || { tail -20 "$D/rs.log"; exit 1; }
done

python3 - "$W" <<'PY'
import sys, json, math, pathlib
import mlx.core as mx
from mlx_recover import ops
from mlx_recover.data import fingerprint, load_calibration
from mlx_recover.recipe import load_recipe
w = pathlib.Path(sys.argv[1])
TOL = 1e-4
fail = []
def check(ok, msg):
    if not ok:
        fail.append(msg)
for c in ("llama", "qwen3", "llama-linear", "qwen3-ce", "qwen3-dropout"):
    d = w / c
    st = {k: json.loads((d / k / "state.json").read_text())["stages"] for k in ("py", "rs")}
    log = {k: json.loads((d / k / "stages/lora/train_log.json").read_text()) for k in ("py", "rs")}
    p, r = st["py"]["lora"]["result"], st["rs"]["lora"]["result"]
    print(f"== {c}")
    for k in ("targets", "trainable_params"):
        check(p[k] == r[k], f"{c}: {k} {p[k]} != {r[k]}")
    for k in ("steps", "train_tokens"):
        check(log["py"][k] == log["rs"][k], f"{c}: {k} {log['py'][k]} != {log['rs'][k]}")
    print(f"  targets {r['targets']}, trainable params {r['trainable_params']}, steps {log['rs']['steps']}, tokens {log['rs']['train_tokens']}")
    a, b = (mx.load(str(d / k / "stages/lora/adapter_init.safetensors")) for k in ("py", "rs"))
    check(set(a) == set(b) and all((a[k] == b[k]).all().item() for k in a), f"{c}: the two runs did not start from the same LoRA matrices")
    print(f"  KL before  python {p['kl_before']:.6f}  rust {r['kl_before']:.6f}")
    check(abs(p["kl_before"] - r["kl_before"]) < TOL, f"{c}: kl_before {p['kl_before']} vs {r['kl_before']}")
    if c == "qwen3-dropout":
        # Dropout masks come from different random streams: only require a sane, improving run.
        l = log["rs"]["losses"]
        print(f"  dropout 0.1 (Rust alone): loss {l[0]:.5f} -> {l[-1]:.5f}, KL after python {p['kl_after']:.6f} rust {r['kl_after']:.6f}")
        check(all(math.isfinite(x) for x in l) and r["kl_after"] < r["kl_before"], f"{c}: dropout run did not improve")
        check(abs(p["kl_after"] - r["kl_after"]) / p["kl_after"] < 0.05, f"{c}: kl_after {p['kl_after']} vs {r['kl_after']}")
        continue
    drift = max(abs(x - y) / max(abs(x), 1e-12) for x, y in zip(log["py"]["losses"], log["rs"]["losses"]))
    print(f"  KL after   python {p['kl_after']:.6f}  rust {r['kl_after']:.6f}")
    print(f"  loss curve: first {log['py']['losses'][0]:.6f} / {log['rs']['losses'][0]:.6f}, last {log['py']['losses'][-1]:.6f} / {log['rs']['losses'][-1]:.6f}, max relative difference {drift:.2e}")
    check(abs(p["kl_after"] - r["kl_after"]) < TOL, f"{c}: kl_after {p['kl_after']} vs {r['kl_after']}")
    check(drift < TOL, f"{c}: loss curves differ by {drift:.2e}")
    # The Rust adapter in stock mlx-lm, scored with the Python evaluate.
    recipe = load_recipe(str(d / "recipe.yaml"))
    model, tok, _ = ops.load_model(st["py"]["q"]["result"]["model"], adapter_path=r["adapter"])
    train, valid, _ = load_calibration(recipe.data, tok, recipe.seed)
    teacher = ops.Teacher(st["py"]["teacher_dump"]["result"]["targets"])
    teacher.check(fingerprint(train, valid, recipe.data, recipe.seed))
    kl = ops.evaluate(model, valid, recipe.data, recipe.seed, teacher)["kl"]
    print(f"  Rust adapter loaded by mlx-lm: valid KL {kl:.6f} (Rust said {r['kl_after']:.6f})")
    check(abs(kl - r["kl_after"]) < TOL, f"{c}: adapter reload kl {kl} vs {r['kl_after']}")
    mp, mr = st["py"]["gate_lora"]["result"]["metrics"], st["rs"]["gate_lora"]["result"]["metrics"]
    print("  gate_lora", {k: (round(mp[k], 5), round(mr[k], 5)) for k in ("ppl", "kl", "top1_agreement", "bits_per_weight")})
    check(mp["eval_split"] == mr["eval_split"], f"{c}: gate split differs")
    check(abs(mp["kl"] - mr["kl"]) < TOL and abs(mp["ppl"] - mr["ppl"]) / mp["ppl"] < TOL, f"{c}: gate metrics differ")
if fail:
    print("\nFAIL\n  " + "\n  ".join(fail))
    raise SystemExit(1)
print("\nlora parity OK (tolerance 1e-4)")
PY
