#!/usr/bin/env bash
# Python vs Rust parity for teacher_dump + recover_dwq on a tiny random Qwen3 (CPU is fine).
# LoRA here starts from different random inits; the strict LoRA check is lora_parity.sh.
# Needs: pip install -e packages/mlx-recover (with mlx, mlx-lm), and the `mlx` feature built
# (on Linux: apt install libopenblas-dev liblapack-dev liblapacke-dev cmake).
# Usage: scripts/dwq_parity.sh [--compare-only] [workdir]
#   --compare-only          redo only the comparison on an earlier run's workdir
#   FNORDS_PARITY_TOL_SCALE multiplies every tolerance (default 1). CI reruns the comparison
#                           with 0 and expects it to fail, so a broken tolerance cannot pass.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
COMPARE_ONLY=0; if [ "${1:-}" = "--compare-only" ]; then COMPARE_ONLY=1; shift; fi
W=${1:-/tmp/fnords-dwq-parity}
if [ "$COMPARE_ONLY" = 0 ]; then
rm -rf "$W"; mkdir -p "$W"
trap 'for f in "$W"/*.log; do [ -f "$f" ] && { echo "--- $f"; tail -n 40 "$f"; }; done' ERR
cargo build -q --release --manifest-path "$HERE/../Cargo.toml" --features mlx --example mlx_dwq
python3 - "$W" "$ROOT" <<'PY'
import sys, pathlib
w, root = pathlib.Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, f"{root}/packages/mlx-recover/tests")
from conftest import build_tiny_model, write_corpus
build_tiny_model(w / "base", {"model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 3,
    "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "rms_norm_eps": 1e-6, "vocab_size": 128, "rope_theta": 1e6, "tie_word_embeddings": True,
    "max_position_embeddings": 256, "eos_token_id": 1})
write_corpus(w / "calib.jsonl", n=300)
write_corpus(w / "heldout.jsonl", n=24, seed=7)
(w / "tiny.yaml").write_text(f"""name: tiny-dwq
base: {w}/base
workdir: {w}/py
seed: 123
data: {{path: {w}/calib.jsonl, heldout: {w}/heldout.jsonl, num_samples: 160, num_valid: 16, num_test: 16, max_seq_length: 65, batch_size: 4}}
stages:
  - {{stage: teacher_dump, top_k: 32, dtype: float32}}
  - {{stage: validate_gate, id: gate_base}}
  - {{stage: quantize_mixed, id: u3, input: base, default_bits: 3}}
  - {{stage: recover_dwq, id: u3_dwq, learning_rate: 3.0e-4, temperature: 1.0}}
  - {{stage: validate_gate, id: gate_dwq, baseline: gate_base}}
  - {{stage: recover_lora, id: lora, max_bits: 3, match: ["model.layers.*"], rank: 4, scale: 2.0, learning_rate: 1.0e-3}}
  - {{stage: validate_gate, id: gate_lora, baseline: gate_base}}
""")
PY
python3 -m mlx_recover.cli run "$W/tiny.yaml" > "$W/py.log" 2>&1
cp -r "$W/py" "$W/rs"
"$ROOT/target/release/examples/mlx_dwq" run "$W/tiny.yaml" --workdir "$W/rs" --redo teacher_dump,gate_base,u3_dwq,gate_dwq,lora,gate_lora > "$W/rs.log" 2>&1
trap - ERR
fi
python3 - "$W" <<'PY'
import os, sys, json, mlx.core as mx
w = sys.argv[1]
S = float(os.environ.get("FNORDS_PARITY_TOL_SCALE", "1"))
print(f"device {mx.default_device()}, mlx {mx.__version__}, tolerance scale {S:g}")
st = {k: json.load(open(f"{w}/{k}/state.json"))["stages"] for k in ("py", "rs")}
ip, ir = (json.load(open(f"{w}/{k}/stages/teacher_dump/targets/index.json")) for k in ("py", "rs"))
assert ip["fingerprint"] == ir["fingerprint"], "calibration batches differ"
d = 0.0
for i in range(ip["batches"]["train"]):
    a, b = (mx.load(f"{w}/{k}/stages/teacher_dump/targets/train/{i:010d}.safetensors") for k in ("py", "rs"))
    assert (mx.sort(a["indices"], -1) == mx.sort(b["indices"], -1)).all().item(), f"top-k ids differ in batch {i}"
    d = max(d, mx.abs(mx.sort(a["logits"], -1) - mx.sort(b["logits"], -1)).max().item())
p, r = st["py"]["u3_dwq"]["result"], st["rs"]["u3_dwq"]["result"]
print(f"fingerprint {ip['fingerprint']} matches; teacher top-k max |diff| {d:.2e}")
print(f"DWQ KL  python {p['kl_before']:.4f} -> {p['kl_after']:.4f}   rust {r['kl_before']:.4f} -> {r['kl_after']:.4f}")
assert d < 1e-4 * S, f"teacher logits differ by {d:.2e}"
assert abs(p["kl_before"] - r["kl_before"]) < 1e-5 * S, "KL before DWQ differs"
assert r["improved"] and abs(p["kl_after"] - r["kl_after"]) / p["kl_after"] < 0.05 * S, "KL after DWQ differs"
p, r = st["py"]["lora"]["result"], st["rs"]["lora"]["result"]
print(f"LoRA KL python {p['kl_before']:.4f} -> {p['kl_after']:.4f} ({p['targets']} targets, {p['trainable_params']} params)   rust {r['kl_before']:.4f} -> {r['kl_after']:.4f} ({r['targets']}, {r['trainable_params']})")
assert p["targets"] == r["targets"] and p["trainable_params"] == r["trainable_params"]
for g in ("gate_base", "gate_dwq", "gate_lora"):
    mp, mr = st["py"][g]["result"]["metrics"], st["rs"][g]["result"]["metrics"]
    print(g, {k: (round(mp[k], 5), round(mr[k], 5)) for k in ("ppl", "kl", "top1_agreement", "bits_per_weight")}, mp["eval_split"], mr["eval_split"])
    assert mp["eval_split"] == mr["eval_split"]
mp, mr = st["py"]["gate_base"]["result"]["metrics"], st["rs"]["gate_base"]["result"]["metrics"]
assert abs(mp["ppl"] - mr["ppl"]) / mp["ppl"] < 1e-4 * S and abs(mp["kl"] - mr["kl"]) < 1e-5 * S, "base gate metrics differ"
assert ip["heldout_fingerprint"] == ir["heldout_fingerprint"], "held-out rows differ"
for g in ("gate_base", "gate_dwq"):
    mp, mr = st["py"][g]["result"]["metrics"], st["rs"][g]["result"]["metrics"]
    print(g, "heldout", {k: (round(mp[k], 5), round(mr[k], 5)) for k in ("heldout_ppl", "heldout_kl", "heldout_top1_agreement")})
    assert mp["heldout_tokens"] == mr["heldout_tokens"]
mp, mr = st["py"]["gate_base"]["result"]["metrics"], st["rs"]["gate_base"]["result"]["metrics"]
assert abs(mp["heldout_ppl"] - mr["heldout_ppl"]) / mp["heldout_ppl"] < 1e-4 * S and abs(mp["heldout_kl"] - mr["heldout_kl"]) < 1e-5 * S, "held-out gate metrics differ"
print("parity OK")
PY
