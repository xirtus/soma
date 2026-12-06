#!/usr/bin/env bash
# Python vs Rust parity for reap_prune (REAP expert saliency) on tiny random MoE models, in
# both supported layouts (Qwen3-MoE, Granite-MoE), on float and on 4-bit quantized weights.
# Passes when Rust keeps exactly the experts Python keeps in every layer.
# Needs: pip install -e packages/mlx-recover (with mlx, mlx-lm), and the `mlx` feature built
# (on Linux: apt install libopenblas-dev liblapack-dev liblapacke-dev cmake). Usage: scripts/reap_parity.sh [workdir]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
W=${1:-/tmp/fnords-reap-parity}; rm -rf "$W"; mkdir -p "$W"
PY=${PYTHON:-python3}
cargo build -q --release --manifest-path "$HERE/../Cargo.toml" --features mlx --example mlx_dwq
"$PY" - "$W" "$ROOT" <<'PY'
import sys, pathlib
w, root = pathlib.Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, f"{root}/packages/mlx-recover/tests")
from conftest import TINY_CONFIG, TINY_GRANITE, build_tiny_model, write_corpus
write_corpus(w / "calib.jsonl", n=300)
for name, cfg in (("qwen3_moe", TINY_CONFIG), ("granitemoe", TINY_GRANITE)):
    build_tiny_model(w / name / "base", cfg)
    (w / f"{name}.yaml").write_text(f"""name: tiny-reap-{name}
base: {w}/{name}/base
workdir: {w}/{name}/py
seed: 123
data: {{path: {w}/calib.jsonl, num_samples: 160, num_valid: 16, num_test: 16, max_seq_length: 65, batch_size: 4}}
stages:
  - {{stage: reap_prune, id: reap, input: base, prune_ratio: 0.25}}
  - {{stage: reap_prune, id: reap_some, input: base, prune_ratio: 0.5, num_batches: 7}}
  - {{stage: quantize_mixed, id: q4, input: base, default_bits: 4}}
  - {{stage: reap_prune, id: reap_q4, input: q4, prune_ratio: 0.25}}
""")
PY
for m in qwen3_moe granitemoe; do
  "$PY" -m mlx_recover.cli run "$W/$m.yaml" > "$W/$m.py.log" 2>&1
  cp -r "$W/$m/py" "$W/$m/rs"
  "$ROOT/target/release/examples/mlx_dwq" run "$W/$m.yaml" --workdir "$W/$m/rs" --redo reap,reap_some,reap_q4 > "$W/$m.rs.log" 2>&1
done
"$PY" - "$W" <<'PY'
import sys, json, mlx.core as mx
w = sys.argv[1]
for m in ("qwen3_moe", "granitemoe"):
    for stage in ("reap", "reap_some", "reap_q4"):
        p, r = (json.load(open(f"{w}/{m}/{k}/stages/{stage}/reap.json")) for k in ("py", "rs"))
        sp, sr = (json.load(open(f"{w}/{m}/{k}/state.json"))["stages"][stage]["result"] for k in ("py", "rs"))
        rel = max(abs(a - b) / max(abs(a), 1e-12) for x, y in zip(p["saliency"], r["saliency"]) for a, b in zip(x, y))
        # Smallest saliency gap between a kept and a dropped expert: how much room the choice had.
        margin = min(min(s[i] for i in k) - max(v for i, v in enumerate(s) if i not in k) for s, k in zip(p["saliency"], p["kept"]))
        a, b = (mx.load(f"{w}/{m}/{k}/stages/{stage}/model/model.safetensors") for k in ("py", "rs"))
        same = set(a) == set(b) and all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and mx.array_equal(a[k], b[k]).item() for k in a)
        print(f"{m:10s} {stage:9s} kept {'same' if p['kept'] == r['kept'] else 'DIFFER'}  layers {len(p['kept'])}  "
              f"experts {sr['experts_before']}->{sr['experts_after']}  saliency max rel diff {rel:.1e}  margin {margin:.1e}  pruned weights {'identical' if same else 'DIFFER'}")
        assert p["kept"] == r["kept"], f"{m}/{stage}: kept experts differ\npy {p['kept']}\nrs {r['kept']}"
        assert all(sp[k] == sr[k] for k in ("experts_before", "experts_after", "moe_layers", "experts_never_routed"))
        assert rel < 1e-4 and same
print("parity OK")
PY
