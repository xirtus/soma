"""Check the Rust quantize_mixed against the Python stage, tensor for tensor.

    python compare_quantize.py --model DIR --stage stage.json --rust target/release/fnords [--bit-plan P]

Runs packages/mlx-recover's quantize_mixed.run on MODEL, runs `fnords quantize` with the same
stage config, then compares every tensor bit for bit, the config's quantization table, and the
logits both outputs give in stock mlx_lm. Works on any mlx_lm model dir (e.g. Qwen3-0.6B).
"""

import argparse, json, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

import os
import mlx.core as mx

if os.environ.get("FNQ_DEVICE") == "cpu":  # compare against MLX's CPU kernels instead of Metal
    mx.set_default_device(mx.cpu)
import numpy as np
from mlx_lm import load
from mlx_recover.recipe import QuantizeMixed
from mlx_recover.stages import quantize_mixed

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--stage", required=True, help="quantize_mixed stage as JSON (recipe field names)")
ap.add_argument("--rust", required=True)
ap.add_argument("--bit-plan")
ap.add_argument("--work")
a = ap.parse_args()

work = Path(a.work or tempfile.mkdtemp())
stage_json = json.loads(Path(a.stage).read_text())
if a.bit_plan:
    stage_json["bit_plan"] = "plan"
cfg = QuantizeMixed(stage="quantize_mixed", **stage_json)
ctx = SimpleNamespace(
    model_path=lambda m: a.model,
    result=lambda i: {"plan": a.bit_plan},
    stage_dir=lambda i: (work / "py").mkdir(parents=True, exist_ok=True) or work / "py",
)
py = quantize_mixed.run(ctx, SimpleNamespace(stage=cfg, model="base", id="q"))
cmd = [a.rust, "quantize", "--model", a.model, "--out", str(work / "rs"), "--config", a.stage]
if a.bit_plan:
    cmd += ["--bit-plan", a.bit_plan]
rs = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
print("python:", py)
print("rust:  ", rs)


def tensors(d):
    out = {}
    for f in sorted(Path(d).glob("*.safetensors")):
        out.update(mx.load(str(f)))
    return out


p, r = tensors(work / "py/model"), tensors(work / "rs/model")
bad = 0
if set(p) != set(r):
    print("key mismatch:", sorted(set(p) ^ set(r))[:10]); bad += 1
for k in sorted(set(p) & set(r)):
    x, y = p[k], r[k]
    if x.dtype != y.dtype or x.shape != y.shape:
        print("meta", k, x.dtype, y.dtype, x.shape, y.shape); bad += 1; continue
    xv = np.array(x.view(mx.uint16) if x.dtype == mx.bfloat16 else x)
    yv = np.array(y.view(mx.uint16) if y.dtype == mx.bfloat16 else y)
    n = int((xv != yv).sum())
    if n:
        bad += 1
        print(f"DIFF {k} {x.dtype} {n}/{xv.size}")
qp = json.loads((work / "py/model/config.json").read_text())["quantization"]
qr = json.loads((work / "rs/model/config.json").read_text())["quantization"]
if qp != qr:
    bad += 1
    print("config quantization differs:", {k for k in set(qp) | set(qr) if qp.get(k) != qr.get(k)})
print(f"tensors: {len(p)}  differing: {bad}  bpw py {py['bits_per_weight']} rs {rs['bits_per_weight']}")

mp, _ = load(str(work / "py/model"))
mr, _ = load(str(work / "rs/model"))
ids = mx.array([[3, 17, 42, 5, 9, 11, 2, 7]])
lp, lr = mp(ids), mr(ids)
print("max |logit diff| in mlx_lm:", float(mx.abs(lp - lr).max()))
sys.exit(1 if bad or py["bits_per_weight"] != rs["bits_per_weight"] else 0)
