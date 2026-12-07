# SPDX-License-Identifier: GPL-3.0-or-later
"""A stand-in for soma/trainers/mlx_lora.py: same spec, same metrics lines, same checkpoint files.

Like mlx-lm it measures validation loss just before a step (reported as "steps taken"), at the first step,
every checkpoint_steps and at the last. FAKE_VAL_CURVE is a JSON list of the losses it reports after the
base measurement; FAKE_STEP_S slows each step; FAKE_FAIL makes it exit 7; FAKE_KEYS overrides the LoRA keys.
"""
import json
import os
import sys
import time
from pathlib import Path

spec = json.loads(Path(sys.argv[1]).read_text())
out = Path(spec["out"])
out.mkdir(parents=True, exist_ok=True)
rows = {s: [json.loads(x) for x in (Path(spec["data"]) / f"{s}.jsonl").read_text().splitlines()] for s in ("train", "valid")}


def emit(rec):
    with open(spec["metrics"], "a") as f:
        f.write(json.dumps(rec) + "\n")


emit({"kind": "data", "train": {"rows": len(rows["train"]), "tokens": 100, "overlong": 0, "dropped": 0},
      "valid": {"rows": len(rows["valid"]), "tokens": 10, "overlong": 0, "dropped": 0}, "iters": spec["iters"]})
if os.environ.get("FAKE_FAIL"):
    print("boom: out of memory")
    sys.exit(7)
keys = json.loads(os.environ["FAKE_KEYS"]) if os.environ.get("FAKE_KEYS") else spec["lora_keys"]
(out / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora", "num_layers": spec["num_layers"], "lora_parameters": {
    "keys": keys, "rank": spec["lora_rank"], "scale": spec["lora_scale"], "dropout": spec["lora_dropout"]}}))
curve = json.loads(os.environ.get("FAKE_VAL_CURVE", "[]"))
k, iters, n = spec["checkpoint_steps"], spec["iters"], 0
for it in range(1, iters + 1):
    if it == 1 or it % k == 0 or it == iters:
        if it == 1:
            loss = 3.0
        else:
            loss = curve[n] if n < len(curve) else 2.0 / (1 + n)
            n += 1
        emit({"kind": "val", "step": it - 1, "val_loss": loss})
    time.sleep(float(os.environ.get("FAKE_STEP_S", "0")))
    emit({"kind": "train", "step": it, "train_loss": 2.5 / it, "learning_rate": spec["learning_rate"],
          "tokens_per_second": 1000.0, "iterations_per_second": 10.0, "trained_tokens": it * 50, "peak_memory_gb": 1.5})
    if it % k == 0:
        for name in ("adapters.safetensors", f"{it:07d}_adapters.safetensors"):
            (out / name).write_text(json.dumps({"step": it}))
(out / "adapters.safetensors").write_text(json.dumps({"step": iters}))
emit({"kind": "done", "peak_memory_gb": 1.5})
