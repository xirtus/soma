# SPDX-License-Identifier: GPL-3.0-or-later
"""A stand-in trainer for the sleep tests: it "learns" alignment padding only if the data shows it.

The adapter gets skill "padding" when the training set holds a correct answer for a struct that is
not packed, and skill "none" otherwise (a wasted night that the gate must reject).
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model")
ap.add_argument("--data")
ap.add_argument("--adapter-path")
ap.add_argument("--iters", type=int)
ap.add_argument("--resume-adapter-file")
ap.add_argument("-c", dest="config")
a = ap.parse_args()
rows = [json.loads(line) for line in (Path(a.data) / "train.jsonl").read_text().splitlines()]
assert (Path(a.data) / "valid.jsonl").read_text().strip()
shown = sum(1 for r in rows if "NOT packed" in r["messages"][-2]["content"] and "pub const SIZE" in r["messages"][-1]["content"])
out = Path(a.adapter_path)
out.mkdir(parents=True, exist_ok=True)
(out / "adapters.safetensors").write_text(json.dumps({"skill": "padding" if shown >= 1 else "none", "rows": len(rows)}))
# Like mlx-lm: the -c file's lora_parameters (keys included) end up in adapter_config.json; without it, no keys.
lp = json.loads(Path(a.config).read_text())["lora_parameters"] if a.config else {"rank": 8, "scale": 20.0, "dropout": 0.0}
(out / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora", "num_layers": 8, "lora_parameters": lp}))
print(f"trained on {len(rows)} rows for {a.iters} iters")
