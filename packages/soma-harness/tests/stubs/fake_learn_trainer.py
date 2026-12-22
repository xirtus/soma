# SPDX-License-Identifier: GPL-3.0-or-later
"""A stand-in trainer for the learn tests: the adapter "knows" the questions and passages it was shown.

FAKE_LEARN=noop writes an adapter that learned nothing; FAKE_LEARN=forget one that learned the content and
lost the general set. The gate must refuse both.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from soma.learn import norm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model")
ap.add_argument("--data")
ap.add_argument("--adapter-path")
ap.add_argument("--iters", type=int)
ap.add_argument("-c", dest="config")
ap.add_argument("--batch-size", type=int, default=0)
a = ap.parse_args()
valid = (Path(a.data) / "valid.jsonl").read_text().splitlines()
assert len(valid) >= max(1, a.batch_size), f"valid.jsonl has {len(valid)} rows, batch size {a.batch_size}"
rows = [json.loads(line) for line in (Path(a.data) / "train.jsonl").read_text().splitlines()]
mode = os.environ.get("FAKE_LEARN", "")
questions = [norm(r["messages"][0]["content"]) for r in rows if not r["messages"][0]["content"].startswith("Recall the passage")]
assert any(q == norm("Name three fruits.") for q in questions), "no anchor rows"
passages = [r["messages"][1]["content"] for r in rows if r["messages"][0]["content"].startswith("Recall the passage")]
if mode == "noop":
    questions, passages = [], []
out = Path(a.adapter_path)
out.mkdir(parents=True, exist_ok=True)
(out / "adapters.safetensors").write_text(json.dumps({"questions": questions, "passages": passages, "forgets": mode == "forget"}))
lp = json.loads(Path(a.config).read_text())["lora_parameters"]
(out / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora", "num_layers": 8, "lora_parameters": lp}))
print(f"trained on {len(rows)} rows for {a.iters} iters")
