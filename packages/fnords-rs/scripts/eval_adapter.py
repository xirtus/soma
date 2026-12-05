"""Score a model (+ optional adapter, from Rust or Python) with mlx_recover.ops.evaluate.

The one quality yardstick for both implementations: stock ``mlx_lm.load(model, adapter_path=...)``,
the recipe's own calibration split, and the teacher dump's held-out ``test`` split.

    python scripts/eval_adapter.py --recipe recipes/smoke-qwen3-0.6b.yaml --model <model dir> \
        --teacher <targets dir> [--adapter <adapter dir>] [--split test] [--out eval.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlx_recover import ops
from mlx_recover.data import fingerprint, load_calibration
from mlx_recover.recipe import load_recipe


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--adapter", help="adapter dir (adapters.safetensors + adapter_config.json)")
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--out", help="write the metrics here as JSON")
    args = ap.parse_args()

    recipe = load_recipe(args.recipe)
    data_cfg, seed = recipe.data, recipe.seed
    model, tokenizer, _ = ops.load_model(args.model, adapter_path=args.adapter)
    train, valid, test = load_calibration(data_cfg, tokenizer, seed)
    teacher = ops.Teacher(args.teacher)
    teacher.check(fingerprint(train, valid, data_cfg, seed))
    split = args.split
    if split == "test" and not (test and teacher.meta["batches"].get("test")):
        print("[warn] no test split in the data or the teacher dump; scoring valid instead")
        split = "valid"
    data = test if split == "test" else valid
    metrics = ops.evaluate(model, data, data_cfg, seed, teacher, split)
    result = {"model": args.model, "adapter": args.adapter, "split": split, **metrics}
    print(json.dumps(result, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
