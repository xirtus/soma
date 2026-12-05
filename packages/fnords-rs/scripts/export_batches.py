"""Export the exact calibration batches a Fnords run trains and evaluates on, for the Rust port.

Uses mlx_recover's own recipe, data split and batch iterator (mlx_lm's iterate_batches), so batch
``i`` written here is batch ``i`` of the teacher dump (``<targets>/<split>/{i:010d}.safetensors``).

    python scripts/export_batches.py --recipe recipes/smoke-qwen3-0.6b.yaml --out runs/batches \
        [--model <dir or repo; default: recipe.base, only its tokenizer is used>] [--teacher <targets dir>]

Writes ``<out>/{train,valid,test}/{i:010d}.safetensors`` with

* ``tokens``  int32 [B, L]: padded token ids, exactly what the stage feeds the model (it uses
  ``x = tokens[:, :-1]``, ``y = tokens[:, 1:]``);
* ``lengths`` int32 [B, 2]: iterate_batches' ``(offset, length)`` pairs. ``ops.token_mask`` only
  uses column 1: position t of x is a real prediction iff ``t + 1 < length``.

plus ``<out>/meta.json`` (fingerprint, batch counts, data config, seed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx

from mlx_recover import ops
from mlx_recover.data import fingerprint, load_calibration
from mlx_recover.recipe import load_recipe


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--model", help="model whose tokenizer to use (default: the recipe's base)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", help="teacher targets dir; if given, its fingerprint must match")
    args = ap.parse_args()

    recipe = load_recipe(args.recipe)
    data_cfg, seed = recipe.data, recipe.seed
    # Lazy load: only the tokenizer is touched, weights are never materialized.
    _, tokenizer, _ = ops.load_model(args.model or recipe.base)
    train, valid, test = load_calibration(data_cfg, tokenizer, seed)
    fp = fingerprint(train, valid, data_cfg, seed)
    if args.teacher:
        ops.Teacher(args.teacher).check(fp)

    out = Path(args.out)
    counts = {}
    for split, data in (("train", train), ("valid", valid), ("test", test)):
        if not data:
            continue
        (out / split).mkdir(parents=True, exist_ok=True)
        n = 0
        for i, (batch, lengths) in ops.batches(data, data_cfg, seed):
            mx.save_safetensors(
                str(out / split / f"{i:010d}.safetensors"),
                {"tokens": batch.astype(mx.int32), "lengths": lengths.astype(mx.int32)},
            )
            n += 1
        counts[split] = n
    meta = {
        "fingerprint": fp,
        "seed": seed,
        "data": data_cfg.model_dump(mode="json"),
        "batches": counts,
        "recipe": str(args.recipe),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
