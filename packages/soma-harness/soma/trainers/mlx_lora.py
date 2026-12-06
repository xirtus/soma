# SPDX-License-Identifier: GPL-3.0-or-later
"""The default trainer for `soma tune`: mlx-lm LoRA, driven by one JSON spec, reporting as JSON lines.

Run with the Python that has mlx-lm installed (it need not be the harness's own):

    python mlx_lora.py SPEC.json

This file imports nothing from soma, so it runs from a plain path. The contract between `soma tune`
and any trainer is small:

  * read the spec (see soma.tune.trainer_spec);
  * append one JSON object per line to spec["metrics"]:
      {"kind": "data", ...}                  once, before training: row and token counts, dropped rows
      {"kind": "train", "step": N, "train_loss": x, ...}
      {"kind": "val",   "step": N, "val_loss": x}      N = optimizer steps already taken
  * write `NNNNNNN_adapters.safetensors` every spec["checkpoint_steps"] steps into spec["out"],
    and `adapters.safetensors` + `adapter_config.json` at the end;
  * exit 0 on success. SIGTERM means "stop now"; checkpoints already written stay valid.

mlx-lm measures validation loss just before a step, so the loss reported for step N-1 is the closest
measurement to the checkpoint written after step N. `soma tune` pairs them that way and says so.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path


def emit(path: str, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def schedule(spec: dict, iters: int) -> dict | None:
    lr, name = float(spec["learning_rate"]), spec.get("lr_scheduler", "constant")
    warmup = int(round(float(spec.get("warmup_ratio", 0.0)) * iters))
    if name == "constant_with_warmup" and warmup == 0:
        warmup = max(1, iters // 20)
    rest = max(1, iters - warmup)
    if name == "cosine":
        cfg = {"name": "cosine_decay", "arguments": [lr, rest, 0.0]}
    elif name == "linear":
        cfg = {"name": "linear_schedule", "arguments": [lr, 0.0, rest]}
    elif name in ("constant", "constant_with_warmup"):
        if warmup == 0:
            return None
        cfg = {"name": "linear_schedule", "arguments": [lr, lr, rest]}
    else:
        raise SystemExit(f"unknown lr_scheduler {name!r}")
    if warmup:
        cfg["warmup"] = warmup
    return cfg


def fit_rows(rows: list, tokenizer, limit: int, behavior: str, split: str) -> tuple[list, dict]:
    """Apply overlong_row_behavior and count tokens. A truncated row can lose its whole answer, and a row
    with no answer tokens left gives a nan loss under prompt masking, so `truncate` still drops those."""
    kept, over, tokens = [], [], 0
    for i, row in enumerate(rows):
        n = len(tokenizer.apply_chat_template(row["messages"], tools=row.get("tools")))
        if n <= limit:
            kept.append(row)
            tokens += n
            continue
        over.append(i)
        if behavior == "truncate":
            prompt = len(tokenizer.apply_chat_template(row["messages"][:-1], tools=row.get("tools"), add_generation_prompt=True))
            if prompt < limit:
                kept.append(row)
                tokens += limit
    if over and behavior == "error":
        raise SystemExit(f"{split}: {len(over)} rows are longer than max_seq_length={limit} tokens "
                         f"(first: row {over[0] + 1}). Shorten them, raise max_seq_length, or set "
                         "overlong_row_behavior to drop or truncate")
    return kept, {"rows": len(kept), "tokens": tokens, "overlong": len(over), "dropped": len(rows) - len(kept)}


def main(argv: list[str]) -> int:
    spec = json.loads(Path(argv[1]).read_text("utf-8"))
    metrics = spec["metrics"]

    import mlx.core as mx
    import numpy as np
    from mlx_lm import lora
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.datasets import ChatDataset
    from mlx_lm.utils import load

    np.random.seed(int(spec["seed"]))
    model, tokenizer = load(spec["model"])
    data = Path(spec["data"])
    sets, counts = {}, {}
    for split in ("train", "valid"):
        rows = [json.loads(line) for line in (data / f"{split}.jsonl").read_text("utf-8").splitlines() if line.strip()]
        rows, counts[split] = fit_rows(rows, tokenizer, int(spec["max_seq_length"]), spec["overlong_row_behavior"], split)
        sets[split] = rows
    if not sets["train"]:
        raise SystemExit("no training rows are left after overlong_row_behavior")
    batch = int(spec["batch_size"])
    if len(sets["train"]) < batch:
        raise SystemExit(f"batch_size {batch} is larger than the {len(sets['train'])} training rows")
    while sets["valid"] and len(sets["valid"]) < batch:  # mlx-lm needs one full validation batch
        sets["valid"] = sets["valid"] * 2
    iters = int(spec["iters"])
    num_layers = min(int(spec["num_layers"]), len(model.layers)) if int(spec["num_layers"]) > 0 else len(model.layers)
    emit(metrics, {"kind": "data", **counts, "iters": iters, "num_layers": num_layers, "model_layers": len(model.layers)})

    opt = "adamw" if float(spec.get("weight_decay", 0.0)) > 0 else "adam"
    args = dict(lora.CONFIG_DEFAULTS)
    args.update(
        model=spec["model"], train=True, data=str(data), seed=int(spec["seed"]), fine_tune_type="lora",
        num_layers=num_layers, batch_size=batch, iters=iters, val_batches=-1,
        learning_rate=float(spec["learning_rate"]), lr_schedule=schedule(spec, iters),
        optimizer=opt, optimizer_config={opt: {"weight_decay": float(spec["weight_decay"])} if opt == "adamw" else {}},
        steps_per_report=int(spec["report_steps"]), steps_per_eval=int(spec["checkpoint_steps"]),
        save_every=int(spec["checkpoint_steps"]), adapter_path=spec["out"], max_seq_length=int(spec["max_seq_length"]),
        grad_checkpoint=bool(spec.get("grad_checkpoint", False)), mask_prompt=True,
        resume_adapter_file=spec.get("resume_adapter_file"),
        lora_parameters={"keys": list(spec["lora_keys"]), "rank": int(spec["lora_rank"]),
                         "scale": float(spec["lora_scale"]), "dropout": float(spec["lora_dropout"])},
    )
    args = types.SimpleNamespace(**args)

    class Report(TrainingCallback):
        def on_train_loss_report(self, info):
            emit(metrics, {"kind": "train", "step": int(info["iteration"]), "train_loss": float(info["train_loss"]),
                           "learning_rate": float(info["learning_rate"]), "tokens_per_second": float(info["tokens_per_second"]),
                           "iterations_per_second": float(info["iterations_per_second"]),
                           "trained_tokens": int(info["trained_tokens"]), "peak_memory_gb": float(info["peak_memory"])})

        def on_val_loss_report(self, info):
            emit(metrics, {"kind": "val", "step": int(info["iteration"]), "val_loss": float(info["val_loss"])})

    train_set = ChatDataset(sets["train"], tokenizer, mask_prompt=True)
    valid_set = ChatDataset(sets["valid"], tokenizer, mask_prompt=True)
    lora.train_model(args, model, train_set, valid_set, Report())
    emit(metrics, {"kind": "done", "peak_memory_gb": mx.get_peak_memory() / 1e9})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
