# SPDX-License-Identifier: GPL-3.0-or-later
"""LoRA trainer on PyTorch + PEFT with the knobs `soma learn` passes to `mlx_lm lora` (prompt tokens masked).

The adapter keeps PEFT's tensor names, so torch_serve.py loads it but Zebra and mlx_lm do not."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file

from torch_serve import load


def encode(tok, messages: list[dict], limit: int) -> tuple[list[int], list[int]]:
    """(token ids, labels). The reply ends the way the model's own chat template ends it."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    if not full.startswith(prompt):
        raise SystemExit("this model's chat template does not extend its own generation prompt")
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(full[len(prompt):].rstrip("\n"), add_special_tokens=False)["input_ids"]
    return (p + c)[:limit], ([-100] * len(p) + c)[:limit]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("-c", dest="config", required=True)
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    lp = json.loads(Path(a.config).read_text())["lora_parameters"]
    tok, model, device = load(a.model)
    n = model.config.num_hidden_layers
    layers = list(range(max(0, n - a.num_layers), n)) if a.num_layers > 0 else list(range(n))
    # mlx_lm multiplies by `scale`; PEFT by alpha / rank
    peft = {"r": lp["rank"], "lora_alpha": lp["scale"] * lp["rank"], "lora_dropout": lp["dropout"], "bias": "none",
            "task_type": "CAUSAL_LM", "target_modules": [k.split(".")[-1] for k in lp["keys"]], "layers_to_transform": layers}
    model = get_peft_model(model, LoraConfig(**peft))  # adapter weights are fp32 even when the base is not
    rows = [json.loads(line) for line in (Path(a.data) / "train.jsonl").read_text("utf-8").splitlines()]
    data = [encode(tok, r["messages"], a.max_seq_length) for r in rows]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler(device, enabled=model.dtype == torch.float16)
    rng, order, t0 = random.Random(a.seed), [], time.time()
    model.train()
    for it in range(a.iters):
        batch = []
        for _ in range(a.batch_size):
            if not order:
                order = list(range(len(data)))
                rng.shuffle(order)
            batch.append(data[order.pop()])
        width = max(len(ids) for ids, _ in batch)
        grid = lambda rs, fill: torch.tensor([r + [fill] * (width - len(r)) for r in rs], device=device)
        ids = grid([b[0] for b in batch], pad)
        with torch.autocast(device, dtype=model.dtype, enabled=device == "cuda"):
            loss = model(input_ids=ids, attention_mask=grid([[1] * len(b[0]) for b in batch], 0),
                         labels=grid([b[1] for b in batch], -100)).loss
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is {loss.item()} at step {it}")
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
        if it % 20 == 0 or it == a.iters - 1:
            print(f"iter {it} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    out = Path(a.adapter_path)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().cpu() for k, v in get_peft_model_state_dict(model).items()}, str(out / "adapters.safetensors"))
    (out / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": a.num_layers, "lora_parameters": lp, "peft": peft}))


if __name__ == "__main__":
    main()
