# SPDX-License-Identifier: Apache-2.0
"""Train one study craft: plain SFT LoRA on a slice's rows, prompt masked, CPU (PyTorch + PEFT).

Same objective as `soma sleep`'s default trainer (mlx_lm lora --mask-prompt); written for torch so it
runs in the cloud. Output is an mlx-lm adapter directory.

  python train.py --base DIR --data train-X.jsonl --out DIR [--rank 16] [--steps 160]
"""
import argparse, json, random, time

import torch
from peft import LoraConfig, get_peft_model

from tlib import TARGETS, encode, export_peft_to_mlx, load_base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=160, help="optimizer steps of --batch rows")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    model, tok = load_base(a.base)
    model.config.use_cache = False
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, target_modules=[t.split(".")[-1] for t in TARGETS],
                     bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.train()
    rows = [json.loads(l) for l in open(a.data)]
    seqs = []
    for r in rows:
        p, ans = encode(tok, r)
        ids = p + ans + [tok.convert_tokens_to_ids("<|im_end|>")]
        seqs.append((torch.tensor(ids), len(p)))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / a.steps))
    order, t0, log = [], time.time(), []
    for step in range(a.steps):
        tot = 0.0
        for _ in range(a.batch):
            if not order:
                order = list(range(len(seqs)))
                rng.shuffle(order)
            ids, plen = seqs[order.pop()]
            labels = ids.clone()
            labels[:plen] = -100
            loss = model(input_ids=ids[None], labels=labels[None]).loss / a.batch
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        log.append(round(tot, 4))
        if step % 10 == 0 or step == a.steps - 1:
            print(f"step {step} loss {tot:.4f} {time.time() - t0:.0f}s", flush=True)
    export_peft_to_mlx(model, a.out, a.rank, a.alpha, model.config.num_hidden_layers)
    with open(f"{a.out}/train_log.json", "w") as f:
        json.dump({"data": a.data, "rank": a.rank, "alpha": a.alpha, "lr": a.lr, "steps": a.steps, "batch": a.batch,
                   "seed": a.seed, "seconds": round(time.time() - t0), "loss": log}, f)


if __name__ == "__main__":
    main()
