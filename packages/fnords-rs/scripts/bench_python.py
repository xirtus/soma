"""The Python recover_lora stage, standalone, on exported batches: the baseline the Rust port is timed against.

Same model, same batches (from export_batches.py), same teacher dump, same flags and the same
report.json schema as ``fnords-lora``. The training step is the stage's own: mlx-lm
``linear_to_lora_layers`` on ``recover_lora.select_targets``, ``ops.distill_loss`` (+ optional CE),
``optim.Adam``, ``nn.value_and_grad``, one ``mx.eval`` per step.

    python scripts/bench_python.py --model runs/x/stages/recover_dwq/model --batches runs/batches \
        --teacher runs/x/stages/teacher_dump/targets --out runs/bench-py \
        --rank 8 --scale 2.0 --lr 2e-5 --epochs 1 --max-bits 3 --temperature 2 --report runs/bench-py/report.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm.tuner.utils import linear_to_lora_layers

from mlx_recover import ops
from mlx_recover.stages.recover_lora import select_targets


def load_batches(root: Path, split: str):
    files = sorted((root / split).glob("*.safetensors"))
    for f in files:
        t = mx.load(str(f))
        yield int(f.stem), t["tokens"], t["lengths"]


def evaluate(model, batches_dir: Path, teacher: ops.Teacher, split: str = "valid") -> dict:
    """ops.evaluate's formulas, over the exported batches (identical to ops.batches by construction)."""
    model.eval()
    nll = ntok = kl = agree = 0.0
    for i, batch, lengths in load_batches(batches_dir, split):
        x, y = batch[:, :-1], batch[:, 1:]
        mask = ops.token_mask(x.shape[1], lengths)
        logits = model(x)
        n = mask.sum()
        ce = (nn.losses.cross_entropy(logits.astype(mx.float32), y) * mask).sum()
        t_logits, ids = teacher.get(split, i)
        klv = ops.distill_loss(logits, t_logits, ids, mask) * n
        t_top = mx.take_along_axis(ids, mx.argmax(t_logits, axis=-1, keepdims=True), axis=-1)
        ag = ((mx.argmax(logits, axis=-1, keepdims=True) == t_top).squeeze(-1) * mask).sum()
        mx.eval(ce, n, klv, ag)
        del logits
        nll += ce.item()
        ntok += n.item()
        kl += klv.item()
        agree += ag.item()
    return {
        "ppl": float(mx.exp(mx.array(nll / ntok)).item()),
        "tokens": int(ntok),
        "kl": kl / ntok,
        "top1_agreement": agree / ntok,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--batches", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-bits", type=int, default=3)
    ap.add_argument("--match", nargs="+", default=["*"])
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--keep-if-worse", action="store_true")
    ap.add_argument("--report", required=True)
    ap.add_argument("--init-adapter", help="start from these LoRA weights (e.g. fnords-lora's <out>/adapter_init.safetensors)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    mx.random.seed(args.seed)
    batches_dir = Path(args.batches)
    model, _, _ = ops.load_model(args.model)  # also applies limit_cache (FNORDS_CACHE_GB)
    teacher = ops.Teacher(args.teacher)
    meta_path = batches_dir / "meta.json"
    if meta_path.exists():
        teacher.check(json.loads(meta_path.read_text())["fingerprint"])

    targets = select_targets(ops.quant_map(model), args.max_bits, args.match)
    if not targets:
        raise SystemExit(f"no quantized layers at or below {args.max_bits} bits match {args.match}")

    t0 = time.perf_counter()
    before = evaluate(model, batches_dir, teacher)
    eval_before_s = time.perf_counter() - t0

    lora = {"rank": args.rank, "scale": args.scale, "dropout": args.dropout, "keys": targets}
    model.freeze()
    linear_to_lora_layers(model, 0, lora)
    if args.init_adapter:
        init = mx.load(args.init_adapter)
        have = ops.trainable(model)
        if set(init) != set(have):
            raise SystemExit(f"--init-adapter keys differ from the LoRA params: {sorted(set(init) ^ set(have))[:4]}")
        model.load_weights(list(init.items()), strict=False)
    n_train = sum(v.size for v in ops.trainable(model).values())

    def loss_fn(x, y, t_logits, ids, mask):
        logits = model(x)
        loss = ops.distill_loss(logits, t_logits, ids, mask, args.temperature)
        if args.ce_weight:
            ce = (nn.losses.cross_entropy(logits.astype(mx.float32), y) * mask).sum() / mask.sum()
            loss = loss + args.ce_weight * ce
        return loss

    opt = optim.Adam(learning_rate=args.lr)
    grad_fn = nn.value_and_grad(model, loss_fn)
    model.train()
    losses, step_times = [], []
    real_tokens = padded_tokens = 0
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for _ in range(args.epochs):
        for i, batch, lengths in load_batches(batches_dir, "train"):
            ts = time.perf_counter()
            x, y = batch[:, :-1], batch[:, 1:]
            t_logits, ids = teacher.get("train", i)
            mask = ops.token_mask(x.shape[1], lengths)
            loss, grads = grad_fn(x, y, t_logits, ids, mask)
            opt.update(model, grads)
            mx.eval(loss, model.parameters(), opt.state)
            losses.append(loss.item())
            real_tokens += int(mask.sum().item())
            padded_tokens += x.size
            step_times.append(time.perf_counter() - ts)
    train_s = time.perf_counter() - t0
    peak_train = mx.get_peak_memory()

    t0 = time.perf_counter()
    after = evaluate(model, batches_dir, teacher)
    eval_after_s = time.perf_counter() - t0
    improved = after["kl"] < before["kl"]

    report = {
        "impl": "python",
        "mlx_version": mx.__version__,
        "platform": platform.platform(),
        "model": args.model,
        "config": {k: v for k, v in vars(args).items() if k not in ("report",)},
        "targets": len(targets),
        "trainable_params": int(n_train),
        "steps": len(losses),
        "train_tokens": real_tokens,
        "train_tokens_padded": padded_tokens,
        "train_time_s": train_s,
        "tokens_per_sec": real_tokens / train_s if train_s else None,
        "mean_step_s": sum(step_times) / len(step_times),
        "eval_before_s": eval_before_s,
        "eval_after_s": eval_after_s,
        "peak_memory_train_bytes": int(peak_train),
        "peak_memory_bytes": int(mx.get_peak_memory()),
        "before": before,
        "after": after,
        "kl_before": before["kl"],
        "kl_after": after["kl"],
        "improved": improved,
        "adapter": None,
        "losses": losses,
    }
    if improved or args.keep_if_worse:
        out = Path(args.out) / "adapter"
        out.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(out / "adapters.safetensors"), ops.trainable(model))
        (out / "adapter_config.json").write_text(
            json.dumps({"fine_tune_type": "lora", "num_layers": 0, "lora_parameters": lora}, indent=1)
        )
        report["adapter"] = str(out)
    else:
        print(f"[warn] KL went {before['kl']:.4f} -> {after['kl']:.4f}; adapter discarded")
    report["wall_time_s"] = time.perf_counter() - t_start
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "losses"}, indent=1))


if __name__ == "__main__":
    main()
