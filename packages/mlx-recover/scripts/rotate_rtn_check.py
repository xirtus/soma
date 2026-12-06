"""Does Hadamard rotation help round-to-nearest group quantization? A CPU check that needs no Mac.

    pip install "mlx[cpu]" mlx-lm torch transformers   # + this package
    fnords calib <dirs> --out calib.jsonl --max-rows 600
    python scripts/rotate_rtn_check.py --calib calib.jsonl --bits 4,3 --variants plain,fold,full

Weights are quantized and dequantized with MLX's own affine quantizer (`mx.quantize`, so the
numbers are exactly what `quantize_mixed` stores), then the model runs in torch float32: MLX's
CPU backend on Linux is single-threaded and ~50x slower than torch here. Reports perplexity on
calibration rows, KL over the float model's top-256 tokens, top-1 agreement and, with
--code-tasks N, the loss on the reference fixes of the N shortest smoke eval tasks (the same
prompt and answer text as evals/reports/solution_nll.py).

Variants: plain (no change), fold (RMSNorm scales folded into the next linear layers, no
rotation), r1 (fold + residual-stream rotation), full (r1 + per-head v/o rotation, the `rotate`
stage), blockN (full, but Hadamard blocks of size N instead of the whole dimension).
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import mlx_recover.stages.rotate as R

ROOT = Path(__file__).resolve().parents[3]


def variant(raw, cfg, mode, seed):
    if mode == "plain":
        return dict(raw, **{"lm_head.weight": raw["model.embed_tokens.weight"]})
    orig, hidden = R.rot_in, cfg["hidden_size"]
    if mode == "fold":
        R.rot_in = lambda w, s: w
    elif mode == "r1":
        R.rot_in = lambda w, s: orig(w, s) if s.shape[0] == hidden else w
    elif mode.startswith("block"):
        b = int(mode[5:])

        def blocked(w, s):
            n = w.shape[-1]
            if b >= n:
                return orig(w, s)
            return mx.hadamard_transform((w * s).reshape(*w.shape[:-1], n // b, b), scale=1 / math.sqrt(b)).reshape(w.shape)

        R.rot_in = blocked
    elif mode != "full":
        raise SystemExit(f"unknown variant {mode}")
    try:
        return R.rotate_weights(raw, cfg, seed, heads=True)[0]
    finally:
        R.rot_in = orig


def fakequant(weights, bits, gs):
    out = {}
    for k, v in weights.items():
        if v.ndim == 2 and k.endswith(".weight") and v.shape[-1] % gs == 0:
            q, s, b = mx.quantize(v, gs, bits)
            out[k] = mx.dequantize(q, s, b, gs, bits).astype(v.dtype)
        else:
            out[k] = v
    return out


def to_torch(snap, weights):
    c = AutoConfig.from_pretrained(snap)
    c.tie_word_embeddings = False
    m = AutoModelForCausalLM.from_config(c, dtype=torch.float32)
    sd = {k: torch.from_numpy(np.array(v.astype(mx.float32))) for k, v in weights.items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--bits", default="4,3")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--variants", default="plain,fold,full")
    ap.add_argument("--code-tasks", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(torch.get_num_threads())

    from huggingface_hub import snapshot_download

    snap = snapshot_download(a.model)
    tok = AutoTokenizer.from_pretrained(snap)
    cfg = json.loads(Path(snap, "config.json").read_text())
    raw = {}
    for f in sorted(glob.glob(f"{snap}/*.safetensors")):
        raw.update(mx.load(f))
    if cfg.get("tie_word_embeddings"):
        raw.pop("lm_head.weight", None)
    rows = [json.loads(line)["text"] for line in open(a.calib)]
    idx = np.random.default_rng(0).permutation(len(rows))[: a.rows]
    seqs = [s for s in (tok.encode(rows[i])[: a.seq] for i in idx) if len(s) >= 32]

    tasks = []
    if a.code_tasks:
        sys.path[:0] = [str(ROOT / "evals"), str(ROOT / "evals" / "reports")]
        from soma_evals import prompt
        from solution_nll import answer_text, select_tasks

        def pair(t):
            head = tok.apply_chat_template(prompt.build_messages(t), add_generation_prompt=True, enable_thinking=False, tokenize=False)
            return tok.encode(head, add_special_tokens=False), tok.encode(answer_text(t), add_special_tokens=False)

        tasks = sorted((pair(t) for t in select_tasks(smoke=True)), key=lambda pa: len(pa[0]) + len(pa[1]))[: a.code_tasks]

    ref = []

    @torch.no_grad()
    def measure(m):
        nll = kl = agree = 0.0
        for j, s in enumerate(seqs):
            lg = m(torch.tensor([s])).logits[0].float()
            lp = torch.log_softmax(lg, -1)
            nll += -lp[:-1].gather(1, torch.tensor(s[1:])[:, None]).sum().item()
            top = lg.argmax(-1)
            if len(ref) < len(seqs):
                v, i = lg.topk(256, -1)
                ref.append((torch.log_softmax(v, -1), i, top))
            else:
                t_lp, i, t_top = ref[j]
                kl += (t_lp.exp() * (t_lp - torch.log_softmax(lg.gather(1, i), -1))).sum().item()
                agree += (top == t_top).sum().item()
        n = sum(len(s) for s in seqs)
        row = {"ppl": math.exp(nll / (n - len(seqs))), "kl_top256": kl / n, "top1": agree / n}
        if tasks:
            T = N = 0.0
            for p, ans in tasks:
                h = m.model(torch.tensor([p + ans])).last_hidden_state[0, len(p) - 1 : -1]
                tgt = torch.tensor(ans)
                for c in range(0, len(ans), 256):
                    T += -torch.log_softmax(m.lm_head(h[c : c + 256]).float(), -1).gather(1, tgt[c : c + 256, None]).sum().item()
                N += len(ans)
            row["code_nll"] = T / N
        return row

    results = []

    def report(name, bits, m, w):
        t = time.time()
        row = {"variant": name, "bits": bits, "group_size": a.group_size if bits else None, **measure(m)}
        if results:
            row["ppl_ratio"] = row["ppl"] / results[0]["ppl"]
            if "code_nll" in row:
                row["code_nll_ratio"] = row["code_nll"] / results[0]["code_nll"]
        row["params_M"] = round(sum(v.size for v in w.values()) / 1e6, 1)
        row["sec"] = round(time.time() - t)
        results.append(row)
        print(json.dumps(row), flush=True)

    report("float", None, to_torch(snap, variant(raw, cfg, "plain", a.seed)), raw)
    for mode in a.variants.split(","):
        w = variant(raw, cfg, mode, a.seed)
        for bits in map(int, a.bits.split(",")):
            m = to_torch(snap, fakequant(w, bits, a.group_size))
            report(mode, bits, m, w)
            del m
            gc.collect()
        del w
        gc.collect()
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
