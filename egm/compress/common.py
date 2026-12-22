# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared harness for the weight-compression study (Qwen3-0.6B, CPU, torch f32).

Public data only: WikiText-2 (train split for calibration, test split for
scoring). Scores are perplexity ratio and mean token KL against the float
model's own next-token distribution on the same windows.
"""
import json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

WORK = os.environ.get("EGMC_WORK", "/home/user/work")
MODEL_DIR = os.environ.get("EGMC_MODEL", f"{WORK}/dl/qwen3-0.6b")
DATA_DIR = os.environ.get("EGMC_DATA", f"{WORK}/dl/wikitext2")
CACHE = f"{WORK}/cache"
os.makedirs(CACHE, exist_ok=True)
TYPES = ("gate_proj", "up_proj", "down_proj")
torch.set_num_threads(int(os.environ.get("EGMC_THREADS", "4")))


def load_model():
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float32)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def tokens(split, n_windows, seq, seed=0):
    path = f"{CACHE}/tok_{split}_{n_windows}x{seq}_s{seed}.npy"
    if os.path.exists(path):
        return torch.from_numpy(np.load(path))
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    text = "\n".join(t for t in load_from_disk(DATA_DIR)[split]["text"] if t.strip())
    ids = np.array(tok(text[:4_000_000])["input_ids"], dtype=np.int64)
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.choice(len(ids) - seq - 1, size=n_windows, replace=False))
    out = np.stack([ids[s:s + seq] for s in starts])
    np.save(path, out)
    return torch.from_numpy(out)


def mlp_weights(model):
    """{(layer, type): float32 tensor [out, in]} (references, not copies)."""
    return {(i, t): getattr(l.mlp, t).weight.data
            for i, l in enumerate(model.model.layers) for t in TYPES}


def set_mlp_weights(model, ws):
    for (i, t), w in ws.items():
        getattr(model.model.layers[i].mlp, t).weight.data = w.to(torch.float32)


EVAL_N, EVAL_SEQ = 16, 512


@torch.no_grad()
def teacher_logprobs(model):
    """float16 memmap [N, seq-1, vocab] of the float model's log-probs."""
    path = f"{CACHE}/teacher_lp_{EVAL_N}x{EVAL_SEQ}.npy"
    ids = tokens("test", EVAL_N, EVAL_SEQ)
    V = model.config.vocab_size
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    mm = np.lib.format.open_memmap(path + ".tmp.npy", mode="w+", dtype=np.float16,
                                   shape=(EVAL_N, EVAL_SEQ - 1, V))
    for i in range(EVAL_N):
        lp = F.log_softmax(model(ids[i:i + 1]).logits[0, :-1], -1)
        mm[i] = lp.numpy().astype(np.float16)
    mm.flush(); del mm
    os.rename(path + ".tmp.npy", path)
    return np.load(path, mmap_mode="r")


@torch.no_grad()
def evaluate(model, teacher_lp, n=EVAL_N):
    """Returns dict(ppl, nll, kl). kl = mean_t KL(teacher || student), nats."""
    ids = tokens("test", EVAL_N, EVAL_SEQ)
    nll = kl = 0.0; cnt = 0
    for i in range(n):
        lp = F.log_softmax(model(ids[i:i + 1]).logits[0, :-1], -1)
        tgt = ids[i, 1:]
        nll += -lp.gather(1, tgt[:, None]).sum().item()
        tl = torch.from_numpy(np.asarray(teacher_lp[i])).float()
        kl += (tl.exp() * (tl - lp)).sum().item()
        cnt += len(tgt)
    return {"nll": nll / cnt, "ppl": math.exp(nll / cnt), "kl": kl / cnt}


@torch.no_grad()
def calib_acts(model, n_windows=48, seq=256):
    """MLP inputs per layer on WikiText-2 train: float16 [L, N*seq, d]."""
    path = f"{CACHE}/mlp_in_{n_windows}x{seq}.npy"
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    ids = tokens("train", n_windows, seq, seed=1)
    L = len(model.model.layers); d = model.config.hidden_size
    mm = np.lib.format.open_memmap(path + ".tmp.npy", mode="w+", dtype=np.float16,
                                   shape=(L, n_windows * seq, d))
    cur = {}
    hooks = [l.mlp.register_forward_hook(
        lambda mod, inp, out, i=i: cur.__setitem__(i, inp[0][0]))
        for i, l in enumerate(model.model.layers)]
    for b in range(n_windows):
        model(ids[b:b + 1])
        for i in range(L):
            mm[i, b * seq:(b + 1) * seq] = cur[i].numpy().astype(np.float16)
    for h in hooks: h.remove()
    mm.flush(); del mm
    os.rename(path + ".tmp.npy", path)
    return np.load(path, mmap_mode="r")


def log_result(name, rec, path=None):
    path = path or f"{WORK}/results.jsonl"
    rec = {"name": name, **rec, "time": time.strftime("%H:%M:%S")}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
