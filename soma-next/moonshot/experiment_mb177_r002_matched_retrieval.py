#!/usr/bin/env python3
"""MB177_r002. Matched search over 96 bindings and 16,288 mislabeled near copies.

Default run uses the original backbone without AWQ to isolate retrieval cheaply.
This is a new control experiment, not a reproduction of the Q4 scores.
--self-test runs synthetic CPU checks without Transformers or model downloads.
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

HOST = "Qwen/Qwen2.5-Coder-3B-Instruct"
N, ROWS, D = 96, 16384, 128
KEYS = [f"TELEM_NODE_{i:03d}" for i in range(N)]
PROMPTS = ("Fetch telemetry {}", "Look up the reading for {}")


def fixture(keys):
    device = keys.device
    gen = torch.Generator(device=device).manual_seed(16384)
    src = torch.randint(N, (ROWS - N,), device=device, generator=gen)
    noise = F.normalize(torch.randn(len(src), keys.size(1), device=device, generator=gen))
    # Preserve Wave23's adversarial vote dilution. Each near copy votes
    # for the next record, so pooled label mass can fail even at perfect top-1.
    decoys = F.normalize(0.95 * keys[src] + 0.312 * noise)
    return torch.cat([keys, decoys]), torch.cat([torch.arange(N, device=device), (src + 1) % N])


def fit(features, digits):
    p = torch.eye(D, device=features.device) * 250
    m = torch.zeros_like(p)
    values = F.pad(F.one_hot(digits, 10).flatten(1).float(), (0, D - 50))
    for k, v in zip(features, values):
        pk = p @ k
        gain = pk / (1 + k @ pk)
        m.add_(torch.outer(v - m @ k, gain))
        p.sub_(torch.outer(gain, pk))
    return m


def evaluate(bank, labels, queries, target, features, m, digits):
    cosine = queries @ bank.T
    mass = cosine.new_zeros(len(queries), N)
    mass.scatter_add_(1, labels.expand_as(cosine), (14 * cosine).softmax(1))
    winners = {
        "cosine_top1": labels[cosine.argmax(1)],
        "l1_top1": labels[torch.cdist(queries, bank, p=1).argmin(1)],
        "softmax_label_mass": mass.argmax(1),
        "direct_known_key": target,
    }
    scores = {}
    for name, ids in winners.items():
        decoded = (features[ids] @ m.T)[:, :50].reshape(-1, 5, 10).argmax(2)
        scores[name] = {
            "correct_keys": None if name == "direct_known_key" else int((ids == target).sum()),
            "exact_values": int((decoded == digits[target]).all(1).sum()),
        }
    return scores


def encode():
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HOST)
    model = AutoModel.from_pretrained(HOST, torch_dtype=torch.bfloat16).cuda().eval()
    texts = ["Telemetry key " + k for k in KEYS]
    texts += [prompt.format(k) for prompt in PROMPTS for k in KEYS[::4]]
    tok.padding_side = "right"
    batch = tok(texts, padding=True, return_tensors="pt").to("cuda")
    hidden = model(**batch, output_hidden_states=True, use_cache=False).hidden_states[16]
    last = batch.attention_mask.sum(1) - 1
    vectors = F.normalize(hidden[torch.arange(len(texts), device="cuda"), last].float())
    gen = torch.Generator().manual_seed(177177)
    w = (torch.randn(8, hidden.size(-1), D, generator=gen) * 1.35).cuda()
    acc = (torch.rand(D, generator=gen) * (2 * math.pi)).cuda().repeat(N, 1)
    ids = tok(KEYS, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
    emb = model.get_input_embeddings()(ids.input_ids).float()
    for pos in range(min(8, emb.size(1))):
        acc += (emb[:, pos] @ w[pos]) * ids.attention_mask[:, pos, None]
    # Materialize only the 96 canonical codes needed for fixed-vocabulary reads.
    return vectors[:N].clone(), vectors[N:].clone(), F.normalize(acc.cos())


@torch.inference_mode()
def run(test):
    if test:
        torch.set_num_threads(2)
        keys = features = torch.eye(D)[:N].clone()
        queries = keys[::4].clone()
        prompts = ["synthetic_exact_key"]
    else:
        keys, queries, features = encode()
        prompts = PROMPTS
    device = keys.device
    digits = torch.tensor([[int(c) for c in str(52000 + i * 379)] for i in range(N)], device=device)
    m = fit(features, digits)
    bank, labels = fixture(keys)
    del keys
    target = torch.arange(0, N, 4, device=device)
    # Resident read tensors only. Host, build temporaries, test inputs and
    # answer labels are excluded. Workspace is measured over the scored read.
    persistent = m.nbytes + features.nbytes
    index = bank.nbytes + labels.nbytes
    workspace = None
    if not test:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    results = {}
    for prompt, q in zip(prompts, queries.split(24)):
        scores = evaluate(bank, labels, q, target, features, m, digits)
        l1 = scores["l1_top1"]["exact_values"]
        results[prompt] = dict(scores=scores, queries=len(q),
                               accuracy_pass=l1 >= 22 and l1 - scores["cosine_top1"]["exact_values"] >= 12)
    if test:
        for method in ("cosine_top1", "l1_top1", "direct_known_key"):
            assert scores[method]["exact_values"] == 24
        assert scores["softmax_label_mass"]["correct_keys"] == 0
        assert index == ROWS * (D * 4 + 8) and m.nbytes == 65536
    else:
        torch.cuda.synchronize()
        workspace = torch.cuda.max_memory_allocated() - baseline
    accuracy = all(r["accuracy_pass"] for r in results.values())
    memory = persistent + index < 20_000_000
    return {
        "experiment": "MB177_r002", "host": None if test else HOST,
        "encoder": "synthetic CPU" if test else "BF16 layer 16, no AWQ",
        "bindings": N, "rows": ROWS, "results": results,
        "bytes": {"rls": m.nbytes, "canonical_codes": features.nbytes,
                  "persistent_decoder": persistent, "retrieval_index": index,
                  "persistent_total": persistent + index,
                  "cuda_read_peak_above_baseline": workspace},
        "accuracy_pass": accuracy, "memory_pass": memory,
        "verdict": "SELF_TEST_PASS" if test else ("KEEP" if accuracy and memory else "KILL"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.self_test), indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n")
