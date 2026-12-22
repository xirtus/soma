#!/usr/bin/env python3
"""MB177_r004. Paired GPU timing of streamed r003 and fused packed cosine.

The index and decoder are unchanged. Per-row positive scales cancel under
cosine normalization. Each Triton program decodes 64 rows x 64 packed bytes
at a time on chip. Global search scratch is a [48,16384] FP32 score matrix
(3 MiB) plus rotated queries and reductions, never a dense decoded bank.
CUDA event timings begin with query embeddings and include rotation and RLS.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import experiment_mb177_r002_matched_retrieval as base
import experiment_mb177_r003_packed_cosine as prev

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _score(Q, P, Out, B: tl.constexpr, N: tl.constexpr, H: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # Q stores all even coordinates, then all odd coordinates.
        i = tl.arange(0, BM)
        j = tl.program_id(0) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        norm2 = tl.zeros((BN,), tl.float32)
        for k in range(0, H, BK):
            t = k + tl.arange(0, BK)
            p = tl.load(P + j[:, None] * H + t[None, :]).to(tl.int32)
            lo = ((p & 15) ^ 8) - 8
            hi = ((p >> 4) ^ 8) - 8
            norm2 += tl.sum(lo * lo + hi * hi, axis=1).to(tl.float32)
            ptr = Q + i[:, None] * (2 * H) + t[None, :]
            even = tl.load(ptr, mask=i[:, None] < B, other=0.0)
            odd = tl.load(ptr + H, mask=i[:, None] < B, other=0.0)
            acc = tl.dot(even, tl.trans(lo.to(tl.float16)), acc)
            acc = tl.dot(odd, tl.trans(hi.to(tl.float16)), acc)
        scores = acc / tl.sqrt(tl.maximum(norm2, 1.0))[None, :]
        tl.store(Out + i[:, None] * N + j[None, :], scores, mask=i[:, None] < B)


def fused_read(q, packed, signs, labels, codes, m):
    rotated = prev.rotate(q, signs)
    x = torch.cat((rotated[:, ::2], rotated[:, 1::2]), dim=1).half()
    n, h = packed.shape
    assert len(q) == 48 and n % 64 == h % 64 == 0 and packed.is_contiguous()
    scores = q.new_empty(len(q), n)
    if q.is_cuda:
        _score[(n // 64,)](x, packed, scores, len(q), n, h, 64, 64, 64, num_warps=4)
    else:
        # CPU algebra check only. This branch never benchmarks the kernel.
        for start in range(0, n, 64):
            block = slice(start, start + 64)
            p = packed[block].int()
            lo = ((p & 15) ^ 8) - 8
            hi = ((p >> 4) ^ 8) - 8
            y = torch.cat((lo, hi), dim=1).float()
            scores[:, block] = x.float() @ F.normalize(y).T
    return prev.decode(labels[scores.argmax(1)], codes, m)


@torch.inference_mode()
def run(test):
    if test:
        torch.set_num_threads(2)
        codes = torch.eye(base.D)[:base.N].clone()
        keys = F.normalize(torch.randn(base.N, base.D, generator=torch.Generator().manual_seed(4)))
        queries = keys[::4].repeat(2, 1)
    else:
        keys, queries, codes = base.encode()
    device = keys.device
    digits = torch.tensor([[int(c) for c in str(52000 + i * 379)] for i in range(base.N)], device=device)
    m = base.fit(codes, digits)
    bank, labels = base.fixture(keys)
    del keys
    dense = prev.dense_read(queries, bank, labels, codes, m)
    signs = torch.randint(2, (bank.size(1),), generator=torch.Generator().manual_seed(177003))
    signs = (signs * 2 - 1).to(device=device, dtype=torch.int8)
    packed, scales = prev.compress(bank, signs)
    del bank
    if not test:
        torch.cuda.empty_cache()

    def streamed(q):
        return prev.packed_read(q, packed, scales, signs, labels, codes, m)

    def fused(q):
        return fused_read(q, packed, signs, labels, codes, m)

    # Validate both paths before timing. prev.benchmark also warms each
    # implementation separately before averaging five full-batch CUDA events.
    old, new = streamed(queries), fused(queries)
    target = torch.arange(0, base.N, 4, device=device).repeat(2)
    results = {}
    for name, (ids, pred) in (("dense", dense), ("r003", old), ("r004", new)):
        exact = (pred == digits[target]).all(1)
        results[name] = dict(correct_keys=int((ids == target).sum()), exact_values=int(exact.sum()),
                             exact_per_batch=[int(s.sum()) for s in exact.split(24)])
    identical = int((old[0] == new[0]).sum())
    persistent = sum(t.nbytes for t in (packed, signs, scales, labels, codes, m))
    correct = identical == 48 and all(r["exact_values"] == 48 for r in results.values())
    perf_old = prev.benchmark(streamed, queries)
    perf_new = prev.benchmark(fused, queries)
    speedup = None if test else perf_old["batch_ms"] / perf_new["batch_ms"]
    if test:
        assert correct and persistent < 20_000_000
        verdict = "CPU_ALGEBRA_PASS"
    elif correct and persistent < 20_000_000 and speedup >= 5:
        verdict = "KEEP_SPEED_REPAIR"
    else:
        verdict = "KILL_SPEED_REPAIR"
    return dict(experiment="MB177_r004", scope="packed batch search", rows=base.ROWS,
                bindings=base.N, host="synthetic CPU" if test else base.HOST,
                results=results, same_label_count=identical, persistent_bytes=persistent,
                score_scratch_bytes=len(queries) * len(packed) * 4,
                offline_dense_and_packed_coexist=True, cuda_from_embeddings=dict(r003=perf_old, r004=perf_new),
                batch_speedup=speedup, verdict=verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.self_test), indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n")
