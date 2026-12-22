#!/usr/bin/env python3
"""MB177_r003. Compression-only test on the r002 96-binding decoy fixture.

The offline conversion holds the FP32 bank and packed destination simultaneously.
CUDA event times include query rotation, streamed search and RLS decoding from
precomputed embeddings, excluding the host encoder, data transfers and scoring.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import experiment_mb177_r002_matched_retrieval as base

CHUNK = 128


def rotate(x, signs):
    """Shared orthogonal transform spreads outliers before rounding to int4."""
    n, width = x.shape
    assert width & (width - 1) == 0
    y = x * signs
    stride = 1
    while stride < width:
        a, b = y.view(n, -1, 2, stride).unbind(2)
        y = torch.stack((a + b, a - b), dim=2)
        stride *= 2
    return y.view(n, width) / width**0.5


def pack(q):
    # Low nibble first, two's complement.
    return ((q[:, ::2] & 15) | (q[:, 1::2] << 4)).to(torch.uint8)


def unpack(p):
    s = p.view(torch.int8)
    return torch.stack(((s << 4) >> 4, s >> 4), dim=2).flatten(1)


def compress(bank, signs):
    n, width = bank.shape
    packed = torch.empty(n, width // 2, device=bank.device, dtype=torch.uint8)
    scales = bank.new_empty(n, 1)
    for start in range(0, n, CHUNK):
        block = slice(start, start + CHUNK)
        y = rotate(bank[block], signs)
        scales[block] = y.abs().amax(1, keepdim=True).clamp_min_(1e-12) / 7
        packed[block] = pack((y / scales[block]).round_().clamp_(-7, 7).to(torch.int8))
    return packed, scales


def decode(ids, codes, m):
    return ids, (codes[ids] @ m.T)[:, :50].reshape(-1, 5, 10).argmax(2)


def dense_read(q, bank, labels, codes, m):
    return decode(labels[(q @ bank.T).argmax(1)], codes, m)


def packed_read(q, packed, scales, signs, labels, codes, m):
    q = rotate(q, signs)
    best = q.new_full((len(q),), -torch.inf)
    rows = labels.new_zeros(len(q))
    for start in range(0, len(packed), CHUNK):
        block = slice(start, start + CHUNK)
        y = unpack(packed[block]).float().mul_(scales[block])
        y.div_(y.norm(dim=1, keepdim=True).clamp_min_(1e-12))
        score, offset = (q @ y.T).max(1)
        rows = torch.where(score > best, start + offset, rows)
        best = torch.maximum(best, score)
        del y
    return decode(labels[rows], codes, m)


def benchmark(read, queries):
    if not queries.is_cuda:
        return {}
    read(queries)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    repeats = 5
    start.record()
    for _ in range(repeats):
        read(queries)
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end) / repeats
    return dict(batch_size=len(queries), repeats=repeats, batch_ms=ms,
                amortized_ms_per_query=ms / len(queries),
                baseline_allocated_bytes=baseline,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                workspace_bytes=torch.cuda.max_memory_allocated() - baseline)


@torch.inference_mode()
def run(test):
    if test:
        torch.set_num_threads(2)
        pairs = torch.cartesian_prod(*[torch.arange(-8, 8, dtype=torch.int8)] * 2)
        assert torch.equal(unpack(pack(pairs)), pairs)
        keys = codes = torch.eye(base.D)[:base.N].clone()
        queries = keys[::4].repeat(2, 1)
        probe = F.normalize(torch.randn(8, base.D, generator=torch.Generator().manual_seed(1)))
        rotated = rotate(probe, torch.ones(base.D))
        torch.testing.assert_close(rotated @ rotated.T, probe @ probe.T)
    else:
        keys, queries, codes = base.encode()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    device = keys.device
    digits = torch.tensor([[int(c) for c in str(52000 + i * 379)] for i in range(base.N)], device=device)
    m = base.fit(codes, digits)
    bank, labels = base.fixture(keys)
    del keys
    dense_bytes = bank.nbytes + labels.nbytes + codes.nbytes + m.nbytes
    fixture_peak = None if test else torch.cuda.max_memory_allocated()
    dense = dense_read(queries, bank, labels, codes, m)
    dense_perf = benchmark(lambda q: dense_read(q, bank, labels, codes, m), queries)
    if not test:
        torch.cuda.reset_peak_memory_stats()
    signs = torch.randint(2, (bank.shape[1],), generator=torch.Generator().manual_seed(177003))
    signs = (signs * 2 - 1).to(device=device, dtype=torch.int8)
    packed, scales = compress(bank, signs)
    del bank
    conversion_peak = None
    if not test:
        torch.cuda.synchronize()
        conversion_peak = torch.cuda.max_memory_allocated()
        torch.cuda.empty_cache()

    def read(q):
        return packed_read(q, packed, scales, signs, labels, codes, m)

    actual = read(queries)
    batch_perf = benchmark(read, queries)
    single_perf = benchmark(read, queries[:1])
    tensors = dict(packed=packed, scales=scales, signs=signs, labels=labels, codes=codes, rls=m)
    sizes = {k: t.nbytes for k, t in tensors.items()}
    persistent = sum(sizes.values())
    targets = torch.arange(0, base.N, 4, device=device).repeat(2)
    results = {}
    for name, (ids, pred) in (("r002_fp32", dense), ("packed_int4", actual)):
        exact = (pred == digits[targets]).all(1)
        results[name] = dict(correct_keys=int((ids == targets).sum()), exact_values=int(exact.sum()),
                             exact_per_batch=[int(x.sum()) for x in exact.split(24)])
    passed = all(r["exact_values"] == 48 for r in results.values()) and persistent < 20_000_000
    if test:
        assert passed and packed.nbytes == base.ROWS * base.D // 2
    return dict(experiment="MB177_r003", scope="compression only",
                host="synthetic CPU repeated exact queries" if test else base.HOST,
                templates=[] if test else base.PROMPTS, rows=base.ROWS, bindings=base.N,
                results=results, same_label_count=int((actual[0] == dense[0]).sum()),
                chunk_rows=CHUNK, persistent_bytes=sizes, packed_total_bytes=persistent,
                dense_total_bytes=dense_bytes, offline_dense_and_packed_coexist=True,
                cuda_fixture_peak_bytes_excluding_encoder=fixture_peak,
                cuda_conversion_peak_bytes=conversion_peak,
                cuda_from_embeddings=dict(dense=dense_perf, packed=batch_perf, packed_single=single_perf),
                verdict="SELF_TEST_PASS" if test else ("KEEP_COMPRESSION" if passed else "KILL_COMPRESSION"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.self_test), indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n")
