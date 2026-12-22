#!/usr/bin/env python3
"""Frozen Qwen BF16 retrieval on a synthetic multilingual telemetry registry.

All values reside in an explicit int32 lookup table. Queries and registry
share identifiers only. Queries never receive indexed text or answer values.
The dense and packed indexes coexist for paired benchmarking. Byte totals
identify each standalone representation separately from joint CUDA peaks.
"""
import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import experiment_mb177_r002_matched_retrieval as base
import experiment_mb177_r003_packed_cosine as codec
import experiment_mb177_r004_fused_cosine as fused

LANG = {
    "en": ("What was the last reading at {} for sensor {}?", "Look up {} on station {} please."),
    "es": ("¿Qué valor registró la estación {} para {}?", "Dame la lectura de {} en la estación {}."),
    "fr": ("Quelle valeur la station {} a-t-elle relevée pour {} ?", "Je cherche la mesure de {} à la station {}."),
    "de": ("Was meldet Station {} für Sensor {}?", "Zeige den Wert von {} an Station {}."),
    "ja": ("観測所{}のセンサー{}の測定値は？", "{}の値を観測所{}で確認してください。"),
    "zh": ("请查询站点{}中传感器{}的读数。", "传感器{}在站点{}的最新数值是多少？"),
}
STATION = re.compile(r"ST-[0-9]{5}(?![0-9])")
SENSOR = re.compile(r"SN-[0-9]{5}(?![0-9])")


def fixture(seed, small=False):
    rng = random.Random(seed)
    a, b, per = (16, 8, 4) if small else (256, 64, 64)
    stations = [f"ST-{n:05}" for n in rng.sample(range(100000), a)]
    sensors = [f"SN-{n:05}" for n in rng.sample(range(100000), b)]
    keys = [(s, t) for s in stations for t in sensors]
    rng.shuffle(keys)
    vrng = random.Random(seed ^ 0xA812)
    values = [vrng.randrange(10**8) for _ in keys]
    records = [f"Monitoring registry | station {s} | sensor {t}" for s, t in keys]
    rows = iter(random.Random(seed ^ 0x42).sample(range(len(keys)), per * len(LANG)))
    examples = []
    for i in range(per):
        for lang, pair in LANG.items():
            row = next(rows)
            fields = keys[row][::-1] if i % 2 else keys[row]
            examples.append((pair[i % 2].format(*fields), row, lang, i % 2))
    assert len(set(keys)) == len(keys) and len({e[1] for e in examples}) == len(examples)
    assert not set(records).intersection(e[0] for e in examples)
    return keys, values, records, examples


def extract(text):
    a, b = STATION.findall(text), SENSOR.findall(text)
    return (a[0], b[0]) if len(a) == len(b) == 1 else None


def encoder():
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base.HOST)
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(base.HOST, torch_dtype=torch.bfloat16).eval()
    # Truncate after layer 16. Use the last block output before final RMSNorm.
    model.layers = model.layers[:16]
    model.norm = torch.nn.Identity()
    model.requires_grad_(False).cuda()

    def encode(texts):
        outputs = []
        for i in range(0, len(texts), 128):
            batch = tok(texts[i:i + 128], padding=True, return_tensors="pt").to("cuda")
            h = model(**batch, use_cache=False).last_hidden_state.float()
            mask = batch.attention_mask.unsqueeze(-1)
            outputs.append(F.normalize((h * mask).sum(1) / mask.sum(1)))
        return torch.cat(outputs)
    return encode


def packed_scores(q, packed, signs):
    rotated = codec.rotate(q, signs)
    x = torch.cat((rotated[:, ::2], rotated[:, 1::2]), dim=1).half()
    n, h = packed.shape
    if n % 64 or h % 64 or not packed.is_contiguous():
        raise ValueError("r004 kernel requires 64-row and 128-coordinate alignment")
    if not q.is_cuda:
        return rotated @ F.normalize(codec.unpack(packed).float()).T
    scores = q.new_empty(len(q), n)
    for i in range(0, len(q), 64):
        chunk = x[i:i+64]
        fused._score[(n // 64,)](chunk, packed, scores[i:i+64], len(chunk), n, h,
                                64, 64, 64, num_warps=4)
    return scores


def timing(fn, gpu, repeats=5):
    fn()
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        if gpu:
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    report = dict(median_ms=statistics.median(samples), samples_ms=samples)
    if gpu:
        report.update(peak_bytes=torch.cuda.max_memory_allocated(),
                      workspace_bytes=torch.cuda.max_memory_allocated() - baseline)
    return report


def summarize(indices, examples, values):
    hit = [r == e[1] for r, e in zip(indices, examples)]
    return dict(correct_rows=sum(hit), exact_values=sum(
        r >= 0 and values[r] == values[e[1]] for r, e in zip(indices, examples)),
        by_language={lang: sum(ok and e[2] == lang for ok, e in zip(hit, examples)) for lang in LANG},
        reversed_hits=sum(ok and e[3] for ok, e in zip(hit, examples)))


@torch.inference_mode()
def run(seed, test=False):
    keys, values, records, examples = fixture(seed, test)
    texts, targets = [e[0] for e in examples], [e[1] for e in examples]
    lookup = {k: i for i, k in enumerate(keys)}
    lexical = [lookup.get(extract(t), -1) for t in texts]
    assert lexical == targets
    if test:
        torch.set_num_threads(2)
        bank = F.normalize(torch.randn(len(keys), 128, generator=torch.Generator().manual_seed(seed)))
        # Synthetic vectors test mechanics only. The GPU path uses text alone.
        q = bank[targets].clone()
    else:
        encode = encoder()
        bank = encode(records)
        q = encode(texts)
    table = torch.tensor(values, dtype=torch.int32, device=bank.device)
    signs = torch.randint(2, (bank.size(1),), generator=torch.Generator().manual_seed(seed ^ 177003))
    signs = (signs * 2 - 1).to(device=bank.device, dtype=torch.int8)
    packed, scales = codec.compress(bank, signs)
    build_peak = None if test else torch.cuda.max_memory_allocated()

    def dense(x):
        return (x @ bank.T).argmax(1)

    def int4(x):
        return packed_scores(x, packed, signs).argmax(1)

    d, p = dense(q).tolist(), int4(q).tolist()
    if test:
        assert d == p == targets
        for size in (1, 7, 23):
            assert int4(q[:size]).tolist() == targets[:size]
    results = {name: summarize(ids, examples, values)
               for name, ids in (("lexical", lexical), ("dense", d), ("packed", p))}
    paired = dict(same_rows=sum(i == j for i, j in zip(d, p)),
                  lost=sum(i == t != j for i, j, t in zip(d, p, targets)),
                  gained=sum(j == t != i for i, j, t in zip(d, p, targets)))
    timings = {}
    if not test:
        for size in (1, 13, 64):
            batch, emb = texts[:size], q[:size]
            assert int4(emb).tolist() == p[:size]
            times = {"lexical_e2e": timing(lambda: [values[lookup[extract(t)]] for t in batch], False)}
            for name, method in (("dense", dense), ("packed", int4)):
                times[name + "_search"] = timing(lambda: table[method(emb)], True)
                times[name + "_e2e"] = timing(lambda: table[method(encode(batch))].tolist(), True)
            timings[size] = times
    lex_bytes = (sys.getsizeof(lookup) + sys.getsizeof(values)
                 + sum(sys.getsizeof(x) for x in set(s for k in keys for s in k))
                 + sum(sys.getsizeof(k) + sys.getsizeof(i) for k, i in lookup.items())
                 + sum(map(sys.getsizeof, values)))
    memory = dict(dense=bank.nbytes + table.nbytes, packed=packed.nbytes + signs.nbytes +
                  scales.nbytes + table.nbytes, value_table=table.nbytes,
                  lexical_python_estimate=lex_bytes, joint_build_peak=build_peak)
    gate = (results["packed"]["correct_rows"] >= 0.95 * len(texts)
            and paired["lost"] <= 0.01 * len(texts) and memory["packed"] < 20_000_000)
    return dict(experiment="MB177_r005", seed=seed, rows=len(keys), queries=len(texts),
                fixture_sha256=hashlib.sha256(json.dumps([keys, values, examples]).encode()).hexdigest(),
                host="synthetic CPU" if test else base.HOST, values_unique=len(set(values)),
                results=results, paired=paired, bytes=memory, timings=timings,
                timing_scope="warm synchronized wall batches, search includes table, e2e text to host value",
                verdict="CPU_MECHANICS_PASS" if test else ("PASS_RECALL_BUDGET" if gate else "FAIL_RECALL_BUDGET"))


def cli(main):
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--seed", type=int, default=177005)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(main(args.seed, args.self_test), indent=2)
    print(report)
    if args.out:
        args.out.write_text(report + "\n")


if __name__ == "__main__":
    cli(run)
