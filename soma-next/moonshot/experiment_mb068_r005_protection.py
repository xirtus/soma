"""MB-068_r005. Equal bytes for placement ablations; packed projection weights only.

The 2b codec uses Wave 12's dual-coset 8-value selector, not Viterbi TCQ.
Every arm uses the same calibrated column scaling and Q4 attention. The
receiver reconstructs BF16 weights before inference. Projection streams
include shape/rate headers, FP16 channel and group parameters, selectors,
packed indices and shared tables in fixed layer/projection order. Excludes
embeddings, output head, norms, biases, tokenizer, KV and runtime buffers.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import random
import struct
import time

import torch
from torch.nn.functional import linear, silu
import experiment_mb060_r003_budget as codec
import experiment_mb068_r004_sidecar as prior

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("down_proj", "gate_proj", "up_proj")
MODES = list(itertools.product((2, 3, 4), repeat=3))
BOOKS = [[-1.32, -.41, .41, 1.32], [-2.28, -.74, .74, 2.28], codec.LEVELS[3]]
META = struct.Struct("<IIB")
FRESH = {
    "rust_fresh": {
        "prefix": "pub fn common_prefix(a: &[u8], b: &[u8]) -> usize {\n    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()\n}\n",
        "histogram": "pub fn histogram(data: &[u8]) -> [usize; 256] {\n    let mut bins = [0usize; 256];\n    for &value in data {\n        bins[value as usize] += 1;\n    }\n    bins\n}\n",
        "interval": "pub fn overlap(a: (i32, i32), b: (i32, i32)) -> Option<(i32, i32)> {\n    let start = a.0.max(b.0);\n    let end = a.1.min(b.1);\n    if start < end { Some((start, end)) } else { None }\n}\n",
    },
    "prose_fresh": {
        "bees": "Each morning the beekeeper looks for signs of activity near the hive entrance. On a cool day the first workers may wait until the sun reaches the landing board. By noon, bees carrying pollen return so frequently that it is difficult to count them.",
        "book": "The book had a torn page near the middle and a pencil mark on the inside cover. The seller wrapped it carefully in brown paper. On the way home, I stopped at the bakery for a loaf of bread and a cup of coffee.",
        "telescope": "A small telescope stood beside the open window. When the room was warmer than the night air, the image of the moon seemed to ripple. Moving the instrument outside and letting it cool made the edge of each crater appear much sharper.",
    },
}
EXTRAS = ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 12), (44, 6))


def index(x, levels):
    return torch.bucketize(x, (levels[:-1] + levels[1:]) / 2, out_int32=True)


def encode(weight, scale, bits, H, tables):
    x = weight.float() * scale.float()
    parts = [META.pack(*weight.shape, bits), codec.raw(scale)]
    if bits == 4:
        g = x.reshape(-1, 64)
        lo, hi = torch.aminmax(g, dim=1, keepdim=True)
        mid, radius = (hi + lo) / 2, (hi - lo) / 2
        loss = torch.full_like(lo, float("inf"))
        best = torch.zeros_like(lo)
        for shrink in (1., .96, .92):
            low = (mid - radius * shrink).half().float()
            step = (2 * radius * shrink / 15).clamp_min(2**-24).half().float()
            q = ((g - low) / step).round().clamp_(0, 15)
            err = (q * step + low - g).square().sum(1, keepdim=True)
            best = torch.where(err < loss, shrink, best)
            loss = torch.minimum(loss, err)
        low = (mid - radius * best).half()
        step = (2 * radius * best / 15).clamp_min(2**-24).half()
        idx = ((g - low.float()) / step.float()).round().clamp_(0, 15)
        parts.extend([codec.raw(low), codec.raw(step)])
    else:
        group = 128 if bits == 2 else 64
        g = (x.view(-1, 64) @ H).view(-1, group)
        rms = g.square().mean(1, keepdim=True).sqrt().clamp_min(2**-24).half()
        parts.append(codec.raw(rms))
        z = g / rms.float()
        if bits == 2:
            z = z.view(-1, 8)
            i, j = index(z, tables[0]), index(z, tables[1])
            e0 = (tables[0][i] - z).square().sum(1)
            e1 = (tables[1][j] - z).square().sum(1)
            selector = e1 < e0
            idx = torch.where(selector[:, None], j, i)
            parts.append(codec.pack(selector, 1))
        else:
            idx = index(z, tables[2])
    parts.append(codec.pack(idx, bits))
    return b"".join(parts)


def decode(packet, H, tables):
    rows, cols, bits = META.unpack_from(packet)
    n = rows * cols
    offset = META.size

    def take(length):
        nonlocal offset
        offset += length
        return memoryview(packet)[offset-length:offset]

    def half(length):
        return torch.frombuffer(bytearray(take(2 * length)), dtype=torch.float16).to(H.device).float()

    scale = half(cols)
    if bits == 4:
        low, step = half(n // 64), half(n // 64)
    else:
        rms = half(n // (128 if bits == 2 else 64))
        if bits == 2:
            choice = codec.unpack(take(n // 64), 1, H.device).view(-1, 1)
    codes = codec.unpack(take(n * bits // 8), bits, H.device)
    if offset != len(packet):
        raise ValueError("Bad packed matrix length")
    if bits == 4:
        x = low[:, None] + codes.view(-1, 64).float() * step[:, None]
    else:
        if bits == 2:
            lookup = torch.stack(tables[:2])
            z = lookup[choice, codes.view(-1, 8)].reshape(-1, 128)
        else:
            z = tables[2][codes.view(-1, 64)]
        x = (z * rms[:, None]).view(-1, 64) @ H.T
    return (x.view(rows, cols) / scale).bfloat16()


def optimize(errors, max3, max4):
    # Exact dynamic program over all 27 local precision triples per layer.
    states = {(0, 0): (0., ())}
    for local in errors:
        nxt = {}
        for (a, b), (cost, plan) in states.items():
            for mode, loss in zip(MODES, local):
                key = (a + mode.count(3), b + mode.count(4))
                if key[0] <= max3 and key[1] <= max4 and cost + loss < nxt.get(key, (math.inf,))[0]:
                    nxt[key] = (cost + loss, plan + (mode,))
        states = nxt
    return states


def layouts(errors, seed, budgets):
    count = len(errors)
    states = optimize(errors, max(a for a, _ in budgets), max(b for _, b in budgets))
    edge = sorted(range(count), key=lambda i: min(i, count - i - 1))
    shuffled = list(range(count))
    random.Random(seed).shuffle(shuffled)
    for n3, n4 in budgets:
        opt = states[n3, n4][1]
        if n3 + n4 == 0:
            yield "base", opt
            continue
        for label, order in (("edge", edge), ("shuffle", shuffled)):
            # Same counts by projection type. Q4 fills whole layers first,
            # Q3 prioritizes down projections in the remaining layers.
            flat = [(i, j) for i in order for j in range(3)]
            high = set(flat[:n4])
            mid = [(i, j) for j in range(3) for i in order if (i, j) not in high][:n3]
            yield label, tuple(tuple(4 if (i, j) in high else 3 if (i, j) in mid else 2
                                     for j in range(3)) for i in range(count))
        yield "calibrated", opt


def score(model, tok):
    metrics = prior.score(model, tok)
    for name, corpus in FRESH.items():
        rows = {}
        for key, text in corpus.items():
            ids = tok(text, return_tensors="pt").input_ids.to(model.device)
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss.item()
            rows[key] = dict(tokens=ids.numel() - 1, nll=loss)
        tokens = sum(x["tokens"] for x in rows.values())
        metrics[name] = dict(slices=rows, tokens=tokens,
                             token_nll=sum(x["tokens"] * x["nll"] for x in rows.values()) / tokens,
                             macro_ppl=math.exp(sum(x["nll"] for x in rows.values()) / len(rows)))
    return metrics


def calibrate(model, tok):
    # Save only MLP inputs per layer and per-column absolute sums.
    moments, captured, hooks = {}, {}, []

    def hook(i, key):
        def save(module, inputs):
            x = inputs[0].detach().view(-1, inputs[0].shape[-1])
            moments[i, key] = moments.get((i, key), 0) + x.float().abs().sum(0)
            if key == "gate_proj":
                captured.setdefault(i, []).append(x.clone())
        return save

    try:
        for i, layer in enumerate(model.model.layers):
            for key in ATTN + MLP:
                module = getattr(layer.self_attn if key in ATTN else layer.mlp, key)
                hooks.append(module.register_forward_pre_hook(hook(i, key)))
        for text in codec.CAL:
            model(input_ids=tok(text, return_tensors="pt").input_ids.to(model.device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return moments, {i: torch.cat(xs) for i, xs in captured.items()}


def local_errors(x, weights, reference):
    products = {(g, u): silu(linear(x, weights[1, g])) * linear(x, weights[2, u])
                for g, u in itertools.product((2, 3, 4), repeat=2)}
    energy = reference.float().square().sum().clamp_min(1e-12)
    errors = [(linear(products[g, u], weights[0, d]).float() - reference.float()).square().sum() / energy
              for d, g, u in MODES]
    return torch.stack(errors).tolist()


def bank(model, moments, inputs):
    H = prior.w12.build_hadamard(64, model.device)
    header = codec.frame(dict(codec="MB068-r005", books=BOOKS, layers=len(model.model.layers),
                              order=ATTN + MLP))
    tables = [torch.tensor(b, device=model.device) for b in codec.unframe(header)[0]["books"]]
    fixed, params = len(header), 0
    weights, sizes, errors = [], [], []
    for i, layer in enumerate(model.model.layers):
        choices, costs = {}, {}
        reference = layer.mlp(inputs[i])
        for key in ATTN + MLP:
            w = getattr(layer.self_attn if key in ATTN else layer.mlp, key).weight
            params += w.numel()
            s = moments[i, key].clamp_min(1e-8).pow(.65 if key in ATTN else .45)
            scale = (s / s.mean()).clamp(.25, 4).half()
            for bits in ((4,) if key in ATTN else (2, 3, 4)):
                packet = encode(w, scale, bits, H, tables)
                q = decode(packet, H, tables)
                if key in ATTN:
                    fixed += len(packet)
                    w.copy_(q)
                else:
                    j = MLP.index(key)
                    choices[j, bits], costs[j, bits] = q, len(packet)
        errors.append(local_errors(inputs[i], choices, reference))
        weights.append(choices)
        sizes.append(costs)
    return weights, sizes, errors, fixed, params


def stream_size(plan, sizes, fixed):
    return fixed + sum(sizes[i][j, b] for i, mode in enumerate(plan) for j, b in enumerate(mode))


@torch.inference_mode()
def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(prior.w22.HOST_3B)
    model = AutoModelForCausalLM.from_pretrained(
        prior.w22.HOST_3B, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True).eval()
    report = dict(experiment="MB-068_r005", seed=args.seed, scope=__doc__, model=prior.w22.HOST_3B,
                  gpu=torch.cuda.get_device_name(), calibration=codec.CAL, fresh=FRESH,
                  mlp_order=MLP, results={}, bf16=score(model, tok), complete=False)
    prior.checkpoint(args.out, report)
    weights, sizes, errors, fixed, params = bank(model, *calibrate(model, tok))
    report.update(fixed_bytes=fixed, projection_params=params, modes=MODES, block_errors=errors,
                  mlp_packet_bytes=[{f"{MLP[j]}_{b}": n for (j, b), n in table.items()} for table in sizes])
    seen = {}
    plans = [("q4", ((4, 4, 4),) * len(weights)), *layouts(errors, args.seed, EXTRAS)]
    for tag, plan in plans:
        n3 = sum(mode.count(3) for mode in plan)
        n4 = sum(mode.count(4) for mode in plan)
        key = f"{tag}_q3x{n3}_q4x{n4}"
        size = stream_size(plan, sizes, fixed)
        if size != seen.setdefault((n3, n4), size):
            raise AssertionError("Mismatched placement budget")
        bpp = 8 * size / params
        if tag != "q4" and bpp > 3.0:
            raise ValueError("Projection cap exceeded")
        for i, mode in enumerate(plan):
            for j, b in enumerate(mode):
                getattr(model.model.layers[i].mlp, MLP[j]).weight.copy_(weights[i][j, b])
        metrics = score(model, tok)
        rust = metrics["rust"]["macro_ppl"]
        data = dict(policy=tag, n3=n3, n4=n4, plan=plan, projection_bytes=size, projection_bpp=bpp,
                    local_error=sum(errors[i][MODES.index(m)] for i, m in enumerate(plan)),
                    metrics=metrics, passes_original_rust_gate=rust <= 2.35 and bpp <= 3.05)
        if tag == "q4":
            baseline = metrics
        data["delta_token_nll_vs_q4"] = {k: v["token_nll"] - baseline[k]["token_nll"]
                                         for k, v in metrics.items()}
        report["results"][key] = data
        report["elapsed_s"] = time.perf_counter() - start
        report["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 2**30
        prior.checkpoint(args.out, report)
        print(key, f"{bpp:.5f} bpp", {k: round(v["macro_ppl"], 4) for k, v in metrics.items()}, flush=True)
    passing = [(v["projection_bytes"], k) for k, v in report["results"].items()
               if v["passes_original_rust_gate"]]
    report["smallest_tested_rust_pass"] = min(passing)[1] if passing else None
    report["complete"] = True
    prior.checkpoint(args.out, report)


def smoke(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    H = prior.w12.build_hadamard(64, torch.device("cpu"))
    tables = [torch.tensor(b) for b in BOOKS]
    weights = {}
    costs = {}
    for j, shape in enumerate(((128, 256), (256, 128), (256, 128))):
        w = torch.randn(shape).bfloat16()
        scale = torch.ones(shape[1]).half()
        for b, rate in ((2, 2.25), (3, 3.25), (4, 4.5)):
            packet = encode(w, scale, b, H, tables)
            assert len(packet) == META.size + scale.numel()*2 + w.numel()*rate/8
            q = decode(packet, H, tables)
            if b == 2:
                target = prior.w12.quantize_tcq8_dual_coset_2p25b(w, H)
                torch.testing.assert_close(q, target, rtol=0, atol=0)
            assert (q.float() - w.float()).norm() / w.float().norm() < {2:.37, 3:.22, 4:.14}[b]
            weights[j, b], costs[j, b] = q, len(packet)
    err = local_errors(torch.randn(8, 128).bfloat16(), weights, torch.randn(8, 128).bfloat16())
    assert len(err) == 27 and all(math.isfinite(x) for x in err)
    rng = random.Random(seed)
    errors = [[rng.random() for _ in MODES] for _ in range(36)]
    seen = {}
    for label, plan in layouts(errors, seed, EXTRAS):
        size = stream_size(plan, [costs]*36, 100)
        key = tuple(sum(m.count(b) for m in plan) for b in (3, 4))
        assert size == seen.setdefault(key, size)
    assert set(seen) == set(EXTRAS)
    tiny = optimize(errors[:2], 1, 2)[1, 2][0]
    brute = min(errors[0][a] + errors[1][b] for a, first in enumerate(MODES)
                for b, second in enumerate(MODES)
                if (first + second).count(3) == 1 and (first + second).count(4) == 2)
    assert tiny == brute
    texts = codec.CAL + list(prior.PROSE.values()) + list(prior.w22.eval_gate.HELD_OUT_DOMAINS.values())
    texts += [v for corpus in FRESH.values() for v in corpus.values()]
    assert len(set(texts)) == len(texts)
    print("CPU PASS exact Wave12 dual-coset parity, Q2/3/4 packets, equal bytes, DP optimum, disjoint slices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=6805)
    parser.add_argument("--out", type=Path, default=Path("/tmp/mb068_r005_results.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke(args.seed)
    else:
        run(args)
