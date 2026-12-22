#!/usr/bin/env python3
"""MB178_r003. Blind routing and strict raw execution on the 48 archived SF tasks.

Qwen 3B uses P7 group-64 Q4 reconstruction in BF16 storage and the SF O1
mask. No packed host memory or cache-size claim. Only training examples
determine routes. Trigger names are removed before routing, then the predicted
domain supplies both compiler spec and DSL prefix. The oracle is diagnostic.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import re
import struct
import time
import zlib
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from experiment_mb178_r002_routing_only import DOMAINS, HOST, TAG

ROOT = Path(__file__).resolve().parent
NAMES = list(DOMAINS)
CART = dict(geo="soma-geo-v1-3d-14b-r4.soma_cart", game="soma-game-v1-ecs-14b-r4.soma_cart",
            ir="soma-ir-v1-bytecode-r2-14b-r4.soma_cart", dsp="soma-dsp-v1-audio-14b-r4.soma_cart")
P7 = "experiment_p7_1_rustc_cartridge_export.py"
P11 = "experiment_p11_1_cross_domain_polymath_fusion.py"
EXTRA = "experiment_sf60_r002_zero_prior_soma_ir_repair.py"
FUNCS = dict(geo="eval_soma_geo_vm", ir="run_soma_ir_vm", game="run_soma_game_vm verify_soma_game",
             dsp="render_soma_dsp verify_soma_dsp N_SMP SR")


def selected(filename, names):
    """Load named definitions from trusted sibling scripts without training imports."""
    path = ROOT / filename
    tree = ast.parse(path.read_text())
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in names:
            keep.append(node)
    env = dict(torch=torch, Path=Path, math=math, re=re, struct=struct, zlib=zlib, time=time,
               __name__=path.stem)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), env)
    if set(names) - env.keys():
        raise ValueError(f"Missing definitions in {filename}: {set(names) - env.keys()}")
    return env


def blind(t):
    return TAG.sub("soma_dsl", t)


def normalize(t):
    return re.sub(r"soma_dsl\s+\w+", "soma_dsl fn", blind(t)).casefold().strip()


def verify(d, env, item, code):
    if re.search(r"\b(?:nan|inf(?:inity)?)\b|\d[eE][+-]?\d", code, re.I):
        return False, "UNSUPPORTED_NUMERIC_LITERAL"
    try:
        if d == "geo":
            return env["eval_soma_geo_vm"](code, *item[-3:])
        if d == "ir":
            return env["run_soma_ir_vm"](code, *item[-2:])
        return env[f"verify_soma_{d}"](code, item[3], item[2])
    except (ValueError, KeyError, ArithmeticError, IndexError) as exc:
        return False, type(exc).__name__


def assets(device):
    p7 = selected(P7, "O1MaskWrapper quantize_asym_q4_g64 quantize_spine_asym_4bit_inplace".split())
    loader = selected(P11, ["PROJ_NAMES", "load_soma_cart"])["load_soma_cart"]
    carts, envs, train, tests, specs = {}, {}, [], [], {}
    paths = [P7, P11, EXTRA, *CART.values()]
    for d, (filename, prefix, spec) in DOMAINS.items():
        paths.append(filename)
        env = selected(filename, [spec, prefix + "_TRAIN", prefix + "_UNSEEN",
                                  "strip_fence", *FUNCS[d].split()])
        specs[d], envs[d] = env[spec], env
        rows = env[prefix + "_TRAIN"][:]
        if d == "ir":
            rows += selected(EXTRA, ["SOMAIR_TRAIN_EXTRA"])["SOMAIR_TRAIN_EXTRA"]
        assert len(rows) == 16 and len(env[prefix + "_UNSEEN"]) == 12
        for row in rows:
            assert verify(d, env, row, row[2])[0], (d, row[0])
            assert not verify(d, env, row, "invalid")[0]
            train.append((d, blind(row[1])))
        for row in env[prefix + "_UNSEEN"]:
            assert TAG.findall(row[1]) == [d]
            assert not verify(d, env, row, "")[0]
            tests.append((d, row))
        carts[d] = loader(str(ROOT / CART[d]), device)[0]
        assert carts[d] and all(a.shape[1] == b.shape[0] == 4 for a, b in carts[d].values())
    tr = {t for _, t in train}
    assert len({blind(r[1]) for _, r in tests} - tr) == 48
    normalized = {normalize(t) for t in tr}
    overlap = [r[0] for _, r in tests if normalize(r[1]) in normalized]
    meta = dict(archived_test_count=len(tests), training_count=len(train), prompt_overlap=0,
                same_after_name_removal=overlap, train_gold_vm_pass=len(train),
                hashes={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in paths})
    return p7, carts, envs, specs, train, tests, meta


def lexical(train, texts):
    def words(t):
        return set(re.findall("[a-z]+", t.lower())) - {"compile", "soma", "dsl"}
    bags = [(d, words(t)) for d, t in train]
    out = []
    for t in texts:
        w = words(t)
        out.append(max(bags, key=lambda pair: len(w & pair[1]) / max(1, len(w | pair[1])))[0])
    return out


def packet_routes(host, tok, train, texts, seed):
    def hidden(rows):
        chunks = []
        for start in range(0, len(rows), 8):
            x = tok(rows[start:start+8], padding=True, return_tensors="pt").to("cuda")
            assert x.input_ids.shape[1] <= 132  # O1 must preserve padding mask.
            h = host.model(**x, output_hidden_states=True, use_cache=False).hidden_states[4].float()
            mask = x.attention_mask.unsqueeze(-1)
            chunks.append((h * mask).sum(1) / mask.sum(1))
        return torch.cat(chunks)
    h = hidden([t for _, t in train])
    center = h.mean(0)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    proj = torch.linalg.qr(torch.randn(h.shape[1], 16, device="cuda", generator=gen)).Q

    def wire(x):
        packet = (127 * F.normalize((x - center) @ proj)).round().clamp(-127, 127).to(torch.int8)
        assert packet.nbytes == 16 * len(x)
        return F.normalize(packet.float())

    prototypes = F.normalize(wire(h).reshape(4, 16, 16).mean(1))
    return [NAMES[i] for i in (wire(hidden(texts)) @ prototypes.T).argmax(1).tolist()]


def dispatch(routes):
    # Deduplicate equal requests across controls before generating any outputs.
    plan = defaultdict(set)
    for choices in routes.values():
        for i, choice in enumerate(choices):
            for enabled in (False, True):
                plan[choice, enabled].add(i)
    return plan


def generate(host, tok, specs, texts, routes, carts, p7):
    plan = dispatch(routes)
    keys = sorted(set().union(*(c.keys() for c in carts.values())))
    params = {(l, pn): getattr(host.model.layers[l].layer.self_attn, pn).weight for l, pn in keys}
    pristine = {k: p.clone() for k, p in params.items()}

    def restore():
        for k, p in params.items():
            p.copy_(pristine[k])

    outputs = {}
    try:
        for (choice, enabled), ids in sorted(plan.items()):
            restore()
            if enabled:
                for k, (a, b) in carts[choice].items():
                    params[k].copy_(p7["quantize_asym_q4_g64"](pristine[k].float() + a @ b, 64))
            groups = defaultdict(list)
            for i in sorted(ids):
                content = texts[i].replace("soma_dsl", "soma_" + choice)
                chat = tok.apply_chat_template([dict(role="system", content=specs[choice]),
                                                dict(role="user", content=content)],
                                               tokenize=False, add_generation_prompt=True)
                tokens = tok(chat, add_special_tokens=False).input_ids
                groups[len(tokens)].append((i, tokens))
            # Equal lengths avoid P7 overwriting padding masks in long batches.
            for length, group in groups.items():
                for start in range(0, len(group), 8):
                    chunk = group[start:start+8]
                    x = torch.tensor([tokens for _, tokens in chunk], device="cuda")
                    result = host.generate(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False,
                                           max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
                    decoded = tok.batch_decode(result[:, length:], skip_special_tokens=True)
                    for (i, _), code in zip(chunk, decoded):
                        outputs[i, choice, enabled] = code.strip()
            print(f"generated {choice} cart={enabled} count={len(ids)} total={len(outputs)}", flush=True)
    finally:
        restore()
    assert all(torch.equal(params[k], w) for k, w in pristine.items())
    return outputs


def score(tests, envs, routes, outputs, overlaps):
    summary = {}
    for name, choices in routes.items():
        by_d = {d: dict(route=0, base=0, cart=0) for d in NAMES}
        gained = lost = 0
        clean = dict(n=0, route=0, base=0, cart=0)
        for i, ((d, row), choice) in enumerate(zip(tests, choices)):
            by_d[d]["route"] += int(choice == d)
            a, b = [verify(d, envs[d], row, outputs[i, choice, enabled])[0] for enabled in (False, True)]
            by_d[d]["base"] += int(a)
            by_d[d]["cart"] += int(b)
            if row[0] not in overlaps:
                clean["n"] += 1
                clean["route"] += int(choice == d)
                clean["base"] += int(a)
                clean["cart"] += int(b)
            gained += int(b and not a)
            lost += int(a and not b)
        totals = {k: sum(v[k] for v in by_d.values()) for k in ("route", "base", "cart")}
        summary[name] = dict(**totals, by_domain=by_d, gained=gained, lost=lost, excluding_name_duplicates=clean)
    return summary


@torch.inference_mode()
def run(seed, test):
    start = time.perf_counter()
    p7, carts, envs, specs, train, tests, meta = assets("cpu" if test else "cuda")
    random.Random(seed).shuffle(tests)
    texts = [blind(r[1]) for _, r in tests]
    assert not any(TAG.search(t) for t in texts)
    oracle = [d for d, _ in tests]
    choices = lexical(train, texts)
    report = dict(experiment="MB178_r003", seed=seed, provenance=meta, raw_tag_hits=48,
                  blind_lexical_hits=sum(a == b for a, b in zip(choices, oracle)))
    if test:
        mock = [NAMES[(NAMES.index(d)+1) % 4] for d in oracle]
        plan = dispatch(dict(oracle=oracle, wrong=mock))
        assert sum(map(len, plan.values())) == 192 and len(plan) == 8
        fake = {(i, d, on): "" for (d, on), ids in plan.items() for i in ids}
        check = score(tests, envs, dict(oracle=oracle, wrong=mock), fake, meta["same_after_name_removal"])
        assert check["wrong"]["route"] == check["oracle"]["cart"] == 0
        assert check["oracle"]["route"] == 48
        x = torch.randn(8, 64, generator=torch.Generator().manual_seed(seed))
        w = p7["quantize_asym_q4_g64"](x, 64)
        assert all(len(torch.unique(row)) <= 16 for row in w)
        return dict(report, verdict="CPU_MECHANICS_PASS")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HOST)
    tok.padding_side = "right"
    host = AutoModelForCausalLM.from_pretrained(HOST, torch_dtype=torch.bfloat16).cuda().eval()
    host.requires_grad_(False)
    count = p7["quantize_spine_asym_4bit_inplace"](host, 64)
    assert count > 0
    layers = host.model.layers
    full = {0, 4, 8, 12, 16, 20, 24, 28, len(layers)-1}
    for i, layer in enumerate(layers):
        wrapper = p7["O1MaskWrapper"](layer, sink=4, win=128, enabled=i not in full)
        if hasattr(layer, "attention_type"):
            wrapper.attention_type = layer.attention_type
        layers[i] = wrapper
    packet = packet_routes(host, tok, train, texts, seed)
    routes = dict(lexical=choices, centered_packet=packet, oracle=oracle)
    print("Routes frozen. Beginning generation.", flush=True)
    outputs = generate(host, tok, specs, texts, routes, carts, p7)
    summary = score(tests, envs, routes, outputs, meta["same_after_name_removal"])
    details = []
    for (i, choice, enabled), code in sorted(outputs.items()):
        d, row = tests[i]
        ok, reason = verify(d, envs[d], row, code)
        details.append(dict(index=i, task=row[0], truth=d, selected=choice, cart=enabled,
                            ok=ok, reason=reason, code=code))
    arm = summary["centered_packet"]
    passed = arm["route"] >= 46 and arm["cart"] >= 43 and arm["cart"] > arm["base"]
    return dict(report, host=HOST, q4_reconstructed_bf16_matrices=count, full_layers=sorted(full),
                mask="P7 sink4 win128 recomputed, no cache", summary=summary, routes=routes,
                seconds=time.perf_counter()-start, gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                verdict="PASS_BLIND_PACKET" if passed else "FAIL_BLIND_PACKET", details=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--seed", type=int, default=178003)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run(args.seed, args.self_test)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))
