#!/usr/bin/env python3
"""MB178_r004. Fixed 48-program compositional challenge, blind 3 x 2 controls.

Authored after inspecting the SF training and legacy evaluation sets. Repeating
with another seed changes names and ordering, not the 48 underlying programs.
These are synthetic tasks. VM equivalence on a finite set of observations
cannot prove general semantic equivalence or global pretraining disjointness.
"""
import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
import experiment_mb178_r003_blind_e2e as prev

PACKET_SEED = 178003

# Independent expected volume and center under the original SF61 conventions.
GEO = [
    ("Carve a sphere of radius 1 out of a 5 by 4 by 3 box. Shift the result by (2,-1,3).",
     "BOX(5,4,3) SPHERE(1) SUB(n0,n1) MOVE(n2,2,-1,3)", 60-4*math.pi/3, (2,-1,3)),
    ("Start with a sphere of radius 3, remove a 2 by 2 by 1 box, then double all lengths.",
     "SPHERE(3) BOX(2,2,1) SUB(n0,n1) SCALE(n2,2)", (36*math.pi-4)*8, (0,0,0)),
    ("Join a radius 2, height 3 cylinder to a unit sphere and place the whole assembly at (0,4,1).",
     "CYL(2,3) SPHERE(1) UNION(n0,n1) MOVE(n2,0,4,1)", 40*math.pi/3, (0,4,1)),
    ("Combine a sphere of radius 2 with a cylinder of radius 1 and height 4. Shrink the union by a factor of 0.5.",
     "SPHERE(2) CYL(1,4) UNION(n0,n1) SCALE(n2,0.5)", 11*math.pi/6, (0,0,0)),
    ("Take a cylinder with radius 4 and height 5, subtract a centered 2 by 3 by 4 block and shift by (-2,1,0).",
     "CYL(4,5) BOX(2,3,4) SUB(n0,n1) MOVE(n2,-2,1,0)", 80*math.pi-24, (-2,1,0)),
    ("Form a hollow sphere with outer radius 4 and inner radius 2. Move it to (5,0,-3).",
     "SPHERE(4) SPHERE(2) SUB(n0,n1) MOVE(n2,5,0,-3)", 224*math.pi/3, (5,0,-3)),
    ("Join cylinders of height 3 with radii 1 and 2. Put the second at (6,0,2), leaving the first at the origin.",
     "CYL(1,3) CYL(2,3) MOVE(n1,6,0,2) UNION(n0,n2)", 15*math.pi, (3,0,1)),
    ("Build a 2 by 3 by 4 block at (1,2,3) and attach a sphere of radius 2 at the origin.",
     "BOX(2,3,4) MOVE(n0,1,2,3) SPHERE(2) UNION(n1,n2)", 24+32*math.pi/3, (0.5,1,1.5)),
    ("Place a radius 1 sphere at (-4,2,6) and unite it with a 2 by 2 by 3 box at the origin.",
     "SPHERE(1) MOVE(n0,-4,2,6) BOX(2,2,3) UNION(n1,n2)", 12+4*math.pi/3, (-2,1,3)),
    ("Cut a spherical cavity of radius 1 from a cylinder of radius 3 and height 5, then triple the remaining solid's dimensions.",
     "CYL(3,5) SPHERE(1) SUB(n0,n1) SCALE(n2,3)", 1179*math.pi, (0,0,0)),
    ("Join boxes measuring 2 by 1 by 3 and 4 by 2 by 2. Scale the complete shape by 1.5.",
     "BOX(2,1,3) BOX(4,2,2) UNION(n0,n1) SCALE(n2,1.5)", 74.25, (0,0,0)),
    ("Take a sphere of radius 4, cut out a cylinder of radius 1 and height 6 and move the result to (2,3,4).",
     "SPHERE(4) CYL(1,6) SUB(n0,n1) MOVE(n2,2,3,4)", 238*math.pi/3, (2,3,4)),
]

DSP = [
    ("Play a 375 Hz sine wave with 0.2 added to each sample and then halve the amplitude.",
     "SINE(375) BIAS(b0,0.2) GAIN(b1,0.5)"),
    ("Take a 190 Hz sawtooth, attenuate to 40 percent and add a DC offset of -0.1.",
     "SAW(190) GAIN(b0,0.4) BIAS(b1,-0.1)"),
    ("Limit a 520 Hz sine symmetrically to 0.35, then amplify the result by 2.",
     "SINE(520) CLIP(b0,0.35) GAIN(b1,2)"),
    ("Add 0.3 to a 160 Hz sawtooth before limiting the signal to plus or minus 0.6.",
     "SAW(160) BIAS(b0,0.3) CLIP(b1,0.6)"),
    ("Average a 275 Hz sine and a 430 Hz sawtooth. Clip the blend at magnitude 0.25.",
     "SINE(275) SAW(430) MIX(b0,b1) CLIP(b2,0.25)"),
    ("Multiply 340 Hz and 710 Hz sine waves sample by sample and halve the resulting signal.",
     "SINE(340) SINE(710) RING(b0,b1) GAIN(b2,0.5)"),
    ("Use a ring modulator with sawtooth oscillators at 320 and 415 Hz. Add 0.12 to its output.",
     "SAW(320) SAW(415) RING(b0,b1) BIAS(b2,0.12)"),
    ("Blend equal parts 440 Hz sine and constant level 0.15. Play their average.",
     "SINE(440) CONST(0.15) MIX(b0,b1)"),
    ("Average a 135 Hz sawtooth and a 610 Hz sinusoid. Lower that waveform by 0.25.",
     "SAW(135) SINE(610) MIX(b0,b1) BIAS(b2,-0.25)"),
    ("Generate a 245 Hz sawtooth, clip it to magnitude 0.45 and then add 0.2.",
     "SAW(245) CLIP(b0,0.45) BIAS(b1,0.2)"),
    ("Ring-modulate a 290 Hz sine with a 105 Hz sawtooth and limit the product to magnitude 0.32.",
     "SINE(290) SAW(105) RING(b0,b1) CLIP(b2,0.32)"),
    ("First reduce a 725 Hz sine to one quarter amplitude. Average it with an unmodified 360 Hz sine.",
     "SINE(725) GAIN(b0,0.25) SINE(360) MIX(b1,b2)"),
]

# The compact register programs and independent Python functions use x=in0, y=in1.
IR = [
    ("Square the difference between in0 and in1.", "SUB r2 r0 r1;MUL r3 r2 r2", lambda x,y:(x-y)**2),
    ("Give me the absolute value of the sum of in0 and in1.", "ADD r2 r0 r1;ABS r3 r2", lambda x,y:abs(x+y)),
    ("Return the product of in0 and in1 minus 3.", "MUL r2 r0 r1;ADDK r3 r2 -3", lambda x,y:x*y-3),
    ("Compute twice the sum of in0 and in1.", "ADD r2 r0 r1;MULK r3 r2 2", lambda x,y:2*(x+y)),
    ("Use the larger of 0 and the difference in0 minus in1.", "SUB r2 r0 r1;MAXK r3 r2 0", lambda x,y:max(0,x-y)),
    ("Calculate the negative of the product of in0 and in1.", "MUL r2 r0 r1;NEG r3 r2", lambda x,y:-x*y),
    ("Add the square of in0 to in1.", "MUL r2 r0 r0;ADD r3 r2 r1", lambda x,y:x*x+y),
    ("Subtract the magnitude of in1 from in0.", "ABS r2 r1;SUB r3 r0 r2", lambda x,y:x-abs(y)),
    ("Multiply in1 by the absolute value of in0.", "ABS r2 r0;MUL r3 r2 r1", lambda x,y:abs(x)*y),
    ("Return in1 minus three times in0.", "MULK r2 r0 3;SUB r3 r1 r2", lambda x,y:y-3*x),
    ("Limit the sum of in0 and in1 to an upper bound of 4.", "ADD r2 r0 r1;MINK r3 r2 4", lambda x,y:min(x+y,4)),
    ("Compute the difference of squares, in0 squared minus in1 squared.",
     "MUL r2 r0 r0;MUL r3 r1 r1;SUB r4 r2 r3", lambda x,y:x*x-y*y),
]

GAME = [
    ("Advance 1 second, then accelerate by (2,-3) for a single 0.5 second step.",
     "TICK 1; ACCEL e0 (2,-3); TICK 0.5"),
    ("Run for 0.5 seconds with acceleration (0,4), then set acceleration to (-1,0) and advance 2 seconds.",
     "ACCEL e0 (0,4); TICK 0.5; ACCEL e0 (-1,0); TICK 2"),
    ("Lose 100 health points, recover 8 and advance by 0.25 seconds.",
     "DMG e0 100; HEAL e0 8; TICK 0.25"),
    ("Regain 6 health, advance one second and then lose 4 health.",
     "HEAL e0 6; TICK 1; DMG e0 4"),
    ("Move for 2 seconds, lose 90 health and then recover 15 points.",
     "TICK 2; DMG e0 90; HEAL e0 15"),
    ("Take 12 damage, accelerate by (3,1) and take a 2 second step.",
     "DMG e0 12; ACCEL e0 (3,1); TICK 2"),
    ("Accelerate by (-3,2) for two successive steps of 0.5 and 1 seconds, then recover 9 health.",
     "ACCEL e0 (-3,2); TICK 0.5; TICK 1; HEAL e0 9"),
    ("Advance 1 second, gain 7 health points, then advance another 0.75 seconds.",
     "TICK 1; HEAL e0 7; TICK 0.75"),
    ("Lose 80 health, advance half a second, then recover 11 health points.",
     "DMG e0 80; TICK 0.5; HEAL e0 11"),
    ("Restore 5 health before accelerating by (2,3) for a single step of 1.5 seconds.",
     "HEAL e0 5; ACCEL e0 (2,3); TICK 1.5"),
    ("Set acceleration to (0,-2), step 1 second, lose 13 health and step 2 more seconds.",
     "ACCEL e0 (0,-2); TICK 1; DMG e0 13; TICK 2"),
    ("After 2 seconds at constant velocity, use acceleration (1,1) for a 0.5 second step and restore 3 health.",
     "TICK 2; ACCEL e0 (1,1); TICK 0.5; HEAL e0 3"),
]


def build(seed):
    rng = random.Random(seed)
    codes = iter(rng.sample(range(10000, 100000), 48))
    tasks = []
    intros = ("Write a program called `{}`.", "Use `{}` as the program name.",
              "Name the result `{}`.", "I need a routine named `{}`.")
    for d, cases in (("geo", GEO), ("ir", IR), ("dsp", DSP), ("game", GAME)):
        for i, (request, ops, *expected) in enumerate(cases):
            name = f"unit_{next(codes)}"
            if d in ("geo", "dsp"):
                prefix, var, end = ("NODE", "n", "OUT") if d == "geo" else ("BUS", "b", "PLAY")
                parts = ops.split()
                lines = [f"{prefix} {var}{j} = {expr};" for j, expr in enumerate(parts)]
                lines.append(f"{end} {var}{len(parts)-1};")
                bad = f"{end} {var}0;"
            elif d == "ir":
                parts = ops.split(";")
                lines = ["LD r0 in0", "LD r1 in1", *parts, f"RET r{len(parts)+1}"]
                bad = "RET r0"
                fn = expected[0]
                expected = [name, [(dict(in0=x, in1=y), fn(x,y))
                                   for x in (-4.5, 0, 1, 5) for y in (-3, 0.25, 6)]]
            else:
                pos, vel, hp = (i-3, 1-i), (1+i%3, -2), 25+i
                request = (f"Start e0 at {pos} with velocity {vel} and {hp} health points. "
                           + request + " Report e0's final state.")
                lines = [f"SPAWN e0 AT {pos} VEL {vel} HP {hp};",
                         *[op+";" for op in ops.split("; ")], "QUERY e0;"]
                bad = "HEAL e0 99; QUERY e0;"
            head = f"soma_{d} {name} {{\n  "
            gold = head + "\n  ".join(lines) + "\n}"
            corrupt = head + "\n  ".join(lines[:-1] + [bad]) + "\n}"
            prompt = intros[i % len(intros)].format(name) + " " + request
            suffix = [name] + expected if d == "geo" else expected if d == "ir" else [name]
            row = (name, prompt, gold, *suffix)
            tasks.append((d, row, corrupt))
    rng.shuffle(tasks)
    return tasks


def signature(code):
    return tuple(re.findall(r"\b[A-Z]{2,}\b", code))


def audit(tasks, envs, train, archived):
    historical = [t for _, t in train] + [prev.blind(r[1]) for _, r in archived]
    names = {re.search(r"soma_dsl (\w+)", t)[1] for t in historical}
    assert len(names) == len(historical)
    golds = [r[2] for d, (_, prefix, _) in prev.DOMAINS.items() for r in envs[d][prefix+"_TRAIN"]]
    golds += [r[2] for r in prev.selected(prev.EXTRA, ["SOMAIR_TRAIN_EXTRA"])["SOMAIR_TRAIN_EXTRA"]]
    golds += [r[2] for d, r in archived if d in ("game", "dsp")]
    historical_shapes = {signature(g) for g in golds}
    assert len({row[0] for _, row, _ in tasks} - names) == 48
    assert len({signature(row[2]) for _, row, _ in tasks} - historical_shapes) == 48
    assert len({re.sub(r"unit_\d+", "fn", r[1]) for _, r, _ in tasks}) == 48
    counts = Counter()
    for d, row, corrupt in tasks:
        name, text, gold = row[:3]
        assert not prev.TAG.search(text) and name in text and text not in historical
        assert prev.verify(d, envs[d], row, gold)[0], (d, row)
        wrong = {"semantic": corrupt, "renamed": gold.replace(name, "other"),
                 "fenced": "```\n" + gold + "\n```", "truncated": gold[:-1]}
        for reason, code in wrong.items():
            ok, detail = prev.verify(d, envs[d], row, code)
            assert not ok, (d, name, reason)
            if reason == "semantic":
                assert detail.startswith(("WAVE_ERR", "VAL_MISMATCH", "STATE_ERR", "VOL:", "CTR:")), detail
            counts[reason] += 1
    return dict(gold_vm_pass=len(tasks), rejected=dict(counts), archived_prompts_checked=len(historical),
                known_gold_programs_checked=len(golds), fresh_signatures=len(tasks),
                scope="No archived IR/GEO test source programs available for opcode checks. "
                      "Fixed authored tasks, finite VM observations and limited archive comparison.",
                sha256=hashlib.sha256(json.dumps(tasks).encode()).hexdigest())


@torch.inference_mode()
def run(seed, test):
    start = time.perf_counter()
    p7, carts, envs, specs, train, archived, meta = prev.assets("cpu" if test else "cuda")
    tasks = build(seed)
    audit_report = audit(tasks, envs, train, archived)
    tests = [(d, row) for d, row, _ in tasks]
    texts = [row[1] for _, row in tests]
    oracle = [d for d, _ in tests]
    lexical = prev.lexical(train, texts)
    old = prev.lexical(train, [prev.blind(row[1]) for _, row in archived])
    report = dict(experiment="MB178_r004", seed=seed, packet_seed=PACKET_SEED, audit=audit_report,
                  historical_assets=meta, archived_lexical=sum(c == r[0] for c, r in zip(old, archived)),
                  fresh_lexical=sum(a == b for a, b in zip(lexical, oracle)), domain_counts=dict(Counter(oracle)))
    if test:
        routes = dict(lexical=lexical, oracle=oracle)
        outputs = {(i,d,on): tasks[i][1][2] if d == oracle[i] and on else ""
                   for (d,on), ids in prev.dispatch(routes).items() for i in ids}
        check = prev.score(tests, envs, routes, outputs, [])
        assert check["oracle"]["cart"] == 48 and check["lexical"]["cart"] == report["fresh_lexical"]
        return dict(report, verdict="CPU_BANK_PASS")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(prev.HOST)
    tok.padding_side = "right"
    host = AutoModelForCausalLM.from_pretrained(prev.HOST, torch_dtype=torch.bfloat16).cuda().eval()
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
    packet = prev.packet_routes(host, tok, train, texts, PACKET_SEED)
    routes = dict(lexical=lexical, centered_packet=packet, oracle=oracle)
    print("Unique generations", sum(map(len, prev.dispatch(routes).values())), flush=True)
    outputs = prev.generate(host, tok, specs, texts, routes, carts, p7)
    summary = prev.score(tests, envs, routes, outputs, [])
    details = []
    for (i, choice, enabled), code in sorted(outputs.items()):
        d, row = tests[i]
        ok, reason = prev.verify(d, envs[d], row, code)
        details.append(dict(index=i, task=row[0], truth=d, selected=choice, cart=enabled,
                            ok=ok, reason=reason, code=code))
    for name, decisions in routes.items():
        summary[name]["confusion_true_by_pred"] = [
            [sum(t == d and p == c for t, p in zip(oracle, decisions)) for c in prev.NAMES] for d in prev.NAMES]
    arm = summary["centered_packet"]
    passed = arm["route"] >= 46 and arm["cart"] >= 43 and arm["cart"] > arm["base"]
    return dict(report, host=prev.HOST, q4_reconstructed_bf16_matrices=count, full_layers=sorted(full),
                mask="P7 sink4 win128 recomputed, no cache", summary=summary, routes=routes,
                seconds=time.perf_counter()-start, gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                domains=prev.NAMES, prompts=texts, unique_generations=len(outputs),
                verdict="PASS_BLIND_PACKET" if passed else "FAIL_BLIND_PACKET", details=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--seed", type=int, default=178004)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run(args.seed, args.self_test)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("details", "prompts")}, indent=2))
