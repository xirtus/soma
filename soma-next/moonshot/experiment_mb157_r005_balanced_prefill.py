#!/usr/bin/env python3
"""Matched Q4 prefill replay. Primary unit is a question, never one of its four rotations.

Four sibling questions share the same four possible answers. Each integer
is correct exactly once and serves as a distractor three times per quartet.
The 48 calibration questions fit diagnostic temperatures only. Intervention
strength, projection, examples and gate are fixed before measuring test scores.
"""
import argparse
import hashlib
import json
import math
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import experiment_mb157_r002_fair_ttca as old

ARCHIVED = "56ddb12f0aab85d69d0be8f248ea25c1ab22b31029e376736b8df75b57783f6c"
ARMS = ("stock", "prefill", "residual")
LETTERS = "ABCD"
CAP = 8
BATCH = 16
FAMILIES = "age bases trace mod seq lcm xor grid poly vm primes det".split()


def sample(family, rng):
    a, b, c = [rng.randrange(3, 20) for _ in range(3)]
    if family == "age":
        years = 2 * rng.randint(3, 18)
        # 4x+t=2(x+t)
        return f"Jo is four times as old as Lee. After {years} years Jo will be twice Lee's age. How old are they together now?", 5*years//2
    if family == "bases":
        x, y = rng.randrange(33, 64), rng.randrange(9, 32)
        return f"Express the difference of binary {x:b} minus octal {y:o} in decimal.", int(f"{x:b}",2)-int(f"{y:o}",8)
    if family == "trace":
        x = a
        for j in (b, c, 3):
            x = x + j if j % 2 else 2*x - j
        return f"Initialize x={a}. Visit [{b},{c},3] in order. For each odd value v add v to x. For each even v replace x by 2*x-v. Final x?", x
    if family == "mod":
        return f"Find the least nonnegative remainder of {a} cubed plus {b} times {c} on division by 97.", (a**3+b*c)%97
    if family == "seq":
        return f"Start a sequence with {a}, {b}. Each later entry equals the previous entry plus twice the one before that. What is the fourth entry?", 2*a+3*b
    if family == "lcm":
        return f"Add the least common multiple of {a} and {b} to their greatest common divisor.", math.lcm(a,b)+math.gcd(a,b)
    if family == "xor":
        return f"Evaluate ({a} XOR {b}) + ({c} OR {b}) using bitwise XOR and OR.", (a^b)+(c|b)
    if family == "grid":
        x, y = rng.randint(2, 10), rng.randint(2, 10)
        return f"On a grid take {x} east and {y} north steps. How many different move orders begin with an east step?", math.comb(x+y-1,y)
    if family == "poly":
        return f"For g(t)=t*t+{b}*t-{c}, find g({a}).", a*a+b*a-c
    if family == "vm":
        return f"An empty stack receives PUSH {a}, PUSH {b}, ADD, PUSH {c}, MUL, PUSH 3, ADD. What number is on top?", (a+b)*c+3
    if family == "primes":
        lo = rng.randint(4, 45)
        hi = lo + rng.randint(8, 23)
        nums = [x for x in range(lo, hi+1) if all(x%i for i in range(2,math.isqrt(x)+1))]
        return f"Add all prime numbers from {lo} through {hi}, including either endpoint if prime.", sum(nums)
    if family == "det":
        return f"Subtract 3 from the determinant of the matrix with rows ({a}, {b}) and (2, {c}).", a*c-2*b-3
    raise ValueError(family)


def sha(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def bank(seed):
    prior = sorted({text for _,text,_ in old.tasks()})
    if sha(prior) != ARCHIVED:
        raise ValueError("Unexpected archived r002-r004 prompt set")
    used = set(prior + old.CALIB + [t for t,_ in old.EXAMPLES])
    rng = random.Random(seed)
    rows = []
    for f in FAMILIES:
        answers = set()
        for block in range(3):
            group = []
            for _ in range(10000):
                q, y = sample(f, rng)
                if q in used or y in answers or not 10 <= y <= 99:
                    continue
                used.add(q)
                answers.add(y)
                group.append((q, y))
                if len(group) == 4:
                    break
            if len(group) != 4:
                raise ValueError(f"Insufficient distinct answers in {f}")
            labels = list(range(4))
            rng.shuffle(labels)
            for j, (q, y) in enumerate(group):
                other = [v for _, v in group if v != y]
                rng.shuffle(other)
                other.insert(labels[j], y)
                orders = [other[k:]+other[:k] for k in range(4)]
                rows.append(dict(id=f"{f}_{block}_{j}", family=f, prompt=q, expected=y,
                                 split="cal" if block == 0 else "test", orders=orders))
    rng.shuffle(rows)
    for split, n in (("test",96),("cal",48)):
        items = [r for r in rows if r["split"] == split]
        assert len(items) == n
        for k in range(4):
            assert Counter(r["orders"][k].index(r["expected"]) for r in items) == {j:n//4 for j in range(4)}
        for r in items:
            assert sorted(o.index(r["expected"]) for o in r["orders"]) == list(range(4))
            assert all(len(set(o)) == 4 for o in r["orders"])
    assert len(set(r["prompt"] for r in rows)) == 144
    return rows


def messages(row, view):
    direct = view is None
    system = ("Give only the decimal integer. Do not show work." if direct else
              "Choose the correct answer. Reply with just A, B, C or D.")
    convo = [dict(role="system", content=system)]
    for i, (question, y) in enumerate(old.EXAMPLES):
        options = [[5, 8, 11, 13], [-5, -6, 3, 5]][i]
        text = question if direct else question + options_text(options)
        answer = str(y) if direct else LETTERS[options.index(y)]
        convo.extend([dict(role="user", content=text), dict(role="assistant", content=answer)])
    content = row["prompt"] + ("" if direct else options_text(row["orders"][view]))
    return convo + [dict(role="user", content=content)]


def options_text(options):
    return "".join(f"\n{k}) {v}" for k,v in zip(LETTERS,options))


def prob(logits, temp):
    ex = [math.exp((v-max(logits))/temp) for v in logits]
    return [x/sum(ex) for x in ex]


def measure(items, arm, temp):
    rows = []
    for r in items:
        orders = r["orders"]
        options = orders[0]
        per = [prob(z,temp) for z in r[arm]["logits"]]
        probs = [sum(p[o.index(v)] for p,o in zip(per,orders))/4 for v in options]
        pred = options[max(range(4),key=probs.__getitem__)]
        votes = [o[max(range(4),key=p.__getitem__)] for o,p in zip(orders,per)]
        correct = r["expected"]
        rows.append(dict(hit=pred == correct, first=votes[0] == correct,
                         views=votes.count(correct), stable=len(set(votes)) == 1,
                         confidence=max(probs), nll=-math.log(max(1e-30, probs[options.index(correct)]))))
    ece = 0
    for b in range(10):
        subset = [r for r in rows if min(9,int(r["confidence"]*10)) == b]
        ece += abs(sum(r["hit"] - r["confidence"] for r in subset))/len(rows)
    return dict(total=len(rows), correct=sum(r["hit"] for r in rows),
                first_order=sum(r["first"] for r in rows), correct_views=sum(r["views"] for r in rows),
                stable=sum(r["stable"] for r in rows), nll=statistics.mean(r["nll"] for r in rows),
                ece=ece), [r["hit"] for r in rows]


def paired(before, after):
    wins = sum(b and not a for a,b in zip(before,after,strict=True))
    losses = sum(a and not b for a,b in zip(before,after,strict=True))
    n = wins + losses
    p = min(1.,2*sum(math.comb(n,k) for k in range(min(wins, losses)+1))/2**n)
    return dict(gained=wins,lost=losses,nominal_mcnemar_p=p)


def summarize(rows, elapsed):
    summary, hits, generated = {}, {}, {}
    cal = [r for r in rows if r["split"]=="cal"]
    test = [r for r in rows if r["split"]=="test"]
    for arm in ARMS:
        temp = min((1., .5, .75, 1.5, 2., 3.), key=lambda t:measure(cal, arm, t)[0]["nll"])
        raw, hits[arm] = measure(test, arm, 1.)
        calibrated, _ = measure(test, arm, temp)
        texts = [r[arm]["text"].strip() for r in test]
        generated[arm] = [s == str(r["expected"]) for s,r in zip(texts,test)]
        summary[arm] = dict(raw=raw, diagnostic_temperature=temp, calibrated=calibrated,
                            integer_correct=sum(generated[arm]), valid_integer=sum(bool(re.fullmatch(r"-?\d+",s)) for s in texts),
                            cap_hits=sum(r[arm]["truncated"] for r in test), seconds=elapsed[arm],
                            families={f:sum(h for h,r in zip(hits[arm],test) if r["family"]==f) for f in FAMILIES})
    for arm in ARMS[1:]:
        summary[arm].update(paired_mc=paired(hits["stock"], hits[arm]),
                            paired_integer=paired(generated["stock"],generated[arm]))
    s, r = summary["stock"], summary["residual"]
    ratio = r["seconds"]["test_mc"]/s["seconds"]["test_mc"]
    passed = (r["raw"]["correct"] >= s["raw"]["correct"]+5 and
              r["raw"]["first_order"] >= s["raw"]["first_order"] and
              r["raw"]["nll"] < s["raw"]["nll"] and r["integer_correct"] >= s["integer_correct"]
              and ratio <= 1.35)
    return summary, "PILOT_RECOVERY" if passed else "NO_RECOVERY"


def self_test(rows):
    assert all("A)" not in messages(r,None)[-1]["content"] for r in rows)
    for r in rows:
        for arm in ARMS:
            logits = [[10. if x == r["expected"] else 0. for x in o] for o in r["orders"]]
            if arm == "prefill":
                logits = [[10.,0.,0.,0.]] * 4
            r[arm] = dict(logits=logits, text=str(r["expected"]),truncated=False)
    summary, verdict = summarize(rows, {a:dict(test_mc=1.) for a in ARMS})
    assert verdict == "NO_RECOVERY" and summary["stock"]["raw"]["correct"] == 96
    assert summary["prefill"]["raw"]["stable"] == 0
    assert summary["prefill"]["raw"]["correct_views"] == 96
    assert paired([True,False],[False,True])["nominal_mcnemar_p"] == 1.
    print("CPU_PASS: 48 calibration + 96 test, balanced views, archived prompts disjoint, rotation controls")


def intervention(model, arm, rot, scale, width):
    """Replay exactly once. Independent residual leaves the original KV slots untouched."""
    layers = model.model.layers
    calls = []

    def replay(module, args, kwargs, out):
        handle.remove()
        base = out[0] if isinstance(out,tuple) else out
        if base.shape[1] != width or width <= 1:
            raise RuntimeError("Hook fired outside prefill")
        kv = old.get_cache(kwargs)
        if kv is None:
            raise RuntimeError("Missing prefill cache")
        replay_kwargs = dict(kwargs)
        if arm != "prefill":
            for k in ("cache", "past_key_value", "past_key_values"):
                if k in replay_kwargs:
                    replay_kwargs[k] = None
            if "use_cache" in replay_kwargs:
                replay_kwargs["use_cache"] = False
        h = .75*base + .25*((base @ rot.T)*scale)
        for idx in range(8,16):
            slot = kv.layers[idx]
            if slot.keys.shape[-2] != width:
                raise RuntimeError("Inconsistent input KV length")
            original = slot.keys
            if arm == "prefill":
                slot.crop(-width)
            result = layers[idx](h, *args[1:], **replay_kwargs)
            h = result[0] if isinstance(result, tuple) else result
            if slot.keys.shape[-2] != width or (arm != "prefill" and slot.keys is not original):
                raise RuntimeError("Unexpected KV mutation")
        calls.append(width)
        if arm == "sham":
            return out
        if arm == "residual":
            h = base.lerp(h, .25)
        return (h,*out[1:]) if isinstance(out,tuple) else h

    handle = layers[15].register_forward_hook(replay,with_kwargs=True)
    return handle, calls


def run(rows, seed):
    import torch
    import transformers
    torch.manual_seed(seed)
    tok = transformers.AutoTokenizer.from_pretrained(old.MODEL)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(old.MODEL,torch_dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():
        rot, scale = old.prepare(torch, model, tok)
    tokens = [tok.encode(letter, add_special_tokens=False) for letter in LETTERS]
    assert all(len(x)==1 for x in tokens) and len(set(x[0] for x in tokens))==4
    token_ids = torch.tensor([x[0] for x in tokens], device="cuda")
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos,list) else [eos])

    def prepare(pairs):
        texts = [tok.apply_chat_template(messages(r,v),tokenize=False,add_generation_prompt=True) for r,v in pairs]
        return tok(texts,padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")

    @torch.inference_mode()
    def forward(arm, inputs, direct):
        width = inputs.input_ids.size(1)
        handle = None
        if arm != "stock":
            handle, calls = intervention(model,arm,rot,scale,width)
        try:
            torch.cuda.synchronize()
            start = time.perf_counter()
            if direct:
                result = model.generate(**inputs,use_cache=True,do_sample=False,max_new_tokens=CAP,
                                        pad_token_id=tok.pad_token_id)[:,width:]
            else:
                pos = (inputs.attention_mask.cumsum(-1)-1).clamp_min(0)
                result = model(**inputs,position_ids=pos,use_cache=True,logits_to_keep=1).logits[:, -1]
                result = result.index_select(1,token_ids).float()
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
        finally:
            if handle is not None:
                handle.remove()
        if handle is not None and calls != [width]:
            raise RuntimeError("Wrong number of replay calls")
        return result.tolist(), seconds

    calibration = [r for r in rows if r["split"]=="cal"]
    test = [r for r in rows if r["split"]=="test"]
    for r in rows:
        for arm in ARMS:
            r[arm] = dict(logits=[None]*4)
    # Check no-change re-entry on a held-out calibration batch only.
    warm = prepare([(r,0) for r in calibration[:BATCH]])
    stock = forward("stock",warm,False)[0]
    sham = forward("sham",warm,False)[0]
    if stock != sham:
        raise RuntimeError("Sham replay changed choice logits")
    elapsed = {arm:dict(cal_mc=0.,test_mc=0.,test_integer=0.) for arm in ARMS}
    rng = random.Random(seed ^ 125)
    for split, items in (("cal_mc",calibration), ("test_mc",test), ("test_integer",test)):
        direct = split == "test_integer"
        pairs = [(r,v) for r in items for v in ([None] if direct else range(4))]
        rng.shuffle(pairs)
        for arm in ARMS:
            forward(arm,prepare(pairs[:BATCH]),direct)
        for j in range(0,len(pairs),BATCH):
            chunk = pairs[j:j+BATCH]
            inputs = prepare(chunk)
            offset = (j//BATCH)%len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                outputs, seconds = forward(arm,inputs,direct)
                elapsed[arm][split] += seconds
                for (r,v), data in zip(chunk, outputs, strict=True):
                    if direct:
                        stop = next((i for i,t in enumerate(data) if t in stops),len(data))
                        r[arm].update(text=tok.decode(data[:stop],skip_special_tokens=False),
                                      truncated=stop==CAP, tokens=min(CAP, stop+1))
                    else:
                        if not all(map(math.isfinite,data)):
                            raise RuntimeError("Nonfinite logits")
                        r[arm]["logits"][v] = data
        print(split, len(pairs), elapsed, flush=True)
    summary, verdict = summarize(rows,elapsed)
    return dict(experiment="MB157_r005", seed=seed, model=old.MODEL, revision=getattr(model.config,"_commit_hash",None),
                gpu=torch.cuda.get_device_name(), transformers=transformers.__version__, torch=torch.__version__,
                quantization="Q4 simulated group64 BF16", scale=scale, projection_calibration_sha=sha(old.CALIB),
                archived_prompt_set_sha=ARCHIVED, script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                prior_sha=hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest(), cap=CAP, batch=BATCH,
                arms="stock, r004 full overwrite, independent replay 0.25 residual preserving original KVs in 8:16",
                sham_equal=True, label_ids=token_ids.tolist(), summary=summary, verdict=verdict,
                timing="synchronized device wall seconds excluding tokenization; 4 option rotations per test question",
                caveat="Matched quartets share options, nominal per-question p values are descriptive only.",
                rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=157005)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    items = bank(args.seed)
    if args.self_test:
        self_test(items)
    else:
        report = run(items,args.seed)
        if args.out:
            args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2))
