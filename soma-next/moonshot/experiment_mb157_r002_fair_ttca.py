"""Paired MB-157 r002 pilot. One fixed intervention, fresh instances, no threshold sweep.
Run with --self-test on CPU or --out PATH on CUDA. Standalone for Colab.
"""
import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
ARMS = ("stock", "prefill")
SYSTEM = "Solve briefly. End with a separate line containing only FINAL: <integer>."
CAP = 96
ANSWER_SYSTEM = "Respond with exactly FINAL: <integer> on one line. No explanation or other text."
EXAMPLES = (("Compute 4 + 7.", 11), ("Compute 3 - 8.", -5))


def messages(prompt, answer_only):
    chat = [dict(role="system", content=ANSWER_SYSTEM if answer_only else SYSTEM)]
    if answer_only:
        for question, answer in EXAMPLES:
            chat.extend([dict(role="user", content=question), dict(role="assistant", content=f"FINAL: {answer}")])
    return [*chat, dict(role="user", content=prompt)]


def diagnostics(text, ids, cap, eos):
    stops = eos if isinstance(eos, (list, tuple)) else [eos]
    return dict(truncated=len(ids) == cap and ids[-1] not in stops,
                format_ok=parse(text) is not None,
                answer_only_ok=bool(re.fullmatch(r"FINAL: -?[0-9]{1,12}", text.strip())))
# Same calibration strings as MB-156. No labels or benchmark instances.
CALIB = [
    "Solve step by step: What is (14 * 7 - 23) mod 11?",
    "Trace: a=5; for i in [1,2,3]: a = a*2 + i. Final a?",
    "Compute the determinant of [[3, 2], [1, 4]] plus 7.",
    "A tank fills in 4 hours and drains in 12 hours. Net time?",
    "If f(x) = x^2 - 3x + 2, compute f(6) - f(2).",
    "Convert binary 11010_2 to decimal and add 15.",
    "How many paths from (0,0) to (2,3) moving right or up?",
    "Sum of primes between 10 and 30.",
]


def tasks():
    for i in range(3):
        a, b, c = 5+i, 9+i, 17+i
        x, y = a, b
        for _ in range(4):
            x, y = y, 2*y+x
        v = a
        for j in range(1, 6):
            v = v*2-1 if j % 2 == 0 else v+j
        lo, hi = 9+10*i, 29+10*i
        primes = [n for n in range(lo+1, hi) if all(n % d for d in range(2, math.isqrt(n)+1))]
        cases = [
            ("mod", f"Compute ({a}^4 + {b} * {c}) mod 100.", (a**4+b*c)%100),
            ("seq", f"a_0={a}, a_1={b}, a_n=2*a_(n-1)+a_(n-2) for n>=2. Find a_5.", y),
            ("trace", f"Start x={a}. For i=1 through 5 in order, if i is even set x=2*x-1, else set x=x+i. Final x?", v),
            ("lcm", f"Find lcm({a}, {b}) minus gcd({2*b}, {4*b}).", math.lcm(a,b)-2*b),
            ("xor", f"Compute (({c} XOR {b}) + ({a} AND {c})) * 3 using bitwise operations.", ((c^b)+(a&c))*3),
            ("grid", f"Count paths from (0,0) to ({a},{i+3}) with unit steps right or up.", math.comb(a+i+3,a)),
            ("poly", f"If f(x)=x^3-4*x^2+5*x-2, compute f({b})-f(2).", (b-1)**2*(b-2)),
            ("vm", f"Empty stack. PUSH {a}, PUSH {b}, MUL, PUSH {c}, SUB, DUP, ADD. SUB subtracts top from second. Final top?", 2*(a*b-c)),
            ("bases", f"Add binary {c:b} and octal {3*b:o}. Give decimal result.", c+3*b),
            ("primes", f"Sum the primes strictly between {lo} and {hi}.", sum(primes)),
            ("det", f"Find det([[{a},3],[2,{b}]]) + det([[4,-1],[3,{c}]]).", a*b-6+4*c+3),
            ("age", f"Ada is three times Ben's age. In {a} years Ada will be twice Ben's age. Sum their current ages.", 4*a),
        ]
        for name, prompt, answer in cases:
            yield f"{name}_{i}", prompt, answer


def parse(text):
    if text.count("FINAL:") != 1:
        return None
    m = re.fullmatch(r"FINAL:[ \t]*(-?[0-9]{1,12})", text.strip().splitlines()[-1].strip())
    return int(m[1]) if m else None


def gate(rows):
    expected = {(key, arm): answer for key, _, answer in tasks() for arm in ARMS}
    if len(rows) != len(expected) or {(r["id"], r["arm"]) for r in rows} != expected.keys():
        raise ValueError("Incomplete or duplicate pairs")
    summary = {}
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        if not all(math.isfinite(r["seconds"]) and r["seconds"] > 0 for r in selected):
            raise ValueError("Invalid timing")
        hits = sum(parse(r["text"]) == expected[r["id"], arm] for r in selected)
        elapsed = math.fsum(r["seconds"] for r in selected)
        summary[arm] = dict(passed=hits, total=len(selected), seconds=elapsed,
                            seconds_per_correct=elapsed/hits if hits else None)
    s, p = (summary[a] for a in ARMS)
    keep = (s["passed"] > 0 and p["passed"] > s["passed"]
            and p["seconds_per_correct"] < 0.9*s["seconds_per_correct"])
    return summary, "KEEP" if keep else "KILL"


def get_cache(kwargs):
    return next((kwargs[k] for k in ("cache", "past_key_values", "past_key_value")
                 if kwargs.get(k) is not None), None)


def self_test():
    sentinel = object()
    for key in ("cache", "past_key_values", "past_key_value"):
        assert get_cache({key: sentinel}) is sentinel
    assert get_cache({"cache": None, "past_key_value": sentinel}) is sentinel
    assert get_cache({}) is None
    suite = list(tasks())
    assert messages("q", False) == [dict(role="system", content=SYSTEM), dict(role="user", content="q")]
    assert len(messages("q", True)) == 6
    assert not set(q for q, _ in EXAMPLES).intersection(q for _, q, _ in suite)
    assert diagnostics("FINAL: -5", [2, 1], 2, [1, 3]) == dict(truncated=False, format_ok=True, answer_only_ok=True)
    assert diagnostics("steps\nFINAL: 3", [1, 2], 2, 1) == dict(truncated=True, format_ok=True, answer_only_ok=False)
    assert not diagnostics("3", [2], 2, 1)["format_ok"]
    assert len(set(q for _, q, _ in suite)) == 36
    assert [a for _, _, a in suite[:12]] == [78, 321, 32, 27, 75, 56, 448, 56, 44, 83, 110, 20]
    assert parse("steps\nFINAL: -42\n") == -42
    for bad in ("", "42", "FINAL: 4.2", "FINAL: 4\nFINAL: 5", "FINAL: 4 more", "FINAL: 3/2"):
        assert parse(bad) is None
    rows = [dict(id=k, arm=arm, text=f"FINAL: {v}", seconds=1.) for k, _, v in suite for arm in ARMS]
    assert gate(rows)[1] == "KILL"
    for r in rows[:12:2]:
        r["text"] = "no answer"
    assert gate(rows)[1] == "KEEP"
    for r in rows[1::2]:
        r["seconds"] = 2.
    assert gate(rows)[1] == "KILL"
    try:
        gate(rows[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("missing pair accepted")
    print("PASS 36 tasks, strict parser, paired TTCA gate")


def prepare(torch, model, tok):
    # Match P7.1 group-64 fake Q4. The stored weights and matmuls remain floating point.
    for name, p in model.named_parameters():
        if p.ndim != 2 or p.shape[1] % 64 or "embed" in name or "lm_head" in name:
            continue
        w = p.float().reshape(-1, 64)
        low, high = w.amin(1, True), w.amax(1, True)
        mid, width = (low+high)/2, (high-low)/2
        best, err = w, torch.full_like(low, float("inf"))
        for shrink in (1., .96, .92):
            start = mid-width*shrink
            scale = (2*(width*shrink)).clamp_min(1e-8)/15
            q = ((w-start)/scale).round().clamp(0,15)*scale+start
            e = (q-w).square().sum(1, True)
            best, err = torch.where(e < err, q, best), torch.minimum(err, e)
        p.copy_(best.reshape_as(p))
    xs, ys = [], []
    for prompt in CALIB:
        h = model.model(**tok(prompt, return_tensors="pt").to("cuda"),
                        use_cache=False, output_hidden_states=True).hidden_states
        xs.append(h[16][0].float().cpu())
        ys.append(h[8][0].float().cpu())
    x, y = torch.cat(xs), torch.cat(ys)
    u, _, vh = torch.linalg.svd((y.T @ x).cuda(), full_matrices=False)
    return (u @ vh).to(model.dtype), (y.square().mean()/x.square().mean()).sqrt().item()


def run(path, answer_only=False):
    import torch
    import transformers
    torch.manual_seed(157)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype).cuda().eval()
    with torch.no_grad():
        rot, scale = prepare(torch, model, tok)
    layers = model.model.layers
    rows = []
    cap = 24 if answer_only else CAP
    result = dict(experiment="MB-157_r003" if answer_only else "MB-157_r002", model=MODEL, revision=getattr(model.config, "_commit_hash", None),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
                  dtype=str(dtype), quantization="simulated Q4 group64", system=ANSWER_SYSTEM if answer_only else SYSTEM, max_new_tokens=cap,
                  alpha=.25, layers=[8,16], scale=scale, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  verdict="INCOMPLETE", rows=rows)
    if answer_only:
        result["examples"] = EXAMPLES

    def generate(prompt, arm):
        calls = []
        def replay(module, args, kwargs, out):
            # Remove this hook before re-entering layer 15. Decode proceeds unmodified.
            handle.remove()
            h = out[0] if isinstance(out, tuple) else out
            n = h.shape[1]
            cache = get_cache(kwargs)
            if n <= 1 or cache is None:
                raise RuntimeError("Expected cached prefill")
            h = .75*h + .25*((h @ rot.T)*scale)
            for i in range(8, 16):
                layer_cache = cache.layers[i]
                if layer_cache.keys.shape[-2] != n:
                    raise RuntimeError("Unexpected prefill length")
                # New Transformers interprets zero as a no-op. Negative counts remove the suffix.
                layer_cache.crop(-n)
                nxt = layers[i](h, *args[1:], **kwargs)
                h = nxt[0] if isinstance(nxt, tuple) else nxt
                if layer_cache.keys.shape[-2] != n:
                    raise RuntimeError("KV overwrite failed")
            calls.append(n)
            return (h, *out[1:]) if isinstance(out, tuple) else h

        chat = tok.apply_chat_template(messages(prompt, answer_only),
                                       tokenize=False, add_generation_prompt=True)
        inputs = tok(chat, return_tensors="pt", add_special_tokens=False).to("cuda")
        n = inputs.input_ids.shape[1]
        handle = layers[15].register_forward_hook(replay, with_kwargs=True) if arm == "prefill" else None
        try:
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=cap,
                                 pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
        finally:
            if handle is not None:
                handle.remove()
        if handle is not None and calls != [n]:
            raise RuntimeError("Prefill replay missing")
        ids = out[0,n:].tolist()
        text = tok.decode(ids, skip_special_tokens=True)
        row = dict(arm=arm, seconds=elapsed, tokens=len(ids), replay_tokens=sum(calls), text=text)
        if answer_only:
            row.update(diagnostics(text, ids, cap, model.generation_config.eos_token_id))
        return row

    for arm in ARMS:
        generate("Compute 12+8.", arm)
    for i, (key, prompt, answer) in enumerate(tasks()):
        for arm in ARMS[::1 if i%2 == 0 else -1]:
            row = generate(prompt, arm)
            got = parse(row["text"])
            row.update(id=key, prompt=prompt, expected=answer, parsed=got, passed=got == answer)
            rows.append(row)
            print(key, arm, got, answer, round(row["seconds"], 3), flush=True)
            path.write_text(json.dumps(result, indent=2))
    result["summary"], result["verdict"] = gate(rows)
    if answer_only:
        for arm in ARMS:
            for field in ("truncated", "format_ok", "answer_only_ok"):
                result["summary"][arm][field] = sum(r[field] for r in rows if r["arm"] == arm)
    path.write_text(json.dumps(result, indent=2))
    print(result["summary"], result["verdict"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--answer-only", action="store_true", help="r003 two examples, answer only, 24 tokens")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        version = "r003" if args.answer_only else "r002"
        run(args.out or Path(f"/tmp/mb157_{version}_results.json"), args.answer_only)
