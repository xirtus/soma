#!/usr/bin/env python3
"""MB159_r009: scalar Rust-subset translation of fresh BOX programs.

Generated text is never compiled or executed. Whitelisted arithmetic syntax
is interpreted over finite NumPy arrays. These are semantic subset results,
not rustc, ABI, native-speed, QR, or natural-language-to-SDF measurements.
"""
import argparse
import ast
import hashlib
import itertools
import json
import math
import random
import re
import statistics
import time
from pathlib import Path

import numpy as np

HOST = "Qwen/Qwen2.5-Coder-14B-Instruct"
SIGNATURE = 'pub fn {name}(x: f64, y: f64, z: f64) -> f64'
SYSTEM = """Translate the supplied soma_sdf into one raw Rust scalar function named exactly like the input.
Signature: pub fn NAME(x: f64, y: f64, z: f64) -> f64
Use distinct single-variable let bindings and a final expression. Use only decimal f64 literals,
parentheses, + - * / and methods .abs() .sqrt() .min(v) .max(v) .powi(2).
No tuples, arrays, loops, helpers, code fences, comments, or explanations.
BOX takes half dimensions. TRANSLATE moves the object by the given vector.
ROUND subtracts the radius. SHELL takes absolute distance then subtracts thickness.
UNION(a,b)=min(a,b), INTERSECT(a,b)=max(a,b), SUBTRACT(a,b)=max(a,-b)."""
DEMO = """soma_sdf sample {
 FIELD f0 = BOX(1.0, 2.0, 3.0);
 FIELD f1 = TRANSLATE(f0, 0.5, -1.0, 0.0);
 FIELD f2 = ROUND(f1, 0.15);
 RENDER f2;
}"""
ANSWER = """pub fn sample(x: f64, y: f64, z: f64) -> f64 {
 let qx = (x - 0.5).abs() - 1.0;
 let qy = (y + 1.0).abs() - 2.0;
 let qz = z.abs() - 3.0;
 let ox = qx.max(0.0);
 let oy = qy.max(0.0);
 let oz = qz.max(0.0);
 let d = (ox*ox + oy*oy + oz*oz).sqrt() + qx.max(qy).max(qz).min(0.0);
 d - 0.15
}"""
TOL = 1e-7
OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}
METHODS = {"abs": np.abs, "sqrt": np.sqrt, "min": np.minimum, "max": np.maximum}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def arithmetic(node, env):
    if isinstance(node, ast.Name):
        require(node.id in env, "unbound variable")
        return env[node.id]
    if isinstance(node, ast.Constant):
        require(type(node.value) is float and math.isfinite(node.value), "expected finite decimal")
        return np.float64(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return np.negative(arithmetic(node.operand, env))
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](arithmetic(node.left, env), arithmetic(node.right, env))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and not node.keywords:
        method = node.func.attr
        x = arithmetic(node.func.value, env)
        if method == "powi" and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            require(node.args[0].value == 2, "only square allowed")
            return np.square(x)
        require(method in METHODS and len(node.args) == METHODS[method].nin - 1, "unsupported method")
        return METHODS[method](x, *(arithmetic(a, env) for a in node.args))
    raise ValueError("unsupported expression")


def interpret(source, name, points):
    require(len(source) <= 4096, "source length")
    header = (r"pub\s+fn\s+" + re.escape(name) +
              r"\s*\(\s*x\s*:\s*f64\s*,\s*y\s*:\s*f64\s*,\s*z\s*:\s*f64\s*\)\s*->\s*f64\s*\{([^{}]+)\}")
    match = re.fullmatch(header, source.strip())
    require(match, "header or wrapper")
    stmts = match[1].strip().split(";")
    require(1 <= len(stmts) <= 48, "statement count")
    env = dict(zip("xyz", points.T))
    with np.errstate(all="raise"):
        for i, stmt in enumerate(stmts):
            expr = stmt.strip()
            if i != len(stmts)-1:
                m = re.fullmatch(r"let\s+([A-Za-z_]\w*)\s*(?::\s*f64\s*)?=\s*(.+)", expr, re.S)
                require(m and m[1] not in env, "invalid or repeated binding")
                key, expr = m.groups()
            require(re.fullmatch(r"[A-Za-z0-9_.,()\s+*/-]+", expr), "token")
            require("**" not in expr and "//" not in expr, "unsupported operator")
            tree = ast.parse("(" + expr + ")", mode="eval")
            require(sum(1 for _ in ast.walk(tree)) <= 256, "expression size")
            value = arithmetic(tree.body, env)
            require(np.isfinite(value).all(), "nonfinite")
            if i != len(stmts)-1:
                env[key] = value
    return np.broadcast_to(value, (len(points),))


def fixture(seed):
    """Fixed syntax trees with independently seeded half sizes and offsets."""
    rng = random.Random(seed)
    cases = []
    for idx, (kind, csg) in enumerate(itertools.product(
            ("plain", "round", "shell"), ("single", "union", "intersect", "subtract"))):
        half = tuple(v / 20 for v in rng.sample(range(11, 34), 3))
        center = tuple(rng.choice([-1,1]) * rng.randint(2, 16)/10 for _ in range(3))
        radius = rng.choice([0.09, 0.13, 0.17])
        other = tuple(x + dx for x, dx in zip(center, (half[0], 0.1, -0.08)))
        ball = round(0.64 * min(half), 3)
        nodes = [("BOX", *half), ("TRANSLATE", "f0", *center)]
        if kind != "plain":
            nodes.append((kind.upper(), "f1", radius))
        if csg != "single":
            j = len(nodes)
            nodes.extend([("SPHERE", ball), ("TRANSLATE", f"f{j}", *other),
                          (csg.upper(), f"f{j-1}", f"f{j+1}")])
        name = f"field_{idx:02}"
        lines = [f"FIELD f{i} = {op}({', '.join(map(str, args))});" for i,(op,*args) in enumerate(nodes)]
        text = "soma_sdf " + name + " {\n " + "\n ".join(lines + [f"RENDER f{len(nodes)-1};"]) + "\n}"
        cases.append(dict(name=name, text=text, half=half, center=center, kind=kind, radius=radius,
                          csg=csg, other=other, ball=ball))
    return cases


def lower(text):
    """Lower validated SSA source to one scalar expression block, with no oracle metadata."""
    lines = text.splitlines()
    m = re.fullmatch(r"soma_sdf (\w+) \{", lines[0])
    require(m and lines[-1] == "}" and 4 <= len(lines) <= 20, "bad SDF envelope")
    fields = []
    for line in lines[1:-2]:
        f = re.fullmatch(r" FIELD f(\d+) = ([A-Z]+)\(([^()]+)\);", line)
        require(f and int(f[1]) == len(fields), "bad SSA")
        op = f[2]
        args = f[3].split(", ")
        signatures = {"BOX":"nnn", "SPHERE":"n", "TRANSLATE":"fnnn", "SHELL":"fn", "ROUND":"fn",
                      "UNION":"ff", "INTERSECT":"ff", "SUBTRACT":"ff"}
        require(op in signatures and len(args) == len(signatures[op]), "op or arity")
        parsed = []
        for kind, arg in zip(signatures[op], args):
            if kind == "n":
                require(math.isfinite(float(arg)), "numeric")
                parsed.append(str(float(arg)))
            else:
                require(re.fullmatch(r"f\d+", arg) and int(arg[1:]) < len(fields), "reference")
                parsed.append(int(arg[1:]))
        fields.append((op, parsed))
    require(lines[-2] == f" RENDER f{len(fields)-1};", "render root")
    body = []

    def bind(expr):
        require(len(body) < 45, "lowering size")
        v = f"v{len(body)}"
        body.append(f"let {v} = {expr};")
        return v

    def emit(i, p):
        op, args = fields[i]
        if op == "TRANSLATE":
            return emit(args[0], [bind(f"{x} - ({t})") for x,t in zip(p, args[1:])])
        if op == "BOX":
            q = [bind(f"{x}.abs() - {h}") for x,h in zip(p, args)]
            out = [bind(f"{v}.max(0.0)") for v in q]
            norm = " + ".join(f"{v}*{v}" for v in out)
            return bind(f"({norm}).sqrt() + {q[0]}.max({q[1]}).max({q[2]}).min(0.0)")
        if op == "SPHERE":
            return bind("(" + " + ".join(f"{v}*{v}" for v in p) + ").sqrt() - " + args[0])
        a = emit(args[0], p)
        if op in ("ROUND", "SHELL"):
            return bind(a + (".abs()" if op == "SHELL" else "") + " - " + args[1])
        b = emit(args[1], p)
        return bind(f"{a}.min({b})" if op == "UNION" else f"{a}.max({'-' if op == 'SUBTRACT' else ''}{b})")

    root = emit(len(fields)-1, "xyz")
    return SIGNATURE.format(name=m[1]) + " {\n" + "\n".join(body) + "\n" + root + "\n}"


def reference(c, p):
    # Closest point projection and nearest-face distance, independent of lowering.
    h = np.asarray(c["half"])
    local = p - c["center"]
    outside = np.linalg.norm(local - np.clip(local, -h, h), axis=1)
    clearance = np.minimum(h + local, h - local).min(axis=1)
    d = np.where(clearance >= 0, -clearance, outside)
    if c["kind"] == "round":
        d -= c["radius"]
    elif c["kind"] == "shell":
        d = abs(d) - c["radius"]
    sphere = np.linalg.norm(p - c["other"], axis=1) - c["ball"]
    return {"single": d, "union": np.minimum(d, sphere), "intersect": np.maximum(d, sphere),
            "subtract": np.maximum(d, -sphere)}[c["csg"]]


def probes(c, seed):
    rng = np.random.default_rng(seed)
    center, h = np.array(c["center"]), np.array(c["half"])
    points = [center]
    for direction in itertools.product((-1, 0, 1), repeat=3):
        if not any(direction):
            continue
        v = np.asarray(direction)
        u = v / np.linalg.norm(v)
        r = c["radius"] if c["kind"] != "plain" else 0.0
        for epsilon in (-1e-5, 0.0, 1e-5, 0.35):
            points.append(center + v*h + u*(r + epsilon))
            if c["kind"] == "shell":
                points.append(center + v*(h - r + epsilon))
            if c["csg"] != "single":
                points.append(c["other"] + u*(c["ball"] + epsilon))
    points.extend(center + rng.uniform(-3,3,(128,3)))
    p = np.array(points)
    want = reference(c, p)
    require((want < -TOL).any() and (want > TOL).any(), "missing signs")
    require((abs(want) < TOL).any(), "no boundary")
    return p, want


def score(text, name, points, want):
    try:
        got = interpret(text, name, points)
        with np.errstate(over="raise", invalid="raise"):
            error = abs(got - want)
            mean_error = float(error.mean())
        near = abs(want) <= TOL
        bad = (~near) & (np.sign(got) != np.sign(want))
        return dict(valid=True, exact=bool(error.max() <= TOL and not bad.any()),
                    sign_errors=int(bad.sum()), boundary_errors=int((near & (error > TOL)).sum()),
                    worst=float(error.max()), mean=mean_error)
    except (ValueError, TypeError, SyntaxError, ArithmeticError, RecursionError) as e:
        return dict(valid=False, exact=False, reason=str(e)[:120])


def assess(c, sample, text):
    p, want = sample
    result = score(text, c["name"], p, want)
    fence = re.fullmatch(r"```(?:rust)?\s*\n(.*?)\n```", text, re.S)
    result["fence_only_exact"] = score(fence[1], c["name"], p, want)["exact"] if fence else result["exact"]
    result.update(name=c["name"], source=text, probes=len(p), inside=int((want < -TOL).sum()),
                  boundary=int((abs(want) <= TOL).sum()))
    return result


def summarize(rows):
    return dict(exact=sum(r["exact"] for r in rows), valid=sum(r["valid"] for r in rows),
                fence_normalized=sum(r["fence_only_exact"] for r in rows),
                total_probes=sum(r["probes"] for r in rows),
                sign_errors_among_valid=sum(r.get("sign_errors",0) for r in rows),
                max_error_among_valid=max((r["worst"] for r in rows if r["valid"]), default=None),
                sign_failures_among_valid=sum(r.get("sign_errors",0) > 0 for r in rows),
                boundary_failures_among_valid=sum(r.get("boundary_errors",0) > 0 for r in rows))


def generate(cases):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HOST)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    host = AutoModelForCausalLM.from_pretrained(HOST, torch_dtype=torch.bfloat16,
                                                device_map={"": 0}).eval()
    arms = {"direct": [], "demonstrated": []}
    timing = {a: [] for a in arms}
    with torch.inference_mode():
        warm = tok("Translate a field", return_tensors="pt").to("cuda")
        host.generate(**warm, do_sample=False, max_new_tokens=4, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        for i in range(0, len(cases), 3):
            for arm in (list(arms) if (i//3)%2 == 0 else list(arms)[::-1]):
                start = time.perf_counter()
                context = [dict(role="system", content=SYSTEM)]
                if arm == "demonstrated":
                    context += [dict(role="user", content=DEMO), dict(role="assistant", content=ANSWER)]
                texts = [tok.apply_chat_template(context + [dict(role="user", content=c["text"])],
                         tokenize=False, add_generation_prompt=True) for c in cases[i:i+3]]
                batch = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
                out = host.generate(**batch, do_sample=False, max_new_tokens=384, pad_token_id=tok.pad_token_id)
                suffix = out[:,batch.input_ids.size(1):]
                answers = tok.batch_decode(suffix, skip_special_tokens=True)
                torch.cuda.synchronize()
                timing[arm].append(dict(batch_ms=1000*(time.perf_counter()-start), batch_size=len(texts),
                                        max_generated_tokens=suffix.shape[1]))
                arms[arm].extend(t.strip() for t in answers)
                print(arm, len(arms[arm]), timing[arm][-1], flush=True)
    return arms, timing, torch.cuda.max_memory_allocated()


def mechanics(cases, samples, fixed):
    c = cases[0]
    text = fixed[0]
    # The two archived pathologies are L1 and L-infinity outside norms,
    # both with the interior signed term omitted.
    invalid = []
    for expr in ("v6+v7+v8", "v6.max(v7).max(v8)", "0.0", "(-1.0).sqrt()",
                 "1.0/0.0", "other(x)", "x.__class__", "x**2", "1e900"):
        bad = text.rsplit("\n", 2)[0] + "\n" + expr + "\n}"
        result = assess(c, samples[0], bad)
        require(not result["exact"], "accepted invalid control")
        invalid.append(result)
    require(invalid[0]["sign_errors"] and invalid[1]["sign_errors"], "missed interior errors")
    require(invalid[0]["worst"] > 0.1 and invalid[1]["worst"] > 0.1, "missed metric errors")
    f = assess(c, samples[0], "```rust\n" + text + "\n```")
    require(not f["exact"] and f["fence_only_exact"], "fence handling")
    return len(invalid)


def run(seed, test):
    cases = fixture(seed)
    samples = [probes(c, seed+i) for i,c in enumerate(cases)]
    times = []
    for _ in range(7):
        start = time.perf_counter()
        fixed = [lower(c["text"]) for c in cases]
        times.append(1000*(time.perf_counter()-start))
    rows = [assess(c,s,t) for c,s,t in zip(cases,samples,fixed,strict=True)]
    require(all(r["exact"] for r in rows), "fixed lowering mismatch")
    invalid = mechanics(cases, samples, fixed)
    report = dict(experiment="MB159_r009", seed=seed, cases=cases, tolerance=TOL,
                  interpretation="scalar subset only, no native compilation. CSG field values follow SF68 min/max semantics",
                  sha256=hashlib.sha256(json.dumps(cases).encode()).hexdigest(),
                  summary=dict(fixed=summarize(rows)), details=dict(fixed=rows),
                  fixed_cpu_lowering_ms_per_program=statistics.median(times)/len(cases),
                  invalid_controls_rejected=invalid)
    if test:
        return dict(report, verdict="CPU_LOWERING_PASS")
    generated, timing, peak = generate(cases)
    for arm, texts in generated.items():
        rows = [assess(c,s,t) for c,s,t in zip(cases,samples,texts,strict=True)]
        report["details"][arm] = rows
        report["summary"][arm] = dict(summarize(rows),
            amortized_generation_ms=sum(r["batch_ms"] for r in timing[arm])/len(cases))
    pairs = [(a["exact"],b["exact"]) for a,b in zip(report["details"]["direct"],
                                                     report["details"]["demonstrated"], strict=True)]
    gained = sum(b and not a for a,b in pairs)
    lost = sum(a and not b for a,b in pairs)
    passed = report["summary"]["demonstrated"]["exact"] >= 10 and gained > lost
    return dict(report, generation=timing, host=HOST, gpu_peak_bytes=peak,
                gained=gained, lost=lost, verdict="PASS_DEMO" if passed else "FAIL_DEMO")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=159009)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = run(args.seed, args.self_test)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("details","cases")}, indent=2))
