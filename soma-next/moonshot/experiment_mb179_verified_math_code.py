"""MB-179: paired direct numeric reasoning vs bounded integer programs.

Each answer is computed by two independent algorithms before loading the GPU.
No generated code is compiled to bytecode, evaluated by Python, or run in a shell.
The receipt is a complete JSON document replaced after each example.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import operator
import os
import random
import re
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Coder-14B-Instruct"
ARMS = ("direct", "program")
CAP = 192
REPS = 6
DIRECT = """Solve the problem yourself. You may write brief calculations.
Finish with the signed decimal integer alone on the last line. No code or units.
Keep the entire response under 150 tokens."""
PROGRAM = """Write a short Python integer calculation. A calculator will evaluate it.
Output code only, no prose or imports. Use integer literals, variables, assignments,
+= -= *=, + - * // % ** & | ^ << >>, comparisons, if/else, and for i in range(...).
Functions available directly: abs, min, max, gcd, lcm, comb, factorial, isqrt, pow.
No lists, functions, strings, attributes, input, or while. End with print(integer_expression).
Keep the entire response under 150 tokens."""
EXAMPLES = [
    ("Each box costs 17 cents. Buy 8 with a 5 cent coupon applied once. Cost in cents?",
     "17 * 8 - 5 = 131\n131", "print(17 * 8 - 5)"),
    ("What is the product of the integers 3 through 6?",
     "3 * 4 * 5 * 6 = 360\n360", "p = 1\nfor i in range(3, 7):\n    p *= i\nprint(p)"),
]


def messages(question, arm):
    result = [dict(role="system", content=DIRECT if arm == "direct" else PROGRAM)]
    for prompt, direct, program in EXAMPLES:
        result.extend([dict(role="user", content=prompt),
                       dict(role="assistant", content=direct if arm == "direct" else program)])
    return result + [dict(role="user", content=question)]


def suite(seed):
    """Return (family, prompt, first key, independent check), shuffled within each replicate."""
    rng = random.Random(seed)
    draw = rng.randint
    seen = set()
    rows = []
    for rep in range(REPS):
        cases = []

        def add(family, prompt, a, b):
            if type(a) is not int or type(b) is not int or a != b:
                raise ValueError(f"oracle disagreement {family}: {a} vs {b}")
            if prompt in seen:
                raise ValueError("repeated instance")
            seen.add(prompt)
            cases.append(dict(id=f"{family}_{rep}", family=family, question=prompt, expected=a, check=b))

        # Polynomial closed form vs direct summation.
        a, step, count = draw(4, 29), draw(2, 9), 20+rep*8+draw(0, 7)
        closed = count*a*a + a*step*count*(count-1) + step**2*count*(count-1)*(2*count-1)//6
        add("squares", f"Sum the squares of the first {count} terms of the arithmetic progression starting at {a} with common difference {step}.",
            closed, sum((a+i*step)**2 for i in range(count)))

        # CRT with modular inverse vs exhaustive search.
        p, q = rng.sample([7, 11, 13, 17, 19, 23, 29], 2)
        a, b, low = draw(1,p-1), draw(1,q-1), 200+rep*180+draw(0,179)
        base = a+p*((b-a)*pow(p,-1,q) % q)
        add("crt", f"Find the least integer x >= {low} such that x mod {p} = {a} and x mod {q} = {b}.",
            base + ((low-base+p*q-1)//(p*q))*p*q,
            next(x for x in range(low,low+p*q) if x%p == a and x%q == b))

        # Combinatorics vs grid dynamic programming.
        w, h = 7+rep, draw(5,11)
        u, v = draw(1,w-1), draw(1,h-1)
        dp = [[0]*(h+1) for _ in range(w+1)]
        dp[0][0] = 1
        for i in range(w+1):
            for j in range(h+1):
                if (i,j) not in [(0,0),(u,v)]:
                    dp[i][j] = (dp[i-1][j] if i else 0) + (dp[i][j-1] if j else 0)
        add("paths", f"Count paths from (0,0) to ({w},{h}) using unit right/up moves that never visit ({u},{v}).",
            math.comb(w+h,w)-math.comb(u+v,u)*math.comb(w+h-u-v,w-u), dp[w][h])

        # Coin-change DP vs enumeration.
        a, b, amount = draw(3,7), draw(9,16), 60+rep*13+draw(0,12)
        ways = [1]+[0]*amount
        for coin in (1,a,b):
            for i in range(coin,amount+1):
                ways[i] += ways[i-coin]
        add("coins", f"How many unordered combinations of coins worth 1, {a}, or {b} cents total exactly {amount} cents? Unlimited copies of each.",
            ways[-1], sum(1 for x in range(amount//a+1) for y in range(amount//b+1) if x*a+y*b<=amount))

        # Inclusion-exclusion vs explicit selection.
        a,b,c = rng.sample([3,4,5,7,9,11,13],3)
        upper = 400+rep*200+draw(0,199)
        add("divisibility", f"Count the integers from 1 through {upper} divisible by {a} or {b} (inclusive or) but not by {c}.",
            upper//a+upper//b-upper//math.lcm(a,b)-upper//math.lcm(a,c)-upper//math.lcm(b,c)+upper//math.lcm(a,b,c),
            sum((n%a==0 or n%b==0) and n%c!=0 for n in range(1,upper+1)))

        # Labeled arrangements vs bit-pattern enumeration.
        n, k = 11+rep, draw(3,6)
        add("bits", f"How many {n}-bit strings contain exactly {k} ones with no two adjacent ones? Leading zeros allowed.",
            math.comb(n-k+1,k), sum(x.bit_count()==k and (x&(x>>1))==0 for x in range(1<<n)))

        # Weighted modular sum vs iterative accumulator.
        x, factor, start, stop, mod = draw(11,94), draw(3,19), draw(1,5), 12+rep, draw(101,499)
        z = x
        for i in range(start,stop+1):
            z = (factor*z+i*i)%mod
        add("checksum", f"Trace this integer code. x={x}; for i from {start} through {stop} inclusive, set x=({factor}*x+i*i) % {mod}. Return final x.",
            z, (x*factor**(stop-start+1)+sum(i*i*factor**(stop-i) for i in range(start,stop+1)))%mod)

        # Integer operations vs bit-string manipulation.
        x, y, shift = draw(1024,65535), draw(1000,65535), 2+rep
        bits = "".join("0" if s==t else "1" for s,t in zip(f"{x:016b}",f"{y:016b}"))
        z = x^y
        add("rotate", f"XOR {x} with {y}, then rotate that unsigned 16-bit word LEFT by {shift} bits (wrap around). Give the unsigned decimal result.",
            ((z<<shift)|(z>>(16-shift)))&65535, int(bits[shift:]+bits[:shift],2))

        # Fibonacci-like recurrence vs binomial expansion for weighted tilings.
        a,b,n = draw(2,8),draw(2,6),8+rep
        old, current = 1,a
        for _ in range(2,n+1):
            old,current = current,a*current+b*old
        add("recurrence", f"Let f(0)=1, f(1)={a}, and f(i)={a}*f(i-1)+{b}*f(i-2) for i>=2. Compute f({n}).",
            current, sum(math.comb(n-j,j)*a**(n-2*j)*b**j for j in range(n//2+1)))

        # Sum over digits vs congruence under decimal reversal.
        x = draw(100000,999999)+rep*1000000
        value, rev = x,0
        while value:
            value,digit = divmod(value,10)
            rev = rev*10+digit
        modulus = draw(117,697)
        add("digits", f"Reverse the decimal digits of {x}, dropping any leading zeros of the reversed number. Multiply the result by {x} and take the remainder modulo {modulus}.",
            rev*x%modulus, int(str(x)[::-1])*x%modulus)

        # Floor sum vs nested iteration.
        a,b,n = draw(2,8),draw(3,10),60+rep*10+draw(0,9)
        add("pairs", f"Count ordered pairs of nonnegative integers (x,y) satisfying {a}*x+{b}*y <= {n}.",
            sum(1+(n-a*x)//b for x in range(n//a+1)), sum(a*x+b*y<=n for x in range(n+1) for y in range(n+1)))

        # Unrolled dot product vs simulated stack.
        x, y, z, t = draw(11,47),draw(13,58),draw(23,83),20+rep
        stack = []
        for item in [x,y,"MUL",z,"SUB","DUP",t,"ADD","MUL"]:
            if type(item) is int:
                stack.append(item)
            elif item == "DUP":
                stack.append(stack[-1])
            else:
                right, left = stack.pop(),stack.pop()
                stack.append({"ADD": operator.add,"MUL": operator.mul,"SUB": operator.sub}[item](left,right))
        add("stack", f"Stack starts empty. PUSH {x}, PUSH {y}, MUL, PUSH {z}, SUB, DUP, PUSH {t}, ADD, MUL. SUB pushes second minus top. DUP duplicates top. Return final top.",
            stack[0], (x*y-z)*(x*y-z+t))

        rng.shuffle(cases)
        rows.extend(cases)
    return rows


class Invalid(ValueError):
    pass


OPS = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.FloorDiv:operator.floordiv,
       ast.Mod:operator.mod, ast.BitAnd:operator.and_, ast.BitOr:operator.or_, ast.BitXor:operator.xor,
       ast.LShift:operator.lshift, ast.RShift:operator.rshift, ast.Pow:operator.pow}
CMP = {ast.Eq:operator.eq, ast.NotEq:operator.ne, ast.Lt:operator.lt, ast.Gt:operator.gt,
       ast.LtE:operator.le, ast.GtE:operator.ge}
FUNCS = dict(abs=abs, min=min, max=max, gcd=math.gcd, lcm=math.lcm, comb=math.comb,
             factorial=math.factorial, isqrt=math.isqrt, pow=pow)


def bounded(x):
    if type(x) is not int or x.bit_length()>512:
        raise Invalid("integer bound")
    return x


def binary(op, a, b):
    if op not in OPS:
        raise Invalid("operator")
    if op in (ast.Pow,ast.LShift,ast.RShift) and not 0<=b<=128:
        raise Invalid("exponent or shift")
    return bounded(OPS[op](a,b))


class Calculator:
    """Walk a small integer AST with no object access, imports, compiled code or user calls."""
    def __init__(self):
        self.env = {}
        self.steps = 0
        self.arithmetic = 0

    def tick(self):
        self.steps += 1
        if self.steps > 100000:
            raise Invalid("step limit")

    def expression(self, node):
        self.tick()
        if isinstance(node, ast.Constant):
            return bounded(node.value)
        if isinstance(node, ast.Name) and node.id in self.env:
            return self.env[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub, ast.Invert):
            op = {ast.UAdd:operator.pos, ast.USub:operator.neg, ast.Invert:operator.invert}[type(node.op)]
            return bounded(op(self.expression(node.operand)))
        if isinstance(node, ast.BinOp):
            self.arithmetic += 1
            return binary(type(node.op), self.expression(node.left), self.expression(node.right))
        if isinstance(node, ast.Compare) and len(node.ops)==1 and type(node.ops[0]) in CMP:
            return int(CMP[type(node.ops[0])](self.expression(node.left), self.expression(node.comparators[0])))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name not in FUNCS or not 1<=len(node.args)<=8:
                raise Invalid("function")
            args = [self.expression(arg) for arg in node.args]
            if name in ("comb","factorial") and not all(0<=v<=200 for v in args):
                raise Invalid("factorial bound")
            if name=="pow" and (len(args) not in (2,3) or not 0<=args[1]<=128):
                raise Invalid("pow bound")
            self.arithmetic += 1
            return bounded(FUNCS[name](*args))
        raise Invalid("unsupported expression")

    def block(self, statements):
        for n in statements:
            self.tick()
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
                self.env[n.targets[0].id] = self.expression(n.value)
            elif isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Name) and n.target.id in self.env:
                self.arithmetic += 1
                self.env[n.target.id] = binary(type(n.op),self.env[n.target.id],self.expression(n.value))
            elif isinstance(n,ast.If):
                self.block(n.body if self.expression(n.test) else n.orelse)
            elif (isinstance(n,ast.For) and isinstance(n.target,ast.Name) and not n.orelse
                  and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name)
                  and n.iter.func.id=="range" and not n.iter.keywords and 1<=len(n.iter.args)<=3):
                it = range(*(self.expression(arg) for arg in n.iter.args))
                if len(it)>2048:
                    raise Invalid("range bound")
                for i in it:
                    self.tick()
                    self.env[n.target.id] = bounded(i)
                    self.block(n.body)
            else:
                raise Invalid("unsupported statement")

    def solve(self, text):
        if len(text)>2048:
            raise Invalid("source bound")
        fence = re.fullmatch(r"`{3}(?:python|py)?\s*([\s\S]*?)\s*`{3}", text.strip())
        tree = ast.parse((fence[1] if fence else text).strip())
        if not tree.body or sum(1 for _ in ast.walk(tree))>240:
            raise Invalid("AST size")
        tail = tree.body[-1]
        if not isinstance(tail,ast.Expr):
            raise Invalid("missing output")
        self.block(tree.body[:-1])
        value = tail.value
        if isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=="print":
            if len(value.args)!=1 or value.keywords:
                raise Invalid("print arity")
            value = value.args[0]
        return self.expression(value)


def score(text, arm):
    if arm=="direct":
        last = text.strip().splitlines()[-1].strip() if text.strip() else ""
        pattern = r"(?i)(?:(?:final(?: answer)?|answer)\s*[:=]\s*)?([+-]?(?:[0-9]{1,20}|[0-9]{1,3}(?:,[0-9]{3}){1,5}))\.?"
        m = re.fullmatch(pattern,last)
        return dict(parsed=int(m[1].replace(",","")) if m else None,error=None if m else "final line")
    calc = Calculator()
    try:
        result = calc.solve(text)
        return dict(parsed=result, error=None, operations=calc.arithmetic, steps=calc.steps)
    except (ValueError, TypeError, ArithmeticError, SyntaxError, RecursionError) as exc:
        return dict(parsed=None, error=f"{type(exc).__name__}: {str(exc)[:90]}", steps=calc.steps)


def summarize(rows):
    totals = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"]==arm]
        hits = sum(r["passed"] for r in subset)
        elapsed = math.fsum(r["seconds"] for r in subset)
        totals[arm] = dict(n=len(subset), hits=hits, valid=sum(r["parsed"] is not None for r in subset),
                           truncated=sum(r["truncated"] for r in subset), seconds=elapsed,
                           tokens=sum(r["tokens"] for r in subset), seconds_per_correct=elapsed/hits if hits else None)
    by_id = {(r["id"], r["arm"]):r for r in rows}
    wins = losses = 0
    families = {}
    for r in rows:
        if r["arm"]!="direct" or (r["id"],"program") not in by_id:
            continue
        p = by_id[r["id"],"program"]
        wins += p["passed"] and not r["passed"]
        losses += r["passed"] and not p["passed"]
        f = families.setdefault(r["family"],dict(n=0,direct=0,program=0))
        f["n"] += 1
        f["direct"] += r["passed"]
        f["program"] += p["passed"]
    n = wins+losses
    one_sided = sum(math.comb(n,k) for k in range(wins,n+1))/2**n
    totals.update(wins=wins, losses=losses, paired_one_sided_p=one_sided, families=families,
                  program_hits_with_arithmetic=sum(r["passed"] and r.get("operations",0)>0 for r in rows))
    return totals


def verdict(summary):
    d,p = (summary[a] for a in ARMS)
    if any(a["n"]!=12*REPS or a["valid"]<.8*a["n"] for a in (d,p)):
        return "INCONCLUSIVE"
    if p["hits"]-d["hits"]>=8 and summary["paired_one_sided_p"]<.05:
        return "KEEP_QUALITY"
    return "KILL"


def save(path, receipt):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
    os.replace(tmp,path)


def order(cases):
    # Each family has three direct-first and three program-first instances.
    for case in cases:
        rep = int(case["id"].split("_")[-1])
        family_flip = sum(case["family"].encode())%2
        for arm in (ARMS if (rep+family_flip)%2 else ARMS[::-1]):
            yield case, arm


def verify(receipt):
    cases = suite(receipt["seed"])
    sequence = list(order(cases))
    rows = receipt["rows"]
    if len(sequence)!=len(rows):
        raise ValueError("incomplete pairs")
    for (case,arm), row in zip(sequence,rows):
        parsed = score(row["text"],arm)
        if (row["arm"]!=arm or any(row[k]!=v for k,v in case.items()) or
            any(row.get(k)!=v for k,v in parsed.items()) or
            row["passed"]!=(parsed["parsed"]==case["expected"] and not row["truncated"]) or
            not 0<row["tokens"]<=CAP or not math.isfinite(row["seconds"]) or row["seconds"]<=0):
            raise ValueError(f"invalid row: {case['id']} {arm}")
    summary = summarize(rows)
    if receipt["summary"]!=summary or receipt["verdict"]!=verdict(summary):
        raise ValueError("summary mismatch")
    print("PASS 144 ordered rows, paired gates, independent keys and rescoring", flush=True)


def self_test(seed):
    cases = suite(seed)
    assert len(cases)==72 and len({q["family"] for q in cases})==12
    assert len({q["question"] for q in cases})==72 and not {x[0] for x in EXAMPLES}&{q["question"] for q in cases}
    assert cases==suite(seed)
    for _,d,p in EXAMPLES:
        assert score(d,"direct")["parsed"]==score(p,"program")["parsed"]!=None
    for code,want in [("print(-7 // 3)",-3),("print(comb(8, 2) + gcd(36,21))",31),
                      ("x=0\nfor i in range(10):\n if i%2==0:\n  x+=i\nprint(x)",20),
                      ("print((47^18)<<2)",(47^18)<<2), ("print(pow(7,11,13))",pow(7,11,13))]:
        assert score(code,"program")["parsed"]==want
    for code in ("import sys\nprint(1)", "print((1).__class__)", "open('x')", "exec('pass')",
                 "1/2", "2**100000", "pow(2,1000000000)", "factorial(500000)", "while True: pass\n1",
                 "sum([1])", "for i in range(3000):\n x=1\nprint(1)", "True", "1//0", "1<<-1",
                 "for i in range(1000):\n for j in range(1000):\n  v=1\n1"):
        assert score(code,"program")["parsed"] is None, code
    for bad in ("1.4","answer 14 apples","2 + 3","", "12,34"):
        assert score(bad,"direct")["parsed"] is None
    rows = []
    for case, arm in order(cases):
        text = str(case["expected"]) if arm=="direct" else f'print({case["expected"]}+0)'
        rows.append(dict(**case,arm=arm,text=text,**score(text,arm),seconds=.1,tokens=4,passed=True,truncated=False))
    summary = summarize(rows)
    assert verdict(summary)=="KILL"
    verify(dict(seed=seed,rows=rows,summary=summary,verdict="KILL"))
    for row in [r for r in rows if r["arm"]=="direct"][:10]:
        row["passed"] = False
    assert verdict(summarize(rows))=="KEEP_QUALITY"
    assert verdict(summarize(rows[:-1]))=="INCONCLUSIVE"
    print("PASS dual oracles, parser, bounded AST, rejected expressions, format and quality gates")


def run(seed, path):
    import torch
    import transformers
    cases = suite(seed)
    torch.manual_seed(seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL)
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).cuda().eval()
    eos = model.generation_config.eos_token_id
    stop = eos if isinstance(eos,(tuple,list)) else [eos]
    rows = []
    receipt = dict(experiment="MB-179", model=MODEL, seed=seed, max_new_tokens=CAP,
                   direct_system=DIRECT, program_system=PROGRAM, examples=EXAMPLES,
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   suite_sha256=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest(),
                   revision=getattr(model.config,"_commit_hash",None) or tokenizer.init_kwargs.get("_commit_hash"),
                   gpu=torch.cuda.get_device_name(), dtype=str(model.dtype), torch=torch.__version__,
                   transformers=transformers.__version__, do_sample=False, rows=rows,
                   gate=">=80% parsed each, >=8 net wins and one-sided exact paired p<0.05. Quality only. Truncated fails.",
                   timing="synchronized generation plus detokenization and scoring; prompt tokenization excluded",
                   verdict="INCOMPLETE")

    @torch.inference_mode()
    def generate(question, arm):
        prompt = tokenizer.apply_chat_template(messages(question,arm),tokenize=False,add_generation_prompt=True)
        inputs = tokenizer(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
        n = inputs.input_ids.shape[1]
        torch.cuda.synchronize()
        start = time.perf_counter()
        generated = model.generate(**inputs,max_new_tokens=CAP,do_sample=False,use_cache=True,
                                   pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        generation_s = time.perf_counter()-start
        ids = generated[0,n:].tolist()
        text = tokenizer.decode(ids,skip_special_tokens=True)
        result = score(text,arm)
        elapsed = time.perf_counter()-start
        return dict(arm=arm,text=text,prompt_tokens=n,tokens=len(ids),truncated=len(ids)==CAP and ids[-1] not in stop,
                    generation_s=generation_s,seconds=elapsed,**result)

    print("MB-179",receipt["gpu"],receipt["gate"],flush=True)
    for arm in ARMS:
        generate("Compute 81 minus 26.", arm)
    for case,arm in order(cases):
        row = generate(case["question"],arm)
        row.update(case, passed=row["parsed"]==case["expected"] and not row["truncated"])
        rows.append(row)
        receipt["summary"] = summarize(rows)
        save(path, receipt)
        print(len(rows), case["id"], arm, row["passed"], row["parsed"], row["error"],
              row["tokens"], round(row["seconds"],3),flush=True)
    receipt["verdict"] = verdict(receipt["summary"])
    verify(receipt)
    save(path, receipt)
    print(json.dumps(receipt["summary"]),receipt["verdict"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=179)
    parser.add_argument("--out", type=Path, default=Path("/tmp/mb179_results.json"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test(args.seed)
    elif args.verify:
        verify(json.loads(args.verify.read_text()))
    else:
        run(args.seed,args.out)
