"""Paired 14B MB-179 r002: two direct controls vs integer calculator programs.

Depends on experiment_mb179_verified_math_code.py. Each batch is independently
timed, including tokenization, GPU synchronization, decoding and CPU checking.
Never runs Python supplied by the model. Seed 179 is development, 188 confirmation.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import math
import re
import time
from pathlib import Path
import experiment_mb179_verified_math_code as base

ARMS = ("answer","compact","program")
CAP = 192
BATCH = 8
SYSTEM = {
    "answer": "You produce numerical answers for a spreadsheet. Output exactly one signed decimal integer. No explanation, units, TeX or punctuation.",
    "compact": ("Use a short arithmetic scratchpad, then give the integer. At most three short lines. "
                "Use compact formulas and digits, no words, prose or TeX. Last line must be FINAL: <integer>."),
    "program": ("Translate the question to a compact integer calculator script. Output only code ending print(expr). "
                "Available: integer variables, tuple assignments, if/else, for i in range(...), break, + - * // % **, "
                "bitwise operators, comparisons, and/or/not, abs, min, max, gcd, lcm, isqrt, factorial, comb(n,k), "
                "pow, rev(n) for decimal digit reversal. All are built in. No strings, lists, imports, functions, "
                "recursion or attributes. Use scalar variables even for a stack. Prefer formulas to enumeration.")
}
SUFFIX = {
    "answer":"Return just the integer.",
    "compact":"Use <=2 lines of arithmetic. Finish with FINAL: <integer>.",
    "program":"Use the calculator language only. End with print(expr).",
}
EXAMPLES = (
    ("An invoice has 24 items at 13 cents and a 37 cent rebate. Net cents?",
     "275", "24*13=312\n312-37=275\nFINAL: 275","print(24*13-37)"),
    ("How many different teams of 3 people can be chosen from 8 people?",
     "56","8*7*6//6=56\nFINAL: 56","print(comb(8,3))"),
    ("Start a savings account with 11 units. Triple it and subtract 2 each year for 3 years. Final amount?",
     "271","11*3-2=31\n31*3-2=91; 91*3-2=271\nFINAL: 271",
     "x = 11\nfor i in range(3):\n    x = 3*x - 2\nprint(x)"),
)

def messages(question,arm):
    def user(q):
        return dict(role="user",content=q+"\n"+SUFFIX[arm])
    result = [dict(role="system",content=SYSTEM[arm])]
    for q,*answers in EXAMPLES:
        result += [user(q),dict(role="assistant",content=answers[ARMS.index(arm)])]
    return result+[user(question)]


class StopLoop(Exception):
    pass


class Practical(base.Calculator):
    """Additional integer-only syntax. Loops have per-loop and global AST step bounds."""
    def __init__(self):
        super().__init__()
        self.depth = 0

    def tick(self):
        self.steps += 1
        if self.steps>300000:
            raise base.Invalid("step limit")

    def expression(self,n):
        if isinstance(n,ast.BoolOp):
            self.tick()
            for elem in n.values:
                v = self.expression(elem)
                if bool(v)==isinstance(n.op,ast.Or):
                    return v
            return v
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.Not):
            self.tick()
            return int(not self.expression(n.operand))
        if isinstance(n,ast.Compare):
            self.tick()
            a = self.expression(n.left)
            for op,node in zip(n.ops,n.comparators):
                b = self.expression(node)
                if type(op) not in base.CMP:
                    raise base.Invalid("comparison")
                if not base.CMP[type(op)](a,b):
                    return 0
                a = b
            return 1
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="rev" and len(n.args)==1 and not n.keywords:
            self.tick()
            self.arithmetic += 1
            x = self.expression(n.args[0])
            if x<0:
                raise base.Invalid("negative rev")
            return base.bounded(int(str(x)[::-1]))
        if isinstance(n,ast.Constant) and type(n.value) is bool:
            self.tick()
            return int(n.value)
        return super().expression(n)

    def block(self,statements):
        for n in statements:
            self.tick()
            if (isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Tuple)
                    and isinstance(n.value,ast.Tuple)):
                dst = n.targets[0].elts
                if (not 2<=len(dst)<=4 or len(dst)!=len(n.value.elts) or
                    not all(isinstance(t,ast.Name) for t in dst)):
                    raise base.Invalid("tuple arity")
                values = [self.expression(v) for v in n.value.elts]
                for target,v in zip(dst,values):
                    self.env[target.id] = v
            elif isinstance(n,ast.Break):
                if not self.depth:
                    raise base.Invalid("break outside loop")
                raise StopLoop()
            elif isinstance(n,(ast.While,ast.For)):
                if n.orelse:
                    raise base.Invalid("loop else")
                self.depth += 1
                try:
                    if isinstance(n,ast.For):
                        super().block([n])
                    else:
                        for _ in range(2048):
                            self.tick()
                            if not self.expression(n.test):
                                break
                            self.block(n.body)
                        else:
                            raise base.Invalid("while bound")
                except StopLoop:
                    pass
                finally:
                    self.depth -= 1
            else:
                super().block([n])

    def solve(self,text):
        if len(text)>2048:
            raise base.Invalid("source bound")
        match = re.fullmatch(r"`{3}(?:python|py)?\s*([\s\S]*?)\s*`{3}",text.strip())
        source = (match[1] if match else text).strip()
        tree = ast.parse(source)
        # Check even unreachable branches. No reflection, attributes, containers,
        # nested object evaluation, dynamic calls, IO or arbitrary imports.
        allowed = (ast.Module,ast.Assign,ast.AugAssign,ast.Expr,ast.For,ast.While,ast.Break,
                   ast.If,ast.Name,ast.Load,ast.Store,ast.Constant,ast.Tuple,ast.Call,
                   ast.BoolOp,ast.And,ast.Or,ast.Not,ast.UnaryOp,ast.UAdd,ast.USub,ast.Invert,
                   ast.BinOp,ast.Compare,*base.OPS,*base.CMP)
        names = {*base.FUNCS,"rev","range","print"}
        for n in ast.walk(tree):
            if type(n) not in allowed:
                raise base.Invalid("syntax "+type(n).__name__)
            if isinstance(n,ast.Constant) and type(n.value) not in (int,bool):
                raise base.Invalid("integer only")
            if isinstance(n,ast.Call) and (not isinstance(n.func,ast.Name) or n.func.id not in names or n.keywords):
                raise base.Invalid("unknown call")
            if isinstance(n,ast.Name) and (n.id.startswith("_") or (isinstance(n.ctx,ast.Store) and n.id in names)):
                raise base.Invalid("reserved name")
        return super().solve(source)


def score(text,arm):
    if arm!="program":
        return base.score(text, "direct")
    calc = Practical()
    try:
        value = calc.solve(text)
        error = None
    except (ValueError,ArithmeticError,RecursionError,TypeError,SyntaxError) as exc:
        value,error = None,type(exc).__name__+": "+str(exc)[:90]
    return dict(parsed=value,error=error,operations=calc.arithmetic,steps=calc.steps)


def batches(seed):
    suite = base.suite(seed)
    if seed==188:
        seen = {r["question"] for r in base.suite(179)}
        if any(r["question"] in seen for r in suite):
            raise RuntimeError("duplicate prompt from pilot")
    for i in range(0,len(suite),BATCH):
        k = i//BATCH%3
        for arm in ARMS[k:]+ARMS[:k]:
            yield arm,suite[i:i+BATCH]


def summarize(rows,batch_stats):
    stats = {}
    for arm in ARMS:
        records = [r for r in rows if r["arm"]==arm]
        elapsed = math.fsum(b["wall_s"] for b in batch_stats if b["arm"]==arm)
        hits = sum(r["passed"] for r in records)
        stats[arm] = dict(n=len(records),hits=hits,valid=sum(r["parsed"] is not None and not r["truncated"] for r in records),
                          truncated=sum(r["truncated"] for r in records),wall_s=elapsed,
                          batch_seconds_per_correct=elapsed/hits if hits else None,
                          tokens=sum(r["tokens"] for r in records))
    table = {(r["id"],r["arm"]):r for r in rows}
    synth = [r for r in rows if r["arm"]=="program"]
    stats["program_nonliteral_hits"] = sum(r["passed"] and r["operations"]>0 for r in synth)
    stats["families"] = {family:{a:sum(r["passed"] for r in rows if r["family"]==family and r["arm"]==a)
                                  for a in ARMS} for family in sorted(set(r["family"] for r in rows))}
    stats["paired"] = {}
    for control in ARMS[:2]:
        pairs = [(r["passed"],table[r["id"],control]["passed"]) for r in synth if (r["id"],control) in table]
        wins, losses = pairs.count((True,False)), pairs.count((False,True))
        n = wins+losses
        p = sum(math.comb(n,j) for j in range(wins,n+1))/2**n
        stats["paired"][control] = dict(wins=wins,losses=losses,one_sided_p=p)
    return stats


def gate(stats,seed):
    if any(stats[a]["n"]!=72 or stats[a]["valid"]<58 for a in ARMS):
        return "INCONCLUSIVE_FORMAT"
    quality = (stats["program_nonliteral_hits"]>=36 and all(
        x["wins"]-x["losses"]>=8 and x["one_sided_p"]<.025 for x in stats["paired"].values()))
    return ("CONFIRMED_QUALITY" if seed==188 else "PILOT_QUALITY") if quality else "KILL"


def verify(receipt):
    plan = list(batches(receipt["seed"]))
    rows, stats = receipt["rows"],receipt["batches"]
    if len(plan)!=len(stats) or len(rows)!=len(plan)*BATCH:
        raise ValueError("missing batch")
    for i,(arm,cases) in enumerate(plan):
        batch = stats[i]
        if batch["arm"]!=arm or not 0<batch["gpu_call_s"]<=batch["wall_s"]<math.inf:
            raise ValueError("timing or arm mismatch")
        for case,row in zip(cases,rows[i*BATCH:(i+1)*BATCH],strict=True):
            fields = score(row["text"],arm)
            correct = fields["parsed"]==case["expected"] and not row["truncated"]
            expected = {**case,**fields,"arm":arm,"passed":correct,"batch":i}
            if (any(row[k]!=v for k,v in expected.items()) or not 0<row["tokens"]<=CAP or
                (row["truncated"] and row["tokens"]!=CAP)):
                raise ValueError(f"invalid row {case['id']} {arm}")
    summary = summarize(rows,stats)
    if summary!=receipt["summary"] or gate(summary,receipt["seed"])!=receipt["verdict"]:
        raise ValueError("gate mismatch")
    print("PASS 216 ordered rows, 27 batch timings, independent keys, rescoring and paired gates")


def self_test():
    for _,answer,compact,program in EXAMPLES:
        assert score(answer,"answer")["parsed"]==score(compact,"compact")["parsed"]==score(program,"program")["parsed"]
    for code,want in [
        ("x=212\nwhile True:\n if x%7==3 and x%19==15:\n  break\n x+=1\nprint(x)",262),
        ("a,b=1,3\nfor i in range(2,9):\n a,b=b,3*b+3*a\nprint(b)",35316),
        ("x=0\nfor i in range(1,587):\n if (i%5==0 or i%9==0) and i%7!=0:\n  x+=1\nprint(x)",145),
        ("print(rev(304032)*304032%199)",167),
        ("for i in range(90):\n if 4<i<9: break\nprint(i)",5),
        ("print(not 0 or 1//0)",1),
        ("print(comb(8,3))",56),
        ("print((7^19)<<3)",160),
    ]:
        result = score(code,"program")
        assert result["parsed"]==want,(code,result)
    for bad in ("__import__('os')", "print((1).__class__)", "print(2**(2**128))", "print(1<<99999)",
                "import math\nprint(3)", "while True: pass\nprint(1)", "while 1:\n x=4\nprint(1)",
                "if False:\n open(4)\nprint(1)", "pow(2,99999999999)", "break\nprint(0)",
                "print(factorial(30000))", "print([1]*9999999)", "print(eval('3'))",
                "print((lambda:4)())", "print(2/3)", "print(1e9)", "print('a'*10000)",
                "print(1//0)", "print(rev(-2))", "print((2,4))", "print=4\nprint(2)",
                "a,b=1,2,3\nprint(a)", "for x in range(2000):\n for y in range(2000):\n  n=0\nprint(n)"):
        assert score(bad,"program")["parsed"] is None,bad
    for seed in (179,188):
        rows,stats=[],[]
        for i,(arm,cases) in enumerate(batches(seed)):
            stats.append(dict(arm=arm,gpu_call_s=.1,wall_s=.2))
            for case in cases:
                text = f'print({case["expected"]}+0)' if arm=="program" else str(case["expected"]+1)
                rows.append(dict(**case,arm=arm,text=text,batch=i,tokens=4,passed=arm=="program",truncated=False,**score(text,arm)))
        summary = summarize(rows,stats)
        verdict = gate(summary,seed)
        assert verdict==("PILOT_QUALITY" if seed==179 else "CONFIRMED_QUALITY")
        verify(dict(seed=seed,rows=rows,batches=stats,summary=summary,verdict=verdict))
        summary["program"]["valid"]=57
        assert gate(summary,seed)=="INCONCLUSIVE_FORMAT"
    print("PASS practical calculator syntax, hostile inputs, budget limits, controls, disjoint confirmation")


def run(seed,path):
    import torch
    import transformers
    torch.manual_seed(seed)
    tok = transformers.AutoTokenizer.from_pretrained(base.MODEL,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(base.MODEL,dtype=torch.bfloat16).cuda().eval()
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos,(list,tuple)) else [eos]
    rows,stats = [],[]
    receipt = dict(experiment="MB179_r002",seed=seed,model=base.MODEL,torch=torch.__version__,
                   transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),dtype=str(model.dtype),
                   revision=getattr(model.config,"_commit_hash",None) or tok.init_kwargs.get("_commit_hash"),
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   base_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
                   cap=CAP,batch_size=BATCH,systems=SYSTEM,user_suffix=SUFFIX,examples=EXAMPLES,
                   gate="All arms >=58/72 valid. >=36 arithmetic program hits. >=8 net wins and exact paired one-sided p<.025 against each control. Seed 179 development only.",
                   timing="Batched throughput only. Wall includes prompt rendering, tokenization, synchronization, generation, decoding and checking. File I/O excluded.",
                   rows=rows,batches=stats,verdict="INCOMPLETE")
    print(receipt,flush=True)

    @torch.inference_mode()
    def predict(arm,cases,index,warm=False):
        torch.cuda.synchronize()
        start = time.perf_counter()
        prompts = [tok.apply_chat_template(messages(c["question"],arm),tokenize=False,add_generation_prompt=True) for c in cases]
        inputs = tok(prompts,padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
        width = inputs.input_ids.shape[1]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        generated = model.generate(**inputs,max_new_tokens=8 if warm else CAP,use_cache=True,do_sample=False,
                                   pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        call = time.perf_counter()-t0
        if warm:
            return
        tokens = generated[:,width:].tolist()
        lengths = inputs.attention_mask.sum(1).tolist()
        for case,ids,n in zip(cases,tokens,lengths,strict=True):
            stop = next((j+1 for j,t in enumerate(ids) if t in stops),None)
            actual = ids[:stop]
            text = tok.decode(actual,skip_special_tokens=True)
            parsed = score(text,arm)
            truncated = stop is None and len(actual)==CAP
            rows.append(dict(**case,arm=arm,batch=index,text=text,tokens=len(actual),prompt_tokens=n,
                             truncated=truncated,passed=parsed["parsed"]==case["expected"] and not truncated,**parsed))
        wall = time.perf_counter()-start
        stats.append(dict(arm=arm,wall_s=wall,gpu_call_s=call,padded_input=width,padded_output=len(tokens[0])))
        print(index,arm,"hits",sum(r["passed"] for r in rows[-BATCH:]),"valid",
              sum(r["parsed"] is not None and not r["truncated"] for r in rows[-BATCH:]),round(wall,3),flush=True)

    plan = list(batches(seed))
    for arm in ARMS:
        predict(arm,[dict(question="Find the difference between 73 and 12.")] * BATCH,-1,True)
    for i,(arm,cases) in enumerate(plan):
        predict(arm,cases,i)
        receipt["summary"] = summarize(rows,stats)
        base.save(path,receipt)
    receipt["verdict"] = gate(receipt["summary"],seed)
    verify(receipt)
    base.save(path,receipt)
    print(receipt["verdict"],receipt["summary"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=179)
    parser.add_argument("--out",type=Path,default=Path("/tmp/mb179_r002.json"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--verify",type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.verify:
        verify(json.loads(args.verify.read_text()))
    else:
        run(args.seed,args.out)
