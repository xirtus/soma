"""MB179 r003: r002 prompts, generation, gates and held-out suite unchanged.

Adds bounded scalar sums and a private stack of integers, with no object dispatch.
Requires experiment_mb179_r002_practical.py and experiment_mb179_verified_math_code.py.
Use --rescore PILOT --out PATH for seed 179 only. Offline timings remain r002.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import math
import re
import time
from pathlib import Path

import experiment_mb179_r002_practical as pilot
from experiment_mb179_r002_practical import (
    ARMS,BATCH,CAP,EXAMPLES,SUFFIX,SYSTEM,base,batches,gate,messages,summarize,
)

PILOT_HASH = "0e5a1ed12014fd6c1e214c55c3aae141ea5a57baeb1786d5ba95f0bc13b5bc3a"
BASE_HASH = "c92e346bcad685758c9166e11b6b184b9458a15079f5d6057dbb88ae15af89c1"


def frozen():
    for mod,want in ((pilot,PILOT_HASH),(base,BASE_HASH)):
        if hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()!=want:
            raise ValueError(f"frozen dependency mismatch: {mod.__name__}")


def require(ok,why):
    if not ok:
        raise base.Invalid(why)


def name(n,value):
    return isinstance(n,ast.Name) and n.id==value


class Bounded(pilot.Practical):
    """Integer interpreter. Never executes generated source or dispatches model-provided attributes."""
    def __init__(self):
        super().__init__()
        self.stack = []
        self.active = False
        self.visits = 0
        self.in_sum = False
        self.sum_steps = 0

    def tick(self):
        self.steps += 1
        self.sum_steps += self.in_sum
        require(self.steps-self.sum_steps<=300000 and self.sum_steps<=1200000,"step limit")

    def sum_of(self,gen):
        require(not self.in_sum and isinstance(gen,(ast.ListComp,ast.GeneratorExp)),"sum form")
        require(1<=len(gen.generators)<=3,"generator count")
        saved = self.env.copy()
        self.in_sum = True
        total = 0

        def reduce_at(i):
            nonlocal total
            if i==len(gen.generators):
                total = base.bounded(total+self.expression(gen.elt))
                self.arithmetic += 1
                return
            clause = gen.generators[i]
            it = clause.iter
            require(not clause.is_async and isinstance(clause.target,ast.Name) and
                    isinstance(it,ast.Call) and name(it.func,"range") and 1<=len(it.args)<=3,"sum range")
            seq = range(*(self.expression(v) for v in it.args))
            require(len(seq)<=2048,"range bound")
            for val in seq:
                self.tick()
                self.visits += 1
                require(self.visits<=100000,"iteration bound")
                self.env[clause.target.id] = base.bounded(val)
                if all(self.expression(test) for test in clause.ifs):
                    reduce_at(i+1)
        try:
            reduce_at(0)
            return total
        finally:
            self.env = saved
            self.in_sum = False

    def index(self,n):
        require(self.active and not self.in_sum and name(n.value,"stack"),"stack index")
        index = self.expression(n.slice)
        require(-len(self.stack)<=index<len(self.stack),"stack index out of range")
        return index

    def expression(self,n):
        if isinstance(n,ast.Call):
            if name(n.func,"sum"):
                require(len(n.args)==1,"sum arity")
                return self.sum_of(n.args[0])
            if isinstance(n.func,ast.Attribute):
                self.tick()
                require(self.active and not self.in_sum and n.func.attr=="pop" and not n.args and
                        name(n.func.value,"stack") and self.stack,"stack pop")
                return self.stack.pop()
        if isinstance(n,ast.Subscript):
            self.tick()
            return self.stack[self.index(n)]
        return super().expression(n)

    def block(self,statements):
        for n in statements:
            self.tick()
            if isinstance(n,ast.Assign) and len(n.targets)==1 and name(n.targets[0],"stack"):
                require(isinstance(n.value,ast.List) and not n.value.elts,"empty stack only")
                self.active = True
                self.stack.clear()
            elif isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute):
                call = n.value
                require(self.active and name(call.func.value,"stack") and call.func.attr=="append"
                        and len(call.args)==1,"stack append")
                value = base.bounded(self.expression(call.args[0]))
                require(len(self.stack)<64,"stack overflow")
                self.stack.append(value)
            elif isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Subscript):
                # Python rereads the signed index at store time, after RHS side effects.
                index = self.index(n.target)
                before = self.stack[index]
                value = base.binary(type(n.op),before,self.expression(n.value))
                require(-len(self.stack)<=index<len(self.stack),"stack store out of range")
                self.stack[index] = value
                self.arithmetic += 1
            else:
                super().block([n])

    def solve(self,text):
        require(len(text)<=2048,"source bound")
        match = re.fullmatch(r"`{3}(?:python|py)?\s*([\s\S]*?)\s*`{3}",text.strip())
        source = (match[1] if match else text).strip()
        tree = ast.parse(source)
        require(sum(1 for _ in ast.walk(tree))<=240,"AST size")
        allowed = (ast.Module,ast.Assign,ast.AugAssign,ast.Expr,ast.For,ast.While,ast.Break,
                   ast.If,ast.Name,ast.Load,ast.Store,ast.Constant,ast.Tuple,ast.Call,
                   ast.BoolOp,ast.And,ast.Or,ast.Not,ast.UnaryOp,ast.UAdd,ast.USub,ast.Invert,
                   ast.BinOp,ast.Compare,*base.OPS,*base.CMP,ast.GeneratorExp,ast.ListComp,
                   ast.comprehension,ast.List,ast.Attribute,ast.Subscript)
        functions = {*base.FUNCS,"rev","range","print","sum"}
        parents = {child:node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for n,parent in parents.items():
            require(type(n) in allowed,"unsupported syntax")
            if isinstance(n,ast.Constant):
                require(type(n.value) in (int,bool),"integer only")
            elif isinstance(n,ast.Call):
                require(not n.keywords and (isinstance(n.func,ast.Attribute) or
                        isinstance(n.func,ast.Name) and n.func.id in functions),"unknown function")
            elif isinstance(n,ast.Name):
                require(not n.id.startswith("_") and not (isinstance(n.ctx,ast.Store) and n.id in functions),"reserved")
                if n.id=="stack":
                    require(isinstance(parent,(ast.Attribute,ast.Subscript)) and parent.value is n or
                            isinstance(parent,ast.Assign) and parent.targets==[n] and isinstance(parent.value,ast.List),
                            "stack cannot be a scalar or alias")
            elif isinstance(n,ast.Attribute):
                require(name(n.value,"stack") and n.attr in ("pop","append") and isinstance(parent,ast.Call)
                        and parent.func is n,"attribute")
            elif isinstance(n,ast.Subscript):
                require(name(n.value,"stack"),"subscript")
            elif isinstance(n,ast.List):
                require(not n.elts and isinstance(parent,ast.Assign) and name(parent.targets[0],"stack"),"list")
            elif isinstance(n,(ast.GeneratorExp,ast.ListComp)):
                require(isinstance(parent,ast.Call) and name(parent.func,"sum"),"comprehension")
        # The base solver walks only assignment, loop, arithmetic and final-output
        # nodes, delegating additional syntax to this instance's methods.
        return base.Calculator.solve(self,source)


def score(text,arm):
    if arm!="program":
        return pilot.score(text,arm)
    calc = Bounded()
    try:
        value = calc.solve(text)
        error = None
    except (ValueError,ArithmeticError,RecursionError,TypeError,SyntaxError) as exc:
        value,error = None,type(exc).__name__+": "+str(exc)[:90]
    return dict(parsed=value,error=error,operations=calc.arithmetic,steps=calc.steps)


def verify(receipt):
    frozen()
    if receipt["script_sha256"]!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("r003 source mismatch")
    if (receipt["base_sha256"]!=BASE_HASH or receipt["pilot_sha256"]!=PILOT_HASH
            or receipt["systems"]!=SYSTEM or receipt["user_suffix"]!=SUFFIX
            or json.dumps(receipt["examples"])!=json.dumps(EXAMPLES) or receipt["cap"]!=CAP
            or receipt["batch_size"]!=BATCH or receipt["model"]!=base.MODEL):
        raise ValueError("frozen protocol mismatch")
    if receipt["seed"]==188 and receipt["experiment"]!="MB179_r003":
        raise ValueError("only fresh generations count for confirmation")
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
    receipt = dict(experiment="MB179_r003",pilot_sha256=PILOT_HASH,seed=seed,model=base.MODEL,torch=torch.__version__,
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



def rescore(src,path):
    if src.resolve()==path.resolve():
        raise ValueError("choose separate output")
    original = src.read_bytes()
    receipt = json.loads(original)
    if receipt["seed"]!=179 or receipt["script_sha256"]!=PILOT_HASH or receipt["base_sha256"]!=BASE_HASH:
        raise ValueError("expected original r002 pilot only")
    pilot.verify(receipt)
    receipt.update(experiment="MB179_r003_offline_pilot",pilot_sha256=PILOT_HASH,
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   original_receipt_sha256=hashlib.sha256(original).hexdigest(),
                   timing="Historical r002 batch times only. New interpreter latency excluded. Do not claim offline speedups.")
    changes = []
    for row in receipt["rows"]:
        if row["arm"]!="program":
            continue
        new = score(row["text"],"program")
        if row["parsed"] is not None and new["parsed"]!=row["parsed"]:
            raise ValueError("previously valid program changed: "+row["id"])
        if row["parsed"] is None:
            changes.append(dict(id=row["id"],old_error=row["error"],answer=new["parsed"],error=new["error"]))
        row.update(new,passed=new["parsed"]==row["expected"] and not row["truncated"])
    receipt["pilot_changes"] = changes
    receipt["summary"] = summarize(receipt["rows"],receipt["batches"])
    receipt["verdict"] = gate(receipt["summary"],179)
    verify(receipt)
    base.save(path,receipt)
    print(receipt["verdict"],receipt["summary"]["program"])
    for entry in changes:
        print(entry)


def self_test():
    assert inspect.getsource(run).replace('experiment="MB179_r003",pilot_sha256=PILOT_HASH','experiment="MB179_r002"')==inspect.getsource(pilot.run)
    for code,want in [
        ("sum(i*i for i in range(10))",285),
        ("print(sum([1 for i in range(10) for j in range(i) if j%2==0]))",25),
        ("x=9\ny=sum(x for x in range(4))\nprint(x+y)",15),
        ("sum(1 for i in range(124) for j in range(32) for k in range(12) if i+4*j+11*k==123)",195),
        ("stack=[]\nstack.append(9)\nstack.append(4)\nprint(stack.pop()-stack.pop())",-5),
        ("stack=[]\nstack.append(5)\nstack.append(stack[-1])\nstack[-1]+=2\nprint(stack.pop())",7),
        ("print(comb(8,3))",56)]:
        record = score(code,"program")
        assert record["parsed"]==want,(code,record)
    for bad in ("stack=[]\nstack.append(2)\nstack.append(1)\nstack[-2]*=stack.pop()\nprint(2)",
                "stack=[]\nprint(stack.pop())","stack=[]\nprint(stack.__class__)",
                "stack=[]\nstack.append(stack)\nprint(0)","stack=[]\nx=stack\nprint(2)",
                "stack=[]\nfor i in range(65):\n stack.append(i)\nprint(1)",
                "stack=[]\nstack.extend([])\nprint(0)","stack=[]\nprint(stack[:])",
                "stack=[]\nprint(stack.append.__globals__)","stack=[]\nstack.append(1)\nprint(stack[23])",
                "sum(x for x in range(100000000))","sum(1 for x in range(1024) for y in range(1024))",
                "sum(sum(y for y in range(10)) for x in range(10))","print([i for i in range(4)])",
                "sum(x for x in open(1))","print(sum(1 for a in range(1) for b in range(1) for c in range(1) for d in range(1)))",
                "print((lambda:1)())","__import__('os')","if False:\n open(1)\nprint(1)",
                "print(2**9999999)","while True:\n a=0\nprint(0)", "print(1//0)", "print(1<<10000)"):
        assert score(bad,"program")["parsed"] is None,bad
    print("PASS r002 generation identical, bounded sums, private stack, underflow, isolation, hostile inputs")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=188)
    parser.add_argument("--out",type=Path,default=Path("/tmp/mb179_r003.json"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--verify",type=Path)
    mode.add_argument("--rescore",type=Path)
    args = parser.parse_args()
    frozen()
    if args.self_test:
        self_test()
    elif args.verify:
        verify(json.loads(args.verify.read_text()))
    elif args.rescore:
        rescore(args.rescore,args.out)
    else:
        run(args.seed,args.out)
