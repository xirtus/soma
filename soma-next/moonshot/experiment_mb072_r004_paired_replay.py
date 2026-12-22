"""MB072 r004: matched 3B SOMA-IR replay selection, measured time to quality.

Only sibling dependency: eval_gate.py for train and held-out Rust strings.
All arm/seed combinations use the same adapter architecture, projected AdamW,
fixed-shape training batches, common candidates, and held-out evaluation probes.
This measures transfer to new arithmetic compositions within this small DSL.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import operator
import os
import random
import re
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import save as pack, load as unpack
import eval_gate

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
ARMS = ("uniform","surprise","gradient")
STEPS = (6,12,18,22,28,36)
LR = 0.0030
RANK = 4
LAYERS = (12,15,18,21,24,27,30,33,35)
SPEC = ("You are the SOMA-IR v1 register bytecode compiler. Output ONLY a raw valid "
        "soma_ir <name> { ... } block, one instruction per line. Opcodes: LD, ADD, SUB, "
        "MUL, ADDK, MULK, MAXK, MINK, ABS, RET. No markdown, no explanations.")
# A/S/P = sum, difference or product. Suffixes denote operations applied in order.
SHAPES = {
    "train": ("Ax","S+","P+","A+","Sx","Px","S|+","A><","S>","Ax+","P<","A|x"),
    "monitor": ("P>","S<","Px+","A|+"),
    "validation": ("A<","A>","S><","P|+","S|x","Sx+","P><","P|x","A+x"),
}
REPEAT = dict(train=4,monitor=3,validation=4)
PROBES = [(i,j) for i in (-23,-3.5,-1,0,1,4.5,27) for j in (-17,-2,0,2,19)]
BIN = {"ADD":operator.add,"SUB":operator.sub,"MUL":operator.mul}
IMM = {"ADDK":operator.add,"MULK":operator.mul,"MAXK":max,"MINK":min}


def verify(text, case):
    """Strict VM: no arbitrary code, malformed instructions, nonfinite outputs or trailing statements."""
    m = re.fullmatch(r"soma_ir\s+(\w+)\s*\{([^{}]+)\}",text.strip())
    if not m or m[1]!=case["name"]:
        return "header"
    lines = [re.split(r"[,\s]+",line.strip()) for line in m[2].splitlines() if line.strip()]
    if not 1<=len(lines)<=16 or lines[-1][0]!="RET" or len(lines[-1])!=2:
        return "return"
    try:
        for (a,b),target in zip(PROBES,case["targets"],strict=True):
            env = {"in0":a,"in1":b}
            reg = {}
            for ins in lines[:-1]:
                op,dst,x,*arg = ins
                if not re.fullmatch(r"r[0-9]{1,2}",dst):
                    return "register"
                if op=="LD" and not arg:
                    val = env[x]
                elif op=="ABS" and not arg:
                    val = abs(reg[x])
                elif op in BIN and len(arg)==1:
                    val = BIN[op](reg[x],reg[arg[0]])
                elif op in IMM and len(arg)==1 and re.fullmatch(r"-?\d+(?:\.\d+)?",arg[0]):
                    val = IMM[op](reg[x],float(arg[0]))
                else:
                    return "instruction"
                if not math.isfinite(val):
                    return "nonfinite"
                reg[dst] = val
            if abs(reg[lines[-1][1]]-target)>1e-5:
                return "value"
    except (ValueError,KeyError,OverflowError):
        return "operand"
    return "pass"


def fixture(seed):
    rng = random.Random(seed)
    data = {s:[] for s in SHAPES}
    seen = set()
    for split,shapes in SHAPES.items():
        for shape in shapes:
            for _ in range(REPEAT[split]):
                name = f"calc_{len(seen)+100}"
                for attempt in range(100):
                    k,c = rng.randint(2,17),rng.randint(2,19)
                    sign,op = {"A":("+","ADD"),"S":("-","SUB"),"P":("*","MUL")}[shape[0]]
                    expr = f"(in0 {sign} in1)"
                    lines = [f"soma_ir {name} {{","  LD r0, in0","  LD r1, in1",f"  {op} r2, r0, r1"]
                    # Independent scalar oracle, evaluated without invoking the bytecode VM.
                    targets = [dict(A=a+b,S=a-b,P=a*b)[shape[0]] for a,b in PROBES]
                    for j,suffix in enumerate(shape[1:],3):
                        if suffix=="|":
                            expr = f"abs({expr})"
                            targets = [abs(t) for t in targets]
                            lines.append(f"  ABS r{j}, r{j-1}")
                            continue
                        if suffix=="+":
                            op,num,expr = "ADDK",c,f"({expr} + {c}.0)"
                            targets = [t+c for t in targets]
                        elif suffix=="x":
                            op,num,expr = "MULK",k,f"({expr} * {k}.0)"
                            targets = [t*k for t in targets]
                        elif suffix==">":
                            op,num,expr = "MAXK",-k,f"max({expr}, -{k}.0)"
                            targets = [t if t>=-k else -k for t in targets]
                        else:
                            op,num,expr = "MINK",c,f"min({expr}, {c}.0)"
                            targets = [t if t<=c else c for t in targets]
                        lines.append(f"  {op} r{j}, r{j-1}, {num}.0")
                    if tuple(targets) not in seen:
                        break
                else:
                    raise RuntimeError("failed to draw distinct target")
                seen.add(tuple(targets))
                code = "\n".join(lines+[f"  RET r{j}","}"])
                item = dict(name=name,shape=shape,prompt=f"Compile soma_ir {name} returning {expr}.",
                            targets=targets,code=code,edge=any(x in shape for x in "|<>"))
                if verify(code,item)!="pass":
                    raise RuntimeError("fixture oracle disagreement")
                data[split].append(item)
        rng.shuffle(data[split])
    return data


def stamp():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def atomic(path,data):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_bytes(data)
    os.replace(temp,path)


def save(path,record):
    atomic(path,(json.dumps(record,indent=2,allow_nan=False)+"\n").encode())


def chat(tok,item):
    return tok.apply_chat_template([dict(role="system",content=SPEC),dict(role="user",content=item["prompt"])],
                                   tokenize=False,add_generation_prompt=True)


def encode(tok,train,device):
    pairs = []
    for item in train:
        p = tok(chat(tok,item),add_special_tokens=False).input_ids
        y = tok(item["code"],add_special_tokens=False).input_ids+[tok.eos_token_id]
        pairs.append((p+y,[-100]*len(p)+y))
    n = max(len(x) for x,_ in pairs)
    def arr(rows):
        return torch.tensor(rows,dtype=torch.long,device=device)
    return (arr([x+[tok.eos_token_id]*(n-len(x)) for x,_ in pairs]),
            arr([y+[-100]*(n-len(y)) for _,y in pairs]))


def losses(model,encoded,indices):
    ids,labels = [t[indices] for t in encoded]
    # Right padding cannot influence earlier causal tokens. Padding labels are masked.
    logits = model(input_ids=ids,use_cache=False).logits
    target = labels[:,1:]
    per_token = F.cross_entropy(logits[:,:-1].float().transpose(1,2),target,reduction="none")
    return per_token.sum(1)/(target!=-100).sum(1)


def projections(model,layers=LAYERS):
    return {f"L{i}.{key}":getattr(model.model.layers[i].self_attn,key)
            for i in layers for key in ("q_proj","v_proj","o_proj")}


@torch.no_grad()
def basis_for(model,modules,ids,dim=160):
    # Only train-domain activations define the protected subspace.
    samples = {key:[] for key in modules}
    def capture(key):
        def fn(module,inputs,out):
            samples[key].append(inputs[0][0,::2].float().clone())
        return fn
    hooks = [module.register_forward_hook(capture(key)) for key,module in modules.items()]
    try:
        for tokens in ids:
            model.model(input_ids=tokens,use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {key:torch.linalg.svd(torch.cat(chunks),full_matrices=False).Vh[:dim].T.contiguous()
            for key,chunks in samples.items()}


def project(params,basis):
    with torch.no_grad():
        for key,q in basis.items():
            b = params[key+".B"]
            b.sub_((b@q)@q.T)


class Adapter:
    def __init__(self,modules,basis,seed):
        self.params = {}
        self.handles = []
        gen = torch.Generator(device=next(iter(modules.values())).weight.device).manual_seed(seed)
        for key,m in modules.items():
            rows,cols = m.weight.shape
            self.params[key+".A"] = torch.nn.Parameter(torch.zeros(rows,RANK,device=m.weight.device))
            self.params[key+".B"] = torch.nn.Parameter(torch.randn(RANK,cols,device=m.weight.device,generator=gen)*.015)
        project(self.params,basis)
        for key,m in modules.items():
            self.handles.append(m.register_forward_hook(self.hook(key)))

    def hook(self,key):
        def fn(module,inputs,out):
            a,b = self.params[key+".A"],self.params[key+".B"]
            return out+((inputs[0].float()@b.T)@a.T).to(out.dtype)
        return fn

    def close(self):
        for handle in self.handles:
            handle.remove()


def serialize(params,metadata):
    tensors = {}
    for key,t in params.items():
        scale = t.detach().abs().amax(dim=0 if key.endswith(".A") else 1,keepdim=True).clamp_min(1e-6)/127
        tensors[key] = (t.detach()/scale).round().clamp(-127,127).to(torch.int8).contiguous().cpu()
        tensors[key+".scale"] = scale.contiguous().cpu()
    return pack(tensors,metadata=metadata)


@torch.no_grad()
def restore_int8(params,blob):
    tensors = unpack(blob)
    for key,t in params.items():
        t.copy_(tensors[key].float()*tensors[key+".scale"])


@torch.no_grad()
def drift_nll(model,ids):
    result = {}
    for name,x in ids.items():
        logits = model(input_ids=x,use_cache=False).logits[0,:-1].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite preservation logits")
        result[name] = F.cross_entropy(logits,x[0,1:]).item()
    return result


def drift(before,after):
    delta = [after[k]-before[k] for k in before]
    return dict(pct=math.expm1(statistics.mean(delta))*100,
                per_domain_pct={k:math.expm1(after[k]-before[k])*100 for k in before})


@torch.no_grad()
def evaluate(model,tok,cases):
    results = []
    for offset in range(0,len(cases),12):
        items = cases[offset:offset+12]
        inputs = tok([chat(tok,t) for t in items],return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
        generated = model.generate(**inputs,max_new_tokens=100,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
        for case,text in zip(items,texts,strict=True):
            results.append(dict(name=case["name"],shape=case["shape"],edge=case["edge"],text=text,verdict=verify(text,case)))
    return dict(hits=sum(r["verdict"]=="pass" for r in results),n=len(results),
                edge_hits=sum(r["edge"] and r["verdict"]=="pass" for r in results),
                edge_n=sum(r["edge"] for r in results),rows=results)
def quantize_asym_q4_g64(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    wf = w.float().reshape(-1, group_size)
    w_min = wf.amin(dim=1, keepdim=True)
    w_max = wf.amax(dim=1, keepdim=True)
    mid = 0.5 * (w_max + w_min)
    half_orig = 0.5 * (w_max - w_min)
    best_q = wf
    best_err = torch.full((wf.shape[0], 1), float("inf"), device=wf.device)
    for shrink in (1.0, 0.96, 0.92):
        half = half_orig * shrink
        lo = mid - half
        sc = (2.0 * half).clamp(min=1e-8) / 15.0
        q = torch.round((wf - lo) / sc).clamp(0.0, 15.0) * sc + lo
        err = (q - wf).pow(2).sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better, q, best_q)
    return best_q.reshape(orig_shape)


def quantize_spine_asym_4bit_inplace(model, group_size: int = 64) -> int:
    n = 0
    for name, p in model.named_parameters():
        if p.ndim == 2 and p.shape[1] % group_size == 0 and "embed" not in name and "lm_head" not in name:
            p.copy_(quantize_asym_q4_g64(p.data, group_size).to(p.dtype))
            n += 1
    return n


def choose(model,encoded,params,arm,seed,block):
    """Shared candidate and exploration draws; prioritize half the examples per six updates."""
    rng = random.Random(1000*seed+block)
    candidates = rng.sample(range(len(encoded[0])),24)
    explore = rng.sample(candidates,12)
    scores = []
    if arm=="uniform":
        priority = rng.sample(candidates,12)
    elif arm=="surprise":
        with torch.no_grad():
            for k in range(0,24,4):
                scores.extend(losses(model,encoded,candidates[k:k+4]).tolist())
        priority = sorted(candidates,key=lambda i:scores[candidates.index(i)],reverse=True)[:12]
    elif arm=="gradient":
        # Actual per-example gradients. Score magnitude and directional novelty,
        # using deterministic subsampling only for the pairwise cosine matrix.
        sketches,norms = [],[]
        for idx in candidates:
            loss = losses(model,encoded,[idx]).mean()
            grads = torch.autograd.grad(loss,list(params.values()))
            g = torch.cat([t.flatten() for t in grads])
            norms.append(g.norm())
            sketches.append(g[::8].clone())
        vec = F.normalize(torch.stack(sketches),dim=1)
        similarity = (vec@vec.T).abs()
        norms = torch.stack(norms)
        if not torch.isfinite(norms).all():
            raise RuntimeError("nonfinite gradient")
        strength = norms/norms.max().clamp_min(1e-8)
        selected = []
        for _ in range(12):
            novelty = 1-similarity[:,selected].amax(1) if selected else torch.ones_like(norms)
            weights = strength*(.25+.75*novelty)
            weights[selected] = -1
            selected.append(weights.argmax().item())
        scores = norms.tolist()
        priority = [candidates[i] for i in selected]
    else:
        raise ValueError(arm)
    order = explore+priority
    rng = random.Random(5000*seed+block)
    rng.shuffle(order)
    return dict(candidates=candidates,explore=explore,priority=priority,order=order,scores=scores)


def preserved(d):
    return d["pct"]<=.25 and max(d["per_domain_pct"].values())<=1.


def reaches(cp):
    return cp["monitor"]["hits"]>=10 and cp["monitor"]["edge_hits"]>=7 and preserved(cp["drift"])


def first_hit(run):
    return next((cp for cp in run["checkpoints"] if reaches(cp)),None)


def pilot_gate(runs):
    by_arm = {r["arm"]:r for r in runs}
    def area(arm):
        return sum(cp["monitor"]["hits"] if preserved(cp["drift"]) else 0 for cp in by_arm[arm]["checkpoints"])
    a,b = first_hit(by_arm["uniform"]),first_hit(by_arm["surprise"])
    earlier = b is not None and (a is None or b["elapsed_s"]<a["elapsed_s"])
    return bool(earlier or area("surprise")>=area("uniform")+2)


def train_one(model,tok,modules,basis,encoded,data,protect,baseline,seed,arm,shared_s,record,flush):
    t0 = stamp()
    adapter = Adapter(modules,basis,seed)
    params = adapter.params
    snapshots = {}
    try:
        opt = torch.optim.AdamW(params.values(),lr=LR,weight_decay=1e-4)
        run = dict(seed=seed,arm=arm,selection=[],checkpoints=[],train_loss=[],supervised_tokens=0)
        record["runs"].append(run)
        setup_s = stamp()-t0
        selection_s = train_s = quantization_s = checks_s = 0.
        for step in range(1,37):
            if (step-1)%6==0:
                start = stamp()
                plan = choose(model,encoded,params,arm,seed,(step-1)//6)
                run["selection"].append(plan)
                selection_s += stamp()-start
            start = stamp()
            j = 4*((step-1)%6)
            batch = plan["order"][j:j+4]
            opt.zero_grad(set_to_none=True)
            loss = losses(model,encoded,batch).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            opt.step()
            project(params,basis)
            run["train_loss"].append(loss.item())
            run["supervised_tokens"] += int((encoded[1][batch]!=-100).sum().item())
            train_s += stamp()-start
            if step not in STEPS:
                continue
            start = stamp()
            with torch.no_grad():
                orig = {k:t.detach().clone() for k,t in params.items()}
                blob = serialize(params,dict(model=MODEL,seed=str(seed),arm=arm,step=str(step),
                                             format="soma.mb072.int8.v1",base="simulated_q4_group64_bf16"))
                restore_int8(params,blob)
                quantization_s += stamp()-start
                start = stamp()
                try:
                    monitor = evaluate(model,tok,data["monitor"])
                    preservation = drift(baseline,drift_nll(model,protect))
                finally:
                    for key,t in params.items():
                        t.copy_(orig[key])
                checks_s += stamp()-start
            elapsed = shared_s+setup_s+selection_s+train_s+quantization_s+checks_s
            cp = dict(step=step, elapsed_s=elapsed, selection_s=selection_s, training_s=train_s,
                      setup_s=setup_s, shared_s=shared_s, quantization_s=quantization_s, checks_s=checks_s,
                      bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(), monitor=monitor,drift=preservation)
            run["checkpoints"].append(cp)
            if step in (22,36) or first_hit(run) is cp:
                snapshots[step] = blob
            print(seed,arm,step,monitor["hits"],monitor["edge_hits"],round(preservation["pct"],3),round(elapsed,2),flush=True)
            flush()
        return run,snapshots
    finally:
        adapter.close()


def compare(record):
    """Blocked paired comparisons, with failed time targets censored, never imputed."""
    pairs = []
    for seed in record["confirmation_seeds"]:
        arms = {r["arm"]:r for r in record["runs"] if r["seed"]==seed}
        stats = {}
        for arm,r in arms.items():
            cp = first_hit(r)
            fixed = next(c for c in r["checkpoints"] if c["step"]==22)
            metrics = r["heldout"]["22"]
            first = r["heldout"][str(cp["step"])] if cp else None
            stats[arm] = dict(equal_hits=metrics["hits"],edge_hits=metrics["edge_hits"],
                              drift_ok=preserved(fixed["drift"]),equal_elapsed_s=fixed["elapsed_s"],
                              final_hits=r["heldout"]["36"]["hits"],
                              target_step=cp["step"] if cp else None, target_s=cp["elapsed_s"] if cp else None,
                              confirmed=bool(first and first["hits"]>=30 and first["edge_hits"]>=20))
        pairs.append(stats)
    ratios = {}
    for control in ("uniform","gradient"):
        ratios[control] = [p[control]["target_s"]/p["surprise"]["target_s"] if
                           p[control]["confirmed"] and p["surprise"]["confirmed"] else None for p in pairs]
    def total(arm,key):
        return sum(p[arm][key] for p in pairs)
    quality = (all(p["surprise"]["drift_ok"] and p["surprise"]["equal_hits"]>=27 for p in pairs)
               and all(total("surprise",k)>=max(total(a,k) for a in ("uniform","gradient")) for k in ("equal_hits","edge_hits")))
    timing = (all(x is not None for comparison in ratios.values() for x in comparison)
              and statistics.median(ratios["uniform"])>=1.25 and statistics.median(ratios["gradient"])>=1.)
    return dict(pairs=pairs,time_ratios=ratios,equal_quality=quality,timing=timing,
                verdict="KEEP" if quality and timing else "KILL")


def run(seed,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    data = fixture(seed)
    tok = transformers.AutoTokenizer.from_pretrained(MODEL,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).cuda().eval()
    model.requires_grad_(False)
    torch.manual_seed(seed)
    record = dict(experiment="MB072_r004",seed=seed,model=MODEL,revision=getattr(model.config,"_commit_hash",None),
                  torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  eval_sha256=hashlib.sha256(Path(eval_gate.__file__).read_bytes()).hexdigest(),
                  pilot_seed=seed,confirmation_seeds=[seed+1,seed+2,seed+3],fixture=data,
                  scope="SOMA-IR binary arithmetic composition transfer only; fixed split, paired initialization and sampling seeds",
                  methodology="rank4 projected positive SFT, simulated Q4 BF16, 4 padded sequences per step. Monitor and drift evaluated on reconstructed INT8 adapters.",
                  gate="Monitor >=10/12, edge >=7/9, Rust PPL drift <=+0.25% geometric mean and <=+1% each. Stop after pilot unless surprise reaches sooner or preserved monitor sum beats uniform by >=2. Frozen 22-step hits and edge hits must match both controls, >=27/36 and preserved each. Require all first targets confirmed on >=30/36 and >=20 edge; median >=1.25x uniform, >=1x gradient.",
                  timing="Charges shared quantization, basis, encoding and baseline drift per arm; selection, training, adapter roundtrip, monitor + drift included. Excludes model load, file logging and final locked validation.",
                  lr=LR,rank=RANK,layers=LAYERS,steps=STEPS,probes=PROBES,system=SPEC,runs=[],verdict="INCOMPLETE")
    def flush():
        save(path,record)
    flush()
    start = stamp()
    with torch.no_grad():
        quantize_spine_asym_4bit_inplace(model)
    record["base_quantization_s"] = stamp()-start
    modules = projections(model)
    def rust(strings):
        return {k:tok(text,return_tensors="pt",truncation=True,max_length=256).input_ids.cuda()
                for k,text in strings.items()}
    encoded = encode(tok,data["train"],model.device)
    record["padded_length"] = encoded[0].shape[1]
    basis = basis_for(model,modules,rust(eval_gate.TRAIN_DOMAINS).values())
    protect = rust(eval_gate.HELD_OUT_DOMAINS)
    baseline = drift_nll(model,protect)
    record["base_rust_nll"] = baseline
    shared_s = stamp()-start
    record["shared_s"] = shared_s
    record["stock_monitor"] = evaluate(model,tok,data["monitor"])
    # Warm up the identical optimizer path on a disposable adapter.
    warm = Adapter(modules,basis,seed)
    try:
        opt = torch.optim.AdamW(warm.params.values(),lr=LR)
        losses(model,encoded,[0,1,2,3]).mean().backward()
        opt.step()
    finally:
        warm.close()
        del opt,warm
    flush()
    stored = []
    for rep,s in enumerate([seed]+record["confirmation_seeds"]):
        order = list(ARMS)
        if rep:
            order = order[rep-1:]+order[:rep-1]
        for arm in order:
            r,blobs = train_one(model,tok,modules,basis,encoded,data,protect,baseline,s,arm,shared_s,record,flush)
            if rep:
                stored.append((r,blobs))
        if rep==0:
            record["pilot_passed"] = pilot_gate(record["runs"])
            if not record["pilot_passed"]:
                record["verdict"] = "PRUNED_PILOT"
                flush()
                print("PRUNED_PILOT: no validation prompts consumed",flush=True)
                return
    record["stock_validation"] = evaluate(model,tok,data["validation"])
    for r,blobs in stored:
        adapter = Adapter(modules,basis,r["seed"])
        try:
            r["heldout"] = {}
            for step,blob in blobs.items():
                restore_int8(adapter.params,blob)
                result = evaluate(model,tok,data["validation"])
                r["heldout"][str(step)] = result
                print("validation",r["seed"],r["arm"],step,result["hits"],result["edge_hits"],flush=True)
                if r["seed"]==seed+1 and r["arm"]=="surprise" and step==22:
                    export = path.with_suffix(".safetensors")
                    atomic(export,blob)
                    record["research_adapter"] = dict(file=export.name,sha256=hashlib.sha256(blob).hexdigest(),
                                                      bytes=len(blob),seed=seed+1,arm="surprise",step=22)
                flush()
        finally:
            adapter.close()
    record.update(compare(record))
    flush()
    print(record["verdict"],record["time_ratios"],flush=True)


def self_test(seed):
    from transformers import Qwen2Config,Qwen2ForCausalLM
    data = fixture(seed)
    assert [len(data[s]) for s in SHAPES]==[48,12,36]
    assert [sum(t["edge"] for t in data[s]) for s in SHAPES]==[20,9,28]
    assert len(set.union(*(set(s) for s in SHAPES.values())))==sum(map(len,SHAPES.values()))
    assert not set(eval_gate.TRAIN_DOMAINS.values()) & set(eval_gate.HELD_OUT_DOMAINS.values())
    for items in data.values():
        for t in items:
            assert verify(t["code"],t)=="pass"
            assert verify(t["code"].replace("RET r","RET z"),t)!="pass"
            assert verify(t["code"].replace("RET r","ADDK r0, r0, nan\n RET r"),t)!="pass"
    print("PASS 96 semantic signatures, 25 disjoint shapes, 35 probes, malformed VM rejection")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    config = Qwen2Config(vocab_size=97,hidden_size=64,intermediate_size=96,
                         num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,head_dim=16)
    model = Qwen2ForCausalLM(config).eval().requires_grad_(False)
    with torch.no_grad():
        assert quantize_spine_asym_4bit_inplace(model)>0
    modules = projections(model,(1,2))
    ids = torch.randint(1,97,(48,12))
    encoded = (ids,ids.clone())
    encoded[1][:,:5]=-100
    basis = basis_for(model,modules,[ids[:1]],3)
    before = drift_nll(model,{"tiny":ids[:1]})
    orders = []
    for arm in ARMS:
        adapter = Adapter(modules,basis,seed)
        try:
            params = adapter.params
            plan = choose(model,encoded,params,arm,seed,0)
            orders.append(plan)
            assert len(plan["order"])==24 and all(0<=idx<48 for idx in plan["order"])
            opt = torch.optim.AdamW(params.values(),lr=LR)
            loss = losses(model,encoded,plan["order"][:4]).mean()
            loss.backward()
            opt.step()
            project(params,basis)
            assert all((params[k+".B"]@q).abs().max()<1e-5 for k,q in basis.items())
            blob = serialize(params,dict(arm=arm))
            restore_int8(params,blob)
            assert all(t.isfinite().all() for t in params.values())
            assert any(t.abs().sum().item()>0 for k,t in params.items() if k.endswith(".A"))
        finally:
            adapter.close()
        assert drift(before,drift_nll(model,{"tiny":ids[:1]}))["pct"]==0
    assert all(plan["explore"]==orders[0]["explore"] and plan["candidates"]==orders[0]["candidates"] for plan in orders)
    print("PASS CPU paired selection, actual per-example gradients, null projection, INT8 roundtrip and exact base restore")
    def cp(n,t):
        return dict(step=22,monitor=dict(hits=n,edge_hits=7),elapsed_s=t,drift=dict(pct=.1,per_domain_pct={"x":.2}))
    runs = [dict(arm=a,checkpoints=[cp(10,5)]) for a in ARMS]
    assert not pilot_gate(runs)
    runs[1]["checkpoints"][0]["elapsed_s"]=3
    assert pilot_gate(runs)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=7203)
    parser.add_argument("--out",type=Path,default=Path("/tmp/mb072_r004.json"))
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(args.seed)
    else:
        run(args.seed,args.out)
