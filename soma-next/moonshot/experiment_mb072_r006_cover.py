"""MB072 r006. Fixed four-batch coverage replay vs paired r005 short6.

Inference-only arithmetic assessment after locking all fits. The exact symbolic
compiler below is a separate narrow grammar control. No model answer correction.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import median
import time

import torch
import transformers
from safetensors.torch import save as pack, load as unpack
import experiment_mb072_r005_monitor as prior
import experiment_mb072_r004_paired_replay as p
import eval_gate

SEED=72060
SEEDS=(72060,72061,72062,72063)
ARMS=("short6","cover4")
ORDER=[(seed,a) for i,seed in enumerate(SEEDS) for a in (ARMS if i%2==0 else ARMS[::-1])]
BANK="mb072_r006.safetensors"
SCHEMA="soma.mb072.cover.int8.v1"
PINS={"experiment_mb072_r004_paired_replay.py":"62b759812c3be225855f0c449050b46f2d23a65771d06455a73a262739062b79",
      "experiment_mb072_r005_monitor.py":"0d9898f3903bfcdd5d7925993de83f5c1c57dae5bb1ed2f0b8e50b55bf9a4c5c",
      "eval_gate.py":"37fe228b3bf2eb4f6949cc99cedd7f3c268d9fc4bb9db991853bf5db3fde2926"}
NOVEL_RUST={
"fold_edges":"""pub fn spans(points: &[(i32, i32)]) -> Option<(i32, i32)> {
    let &(mut left, mut right) = points.first()?;
    for &(lo, hi) in points.iter().skip(1) {
        left = left.min(lo);
        right = right.max(hi);
    }
    Some((left, right))
}""",
"weekday":"""#[derive(Debug, PartialEq, Eq)]
pub enum DayKind { Weekday, Weekend }

pub fn day_kind(day: u8) -> Result<DayKind, u8> {
    match day {
        1..=5 => Ok(DayKind::Weekday),
        6 | 7 => Ok(DayKind::Weekend),
        other => Err(other),
    }
}""",
"borrowing":"""pub struct Label<'a> { pub key: &'a str, pub value: &'a str }

pub fn split_label(line: &str) -> Option<Label<'_>> {
    let (key, value) = line.split_once(':')?;
    let key = key.trim();
    if key.is_empty() { return None; }
    Some(Label { key, value: value.trim_start() })
}""",
"queue":"""use std::collections::VecDeque;

pub fn rotate_ready<T>(pending: &mut VecDeque<T>, ready: impl Fn(&T) -> bool) -> Option<T> {
    for _ in 0..pending.len() {
        let item = pending.pop_front()?;
        if ready(&item) { return Some(item); }
        pending.push_back(item);
    }
    None
}"""}
SUITES={"exposed":eval_gate.HELD_OUT_DOMAINS,"prior_fresh":prior.FRESH_RUST,"novel":NOVEL_RUST}
POLICY=dict(
    hypothesis="r005 short6 confused MINK with MAXK once. Cover all 12 train shapes in 16 distinct examples, "
               "including three terminal examples each for MINK and MAXK. Test the schedule as a package.",
    seed=SEED,seeds=SEEDS,order=ORDER,rank=p.RANK,layers=p.LAYERS,lr=p.LR,scale=1.0,
    control="short6 uses the original seeded uniform six-step sampler. cover4 uses four coverage batches. "
            "Both use projected AdamW, Q4-simulated BF16 and INT8 reload. No early stop or scale search.",
    quality="All four seeds must pass every monitor and confirmation case (12 and 36) on all 35 probe pairs, "
            "and all three Rust suites each <=+0.25% geometric PPL drift, <=+1% every domain. One-sided limits.",
    speed="Compare paired arms by ratio of median checked_ready_s. A win requires strict quality plus lower median "
          "than short6. Also report fit, unmonitored ready, paired wins and startup-inclusive projections.",
    timing="Synchronized wall. fit includes planning, optimizer, all steps, per-arm INT8 serialization, reload and "
           "hook removal. ready = shared Q4 + encoding + calibration + fit. checked_ready adds monitor generation "
           "and VM under restored weights. cold_checked also adds measured model/tokenizer load. Single-job "
           "projections exclude warmup, archival bundle I/O, offline reconstructions, Rust and confirmation. "
           "Actual job wall includes these GPU-side audits through verdict computation.",
    limits="Fixed synthetic source grammar and shared fixtures; seeds do not create independent tasks. "
           "VM tolerance 1e-5 on a finite grid. Symbolic parsing applies only to this exact controlled grammar.")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sources():
    for f,digest in PINS.items():
        require(sha(Path(__file__).with_name(f).read_bytes())==digest,"helper drift "+f)
    return {**PINS,Path(__file__).name:sha(Path(__file__).read_bytes())}


def compile_prompt(prompt):
    """Parse a tiny expression language using syntax nodes only. Never eval."""
    require(type(prompt) is str and len(prompt)<=512,"prompt length")
    match=re.fullmatch(r"Compile soma_ir (calc_[0-9]+) returning ([a-z0-9 ().,+*\-]+)\.",prompt)
    require(match is not None,"prompt grammar")
    node=ast.parse(match[2],mode="eval").body
    require(sum(1 for _ in ast.walk(node))<=48,"expression budget")
    code=[]
    def constant(n):
        sign=1
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):
            sign,n=-1,n.operand
        require(isinstance(n,ast.Constant) and type(n.value) in (float,int) and abs(n.value)<=10000,
                "bounded constant required")
        return f"{sign*float(n.value):.1f}" if float(n.value).is_integer() else fail()
    def fail():
        raise ValueError("unsupported expression")
    def visit(n):
        if isinstance(n,ast.Name) and n.id in ("in0","in1"):
            op,args="LD",n.id
        elif isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and not n.keywords:
            f=n.func.id
            if f=="abs" and len(n.args)==1:
                op,args="ABS",visit(n.args[0])
            elif f in ("min","max") and len(n.args)==2:
                op=f.upper()+"K"
                args=visit(n.args[0])+", "+constant(n.args[1])
            else:
                fail()
        elif isinstance(n,ast.BinOp) and type(n.op) in (ast.Add,ast.Sub,ast.Mult):
            op={ast.Add:"ADD",ast.Sub:"SUB",ast.Mult:"MUL"}[type(n.op)]
            left=visit(n.left)
            if isinstance(n.right,(ast.UnaryOp,ast.Constant)):
                require(op!="SUB","unsupported SUB immediate")
                op+="K"
                right=constant(n.right)
            else:
                right=visit(n.right)
            args=left+", "+right
        else:
            fail()
        require(len(code)<15,"instruction budget")
        dst="r"+str(len(code))
        code.append(f"  {op} {dst}, {args}")
        return dst
    dst=visit(node)
    return "\n".join([f"soma_ir {match[1]} {{",*code,f"  RET {dst}","}"])


def fixtures():
    old=p.fixture(7203)
    previous=[r for split in old.values() for r in split]+prior.fresh(old)
    used={tuple(r["targets"]) for r in previous}
    names=random.Random(720601).sample(range(810,990),48)
    tests={"monitor":[],"confirmation":[]}
    for letter,sign,op in (("A","+","ADD"),("S","-","SUB"),("P","*","MUL")):
        for suffix in (">+","x<","x>","<+"):
            split="monitor" if suffix==">+" else "confirmation"
            for k,b in ((2,7),(3,14),(5,11),(6,19)):
                name=f"calc_{names.pop()}"
                expr=f"(in0 {sign} in1)"
                lines=[f"soma_ir {name} {{","  LD r0, in0","  LD r1, in1",f"  {op} r2, r0, r1"]
                for idx,s in enumerate(suffix,3):
                    token,num={"<":("MINK",b),">":("MAXK",-b),"x":("MULK",k),"+":("ADDK",k)}[s]
                    lines.append(f"  {token} r{idx}, r{idx-1}, {num}.0")
                    expr=(f"({expr} {'*' if s=='x' else '+'} {num}.0)" if s in "x+" else
                          f"{'min' if s=='<' else 'max'}({expr}, {num}.0)")
                # Closed-form reference independent of VM dispatch and compiler.
                targets=[]
                for a,z in p.PROBES:
                    x={"A":a+z,"S":a-z,"P":a*z}[letter]
                    targets.append({">+":max(x,-b)+k,"<+":min(x,b)+k,
                                    "x<":min(x*k,b),"x>":max(x*k,-b)}[suffix])
                case=dict(name=name,prompt=f"Compile soma_ir {name} returning {expr}.",targets=targets,
                          shape=letter+suffix,edge=True,code="\n".join([*lines,"  RET r4","}"]))
                require(tuple(targets) not in used and p.verify(case["code"],case)=="pass","target collision "+name)
                used.add(tuple(targets))
                tests[split].append(case)
    for field in ("name","shape","prompt"):
        seen={r[field] for r in previous}
        for split,rows in tests.items():
            items={r[field] for r in rows}
            require(items.isdisjoint(seen),"reused "+field)
            seen.update(items)
    texts=["".join(v.split()) for group in (eval_gate.TRAIN_DOMAINS,*SUITES.values()) for v in group.values()]
    require(len(texts)==len(set(texts)),"Rust overlap")
    for i,rows in enumerate(tests.values()):
        random.Random(720610+i).shuffle(rows)
    return dict(train=old["train"],**tests)


def schedule(train,seed,arm):
    if arm=="short6":
        ids=p.choose(None,(train,),None,"uniform",seed,0)["order"]
    elif arm=="cover4":
        rng=random.Random(1000*seed)
        order={shape:[i for i,r in enumerate(train) if r["shape"]==shape] for shape in p.SHAPES["train"]}
        for choices in order.values():
            rng.shuffle(choices)
        ids=[order[s].pop() for s in (*p.SHAPES["train"],"A|x","P<","S>","S>")]
        random.Random(5000*seed).shuffle(ids)
        require(len(set(ids))==16,"repeated coverage example")
    else:
        raise ValueError(arm)
    return [ids[i:i+4] for i in range(0,len(ids),4)]


def tag(seed,arm):
    return f"s{seed}.{arm}"


def metadata(seed,arm):
    return {"provenance":encoded(dict(schema=SCHEMA,model=p.MODEL,revision=prior.REV,
                                     seed=seed,arm=arm,steps=6 if arm=="short6" else 4)).decode()}


def tensor_digest(tensors):
    h=hashlib.sha256()
    for name,t in sorted(tensors.items()):
        h.update(encoded([name,str(t.dtype),list(t.shape)]))
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def fit(model,modules,basis,inputs,train,seed,arm):
    start=p.stamp()
    adapter=p.Adapter(modules,basis,seed)
    try:
        params=adapter.params
        init=tensor_digest(params)
        opt=torch.optim.AdamW(params.values(),lr=p.LR,weight_decay=1e-4)
        steps=[]
        for ids in schedule(train,seed,arm):
            opt.zero_grad(set_to_none=True)
            loss=p.losses(model,inputs,ids).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            opt.step()
            p.project(params,basis)
            steps.append(dict(batch=ids,loss=loss.item(),tokens=int((inputs[1][ids]!=-100).sum())))
        trained=p.stamp()
        blob=p.serialize(params,metadata(seed,arm))
        p.restore_int8(params,blob)
    finally:
        adapter.close()
    end=p.stamp()
    tensors=unpack(blob)
    return tensors,dict(seed=seed,arm=arm,initial_sha256=init,steps=steps,
        train_s=trained-start,serialize_reload_s=end-trained,fit_s=end-start,
        bytes=len(blob),sha256=sha(blob),tensor_sha256=tensor_digest(tensors))


def recover(bank,row):
    prefix=tag(row["seed"],row["arm"])+"."
    data={k[len(prefix):]:v for k,v in bank.items() if k.startswith(prefix)}
    require(data and tensor_digest(data)==row["tensor_sha256"],"adapter tensors")
    blob=pack(data,metadata=metadata(row["seed"],row["arm"]))
    require(len(blob)==row["bytes"] and sha(blob)==row["sha256"],"adapter bytes")
    return blob


def control(cases):
    start=time.perf_counter()
    codes=[compile_prompt(r["prompt"]) for r in cases]
    elapsed=time.perf_counter()-start
    rows=[dict(name=r["name"],shape=r["shape"],edge=r["edge"],text=t,verdict=p.verify(t,r))
          for r,t in zip(cases,codes,strict=True)]
    require(all(r["verdict"]=="pass" for r in rows),"symbolic reference")
    return dict(compile_only_s=elapsed,rows=rows)


def verdict(runs):
    require([(r["seed"],r["arm"]) for r in runs]==ORDER,"pair coverage")
    out={}
    for arm in ARMS:
        rows=[r for r in runs if r["arm"]==arm]
        valid=all(r["monitor"]["hits"]==12 and r["confirmation"]["hits"]==36 and
                  all(p.preserved(r["rust"][k]) for k in SUITES) for r in rows)
        times={k:median(r[k] for r in rows) for k in ("fit_s","ready_s","checked_ready_s","cold_checked_s")}
        out[arm]=dict(quality_and_preservation=valid,medians=times,
                      monitor_hits=sum(r["monitor"]["hits"] for r in rows),
                      confirmation_hits=sum(r["confirmation"]["hits"] for r in rows))
    ratio=out["short6"]["medians"]["checked_ready_s"]/out["cover4"]["medians"]["checked_ready_s"]
    pairs={s:{r["arm"]:r["checked_ready_s"] for r in runs if r["seed"]==s} for s in SEEDS}
    return dict(arms=out,checked_speedup=ratio,paired_wins=sum(v["cover4"]<v["short6"] for v in pairs.values()),
                cover4_win=out["cover4"]["quality_and_preservation"] and ratio>1)


def run(seed,path):
    require(seed==SEED and path.name!=BANK,"recipe")
    begin=p.stamp()
    path.parent.mkdir(parents=True,exist_ok=True)
    data=fixtures()
    record=dict(experiment="MB072_r006",sources=sources(),policy=POLICY,seed=seed,
                model=p.MODEL,revision=prior.REV,system=p.SPEC,probes=p.PROBES,
                torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                fixtures=data,fixture_sha256=sha(encoded(data)),rust=SUITES,calibration=eval_gate.TRAIN_DOMAINS,
                runs=[],status="INCOMPLETE")
    p.save(path,record)
    start=p.stamp()
    opts=dict(revision=prior.REV,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(p.MODEL,padding_side="left",**opts)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    torch.manual_seed(seed)
    model=transformers.AutoModelForCausalLM.from_pretrained(
        p.MODEL,dtype=torch.bfloat16,**opts).cuda().eval().requires_grad_(False)
    loaded=p.stamp()
    record["load_s"]=loaded-start
    record["q4_tensors"]=p.quantize_spine_asym_4bit_inplace(model)
    modules=p.projections(model)
    def tokens(texts):
        return {k:tok(v,return_tensors="pt",truncation=True,max_length=256).input_ids.cuda()
                for k,v in texts.items()}
    inputs=p.encode(tok,data["train"],model.device)
    basis=p.basis_for(model,modules,tokens(eval_gate.TRAIN_DOMAINS).values())
    record["shared_s"]=p.stamp()-loaded
    record["training_lengths"]=(inputs[1]!=-100).sum(1).tolist()
    start=p.stamp()
    fit(model,modules,basis,inputs,data["train"],seed+999,"short6")
    record["warmup_s"]=p.stamp()-start
    bank={}
    for s,arm in ORDER:
        tensors,row=fit(model,modules,basis,inputs,data["train"],s,arm)
        bank.update({tag(s,arm)+"."+k:v for k,v in tensors.items()})
        row["ready_s"]=record["shared_s"]+row["fit_s"]
        record["runs"].append(row)
        p.save(path,record)
    weights=path.with_name(BANK)
    p.atomic(weights,pack(bank,metadata={"schema":SCHEMA}))
    raw=weights.read_bytes()
    record.update(bank_sha256=sha(raw),bank_bytes=len(raw),status="LOCKED")
    bank=unpack(raw)
    p.save(path,record)
    record["symbolic"]=control(data["monitor"]+data["confirmation"])
    start=p.stamp()
    ids={k:tokens(v) for k,v in SUITES.items()}
    base={k:p.drift_nll(model,v) for k,v in ids.items()}
    record["rust_lengths"]={k:{n:t.numel() for n,t in v.items()} for k,v in ids.items()}
    record["base_nll"]=base
    record["stock"]={k:p.evaluate(model,tok,data[k]) for k in ("monitor","confirmation")}
    record["stock_s"]=p.stamp()-start
    for row in record["runs"]:
        blob=recover(bank,row)
        adapter=p.Adapter(modules,basis,row["seed"])
        try:
            p.restore_int8(adapter.params,blob)
            start=p.stamp()
            row["monitor"]=p.evaluate(model,tok,data["monitor"])
            row["monitor_s"]=p.stamp()-start
            row["checked_ready_s"]=row["ready_s"]+row["monitor_s"]
            row["cold_checked_s"]=row["checked_ready_s"]+record["load_s"]
            row["confirmation"]=p.evaluate(model,tok,data["confirmation"])
            row["nll"]={k:p.drift_nll(model,v) for k,v in ids.items()}
            row["rust"]={k:p.drift(base[k],row["nll"][k]) for k in ids}
        finally:
            adapter.close()
        row["audit_s"]=p.stamp()-start
        p.save(path,record)
    record.update(status="COMPLETE",verdict=verdict(record["runs"]),job_wall_s=p.stamp()-begin,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated())
    p.save(path,record)
    print(json.dumps(record["verdict"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.seed,args.out)
