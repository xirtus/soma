"""MB072 r007. Unchanged short6 vs overloaded arithmetic, raw and typed VM scores.

The assembler sees only generated text. Never execute submitted instructions or
Python. All fits finish before any monitor, confirmation, or Rust score is read.
"""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import random
import re
from statistics import median
import time
from unittest.mock import patch

import torch
import transformers
import experiment_mb072_r006_cover as old
from experiment_mb072_r006_cover import p,prior,eval_gate,encoded,sha,require,pack,unpack,tag

SEED=72070
SEEDS=(72060,72061,72062,72063)
ARMS=("short6","overload6")
ORDER=[(s,a) for i,s in enumerate(SEEDS) for a in (ARMS if i%2==0 else ARMS[::-1])]
BANK="mb072_r007.safetensors"
SCHEMA="soma.mb072.typed.int8.v1"
SYSTEM={"short6":p.SPEC,"overload6":p.SPEC.replace("ADDK, MULK, MAXK, MINK","MAX, MIN")+
        " ADD and MUL accept a register or decimal constant as final operand. "
        "MIN and MAX take a decimal constant. Use no K suffix."}
SUITES={**old.SUITES,"transfer":{
"count_prefix":"""pub fn count_prefix(bytes: &[u8], sep: u8) -> usize {
    bytes.iter().take_while(|&&b| b != sep).count()
}""",
"insert_sorted":"""pub fn insert_sorted(values: &mut Vec<i32>, item: i32) -> bool {
    match values.binary_search(&item) {
        Ok(_) => false,
        Err(idx) => { values.insert(idx, item); true }
    }
}""",
"split_ranges":"""pub fn paired(input: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    input.chunks_exact(2).map(|pair| (pair[0], pair[1]))
}""",
"meter":"""#[derive(Clone, Default)]
pub struct Meter { pub samples: u64, pub sum: f64 }

impl Meter {
    pub fn mean(&self) -> Option<f64> {
        (self.samples > 0).then(|| self.sum / self.samples as f64)
    }
}"""}}
POLICY=dict(seed=SEED,seeds=SEEDS,order=ORDER,steps=6,rank=p.RANK,lr=p.LR,layers=p.LAYERS,scale=1.,
    hypothesis="All 23 r006 short6 misses omitted the numeric K suffix. Test syntax-directed lowering "
               "and a separate overloaded notation fit without prompt-dependent decoding or retries.",
    identity="Same four inspected fit seeds as r006. Both arms share training examples, order, base, "
             "initialization, projected updates and INT8 reload. Only the system and target notation vary.",
    splits="No selection. 12 fresh monitor tasks and 36 fresh confirmations. Of the latter 24 use "
           "r006 suffix families and 12 use new min/max then multiplication. No monitor-confirmation "
           "shape overlap. Four fits on shared tasks are not independent samples.",
    gate="Score raw v1 and typed separately, never best-of. For an arm and stage require all 48/48 monitors "
         "and 144/144 confirmations including 48 new-shape checks, real stop, and all four Rust suites "
         "each seed <=+0.25% geometric PPL and <=+1% every domain. No gain over symbolic compilation implied.",
    timing="Synchronized measured batch generation, raw VM, type lowering and typed VM. Ready includes shared "
           "Q4 simulation and calibration, arm-specific encoding, six steps, INT8 serialization and reload. "
           "Checked-ready also includes monitor generation and stage checks; excludes Rust, confirmation and "
           "archive I/O. Load-inclusive is additive. No latency claim from combined-job projections.",
    scope="Synthetic arithmetic DSL only. Rust is a teacher-forced NLL guard, not a functional coding test. "
          "Scalar and independent vector VMs use 35 probes at tolerance 1e-5. Typed is a changed interface.")


def sources():
    files=old.sources()
    require(files[Path(old.__file__).name]=="64292415cd938255237bd4ddcfedaaebbd136c85c1b9ead2f668d52a7d130d76","r006")
    return {**files,Path(__file__).name:sha(Path(__file__).read_bytes())}


def overload(text):
    return re.sub(r"(?m)^(  (?:ADD|MUL|MIN|MAX))K(?= )",r"\1",text)


def lower(text):
    """Atomic. Add a K only at a literal-typed instruction. Never infer missing operands."""
    if type(text) is not str or len(text)>4096:
        return text,[]
    lines=text.splitlines(keepends=True)
    if not 4<=len(lines)<=18 or not re.fullmatch(r"soma_ir [a-zA-Z_]\w* \{",lines[0].strip()) or lines[-1].strip()!="}":
        return text,[]
    defined=set()
    edits=[]
    reg=r"r[0-9]{1,2}"
    num=r"-?[0-9]{1,4}(?:\.[0-9]{1,6})?"
    for i in range(1,len(lines)-2):
        m=re.fullmatch(rf"([ \t]*)([A-Z]+) +({reg}), *(in[01]|{reg})(?:, *({reg}|{num}))? *",lines[i].rstrip("\r\n"))
        if not m:
            return text,[]
        _,op,dst,x,y=m.groups()
        if op=="LD":
            if x not in ("in0","in1") or y is not None:
                return text,[]
        elif x not in defined:
            return text,[]
        elif op=="ABS" and y is None:
            pass
        elif op in ("ADD","SUB","MUL") and y in defined:
            pass
        elif y is not None and re.fullmatch(num,y) and op in ("ADD","MUL","MIN","MAX","ADDK","MULK","MINK","MAXK"):
            if not op.endswith("K"):
                j=m.end(2)
                lines[i]=lines[i][:j]+"K"+lines[i][j:]
                edits.append([i,op])
        else:
            return text,[]
        defined.add(dst)
    ret=re.fullmatch(rf"RET +({reg})",lines[-2].strip())
    if not ret or ret[1] not in defined:
        return text,[]
    return "".join(lines),edits


def fixtures():
    original=p.fixture(7203)
    previous=[r for v in original.values() for r in v]+prior.fresh(original)
    history=old.fixtures()
    previous+=history["monitor"]+history["confirmation"]
    used={tuple(r["targets"]) for r in previous}
    names=random.Random(SEED).sample(range(700,800),48)
    grouped={"monitor":[],"confirmation":[]}
    for base,sign in (("A","+"),("S","-"),("P","*")):
        for suffix in ("+<","+>","+|","x|","x<","x>","<+",">+","<x",">x"):
            split="monitor" if suffix in ("+<","+>","+|","x|") else "confirmation"
            pairs=[(18,16)] if split=="monitor" else [(4,13),(7,16)]
            for k,b in pairs:
                name=f"calc_{names.pop()}"
                expr=f"(in0 {sign} in1)"
                for ch in suffix:
                    expr={"+":f"({expr} + {k}.0)","x":f"({expr} * {k}.0)","|":f"abs({expr})",
                          ">":f"max({expr}, -{b}.0)","<":f"min({expr}, {b}.0)"}[ch]
                prompt=f"Compile soma_ir {name} returning {expr}."
                targets=[]
                for left,right in p.PROBES:
                    x={"A":left+right,"S":left-right,"P":left*right}[base]
                    targets.append({"+<":min(x+k,b),"+>":max(x+k,-b),"+|":abs(x+k),"x|":abs(x*k),
                         "x<":min(x*k,b),"x>":max(x*k,-b),"<+":min(x,b)+k,">+":max(x,-b)+k,
                         "<x":min(x,b)*k,">x":max(x,-b)*k}[suffix])
                require(tuple(targets) not in used,"target overlap "+name+" "+base+suffix)
                used.add(tuple(targets))
                grouped[split].append(dict(name=name,shape=base+suffix,prompt=prompt,targets=targets,edge=True))
    for i,rows in enumerate(grouped.values()):
        random.Random(SEED+i+1).shuffle(rows)
    data=dict(train=original["train"],**grouped)
    require([len(v) for v in data.values()]==[48,12,36],"fixture")
    for key in ("name","shape","prompt"):
        groups=[{r[key] for r in v} for v in data.values()]
        require(sum(map(len,groups))==len(set.union(*groups)),"split overlap")
    rusty=["".join(t.split()) for suite in [eval_gate.TRAIN_DOMAINS,*SUITES.values()] for t in suite.values()]
    require(len(rusty)==len(set(rusty)),"Rust overlap")
    return data


def schedule(train,seed,arm):
    require(arm in ARMS,"arm")
    return ORIGINAL_PLAN(train,seed,"short6")


ORIGINAL_PLAN=old.schedule


def metadata(seed,arm):
    return {"provenance":encoded(dict(schema=SCHEMA,model=p.MODEL,revision=prior.REV,
                                seed=seed,arm=arm,steps=6,system_sha=sha(SYSTEM[arm].encode()))).decode()}


def fit(model,modules,basis,inputs,train,seed,arm):
    with patch.object(old,"schedule",schedule),patch.object(old,"metadata",metadata):
        return old.fit(model,modules,basis,inputs,train,seed,arm)


def recover(bank,row):
    with patch.object(old,"metadata",metadata):
        return old.recover(bank,row)


def train_rows(data,arm):
    return [dict(c,code=overload(c["code"])) if arm=="overload6" else c for c in data["train"]]


FIXTURE="632212a37e56b6cd62f568e831c894777db82be1e22f2c99a7948d8458bc966c"


def grade(rows,cases,vm):
    require(len(rows)==len(cases),"coverage")
    raw_start=time.perf_counter()
    raw=[vm(row["text"],case) if row["stopped"] else "truncated" for row,case in zip(rows,cases)]
    raw_s=time.perf_counter()-raw_start
    begin=time.perf_counter()
    lowered=[lower(row["text"]) for row in rows]
    lowering_s=time.perf_counter()-begin
    start=time.perf_counter()
    typed=[vm(t,case) if row["stopped"] else "truncated" for row,case,(t,_) in zip(rows,cases,lowered)]
    typed_s=time.perf_counter()-start
    results=[]
    for row,case,a,b,(t,edits) in zip(rows,cases,raw,typed,lowered):
        require(a!="pass" or (not edits and b=="pass"),"changed valid output")
        results.append(dict(**row,name=case["name"],shape=case["shape"],strict=a,typed=b,lowered=t,edits=edits))
    return dict(rows=results,n=len(rows),strict_hits=raw.count("pass"),typed_hits=typed.count("pass"),
                strict_by_status=dict(Counter(raw)),typed_by_status=dict(Counter(typed)),
                edit_counts=dict(Counter(op for _,changes in lowered for _,op in changes)),
                strict_vm_s=raw_s,typed_vm_s=typed_s,lowering_s=lowering_s)


@torch.no_grad()
def generate(model,tok,prompts,system,stops):
    emitted=[]
    for off in range(0,len(prompts),12):
        texts=[tok.apply_chat_template([dict(role="system",content=system),dict(role="user",content=msg)],
                       tokenize=False,add_generation_prompt=True) for msg in prompts[off:off+12]]
        batch=tok(texts,return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
        y=model.generate(**batch,max_new_tokens=100,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)
        for ids in y[:,batch.input_ids.shape[1]:].cpu().tolist():
            end=next((i for i,token in enumerate(ids) if token in stops),None)
            answer=ids if end is None else ids[:end+1]
            emitted.append(dict(text=tok.decode(answer,skip_special_tokens=True),ids=answer,stopped=end is not None))
    return emitted


def assess(model,tok,cases,arm,stops):
    start=p.stamp()
    responses=generate(model,tok,[c["prompt"] for c in cases],SYSTEM[arm],stops)
    elapsed=p.stamp()-start
    return dict(grade(responses,cases,p.verify),generation_s=elapsed)


def checked(row,stage):
    mon=row["monitor"]
    return row["ready_s"]+mon["generation_s"]+mon[stage+"_vm_s"]+(mon["lowering_s"] if stage=="typed" else 0.)


def verdict(runs):
    require([(r["seed"],r["arm"]) for r in runs]==ORDER,"pair coverage")
    outputs={}
    for arm in ARMS:
        rows=[r for r in runs if r["arm"]==arm]
        rust_ok=[all(p.preserved(r["rust"][k]) for k in SUITES) for r in rows]
        per_stage={}
        for stage in ("strict","typed"):
            results=[[r[k][stage+"_hits"] for k in ("monitor","confirmation")] for r in rows]
            novel=sum(row[stage]=="pass" for r in rows for row in r["confirmation"]["rows"]
                      if row["shape"][1:] in ("<x",">x"))
            per_stage[stage]=dict(per_seed=results,monitor_hits=sum(a for a,_ in results),
                confirmation_hits=sum(b for _,b in results),new_shape_hits=novel,
                functional=all(a==12 and b==36 for a,b in results),
                full_gate=all(a==12 and b==36 for a,b in results) and all(rust_ok) and novel==48,
                median_checked_ready_s=median(checked(r,stage) for r in rows))
        outputs[arm]=dict(stages=per_stage,rust_ok=rust_ok,median_fit_s=median(r["fit_s"] for r in rows),
                          median_ready_s=median(r["ready_s"] for r in rows))
    return outputs


def run(seed,path):
    require(seed==SEED and path.name!=BANK,"recipe")
    start=p.stamp()
    path.parent.mkdir(parents=True,exist_ok=True)
    data=fixtures()
    require(sha(encoded(data))==FIXTURE,"fixture")
    record=dict(experiment="MB072_r007",sources=sources(),policy=POLICY,seed=seed,model=p.MODEL,revision=prior.REV,
                systems=SYSTEM,probes=p.PROBES,fixtures=data,fixture_sha256=FIXTURE,rust=SUITES,
                calibration=eval_gate.TRAIN_DOMAINS,torch=str(torch.__version__),transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(),runs=[],status="INCOMPLETE")
    p.save(path,record)
    begin=p.stamp()
    opts=dict(revision=prior.REV,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(p.MODEL,padding_side="left",**opts)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    torch.manual_seed(seed)
    model=transformers.AutoModelForCausalLM.from_pretrained(
        p.MODEL,dtype=torch.bfloat16,**opts).cuda().eval().requires_grad_(False)
    loaded=p.stamp()
    record["load_s"]=loaded-begin
    eos=model.generation_config.eos_token_id
    stops=eos if isinstance(eos,list) else [eos]
    record["stops"]=stops
    record["dtype"]=str(model.dtype)
    record["q4_tensors"]=p.quantize_spine_asym_4bit_inplace(model)
    modules=p.projections(model)
    def tokens(texts,**kwargs):
        out={k:tok(v,return_tensors="pt",**kwargs).input_ids.cuda() for k,v in texts.items()}
        require(all(1<x.numel()<=256 for x in out.values()),"Rust text truncation")
        return out
    basis=p.basis_for(model,modules,tokens(eval_gate.TRAIN_DOMAINS,truncation=True,max_length=256).values())
    record["shared_s"]=p.stamp()-loaded
    inputs={}
    record.update(encode_s={},training_lengths={},labels_sha256={})
    for arm in ARMS:
        t=p.stamp()
        train=train_rows(data,arm)
        with patch.object(p,"SPEC",SYSTEM[arm]):
            inputs[arm]=p.encode(tok,train,model.device)
        record["encode_s"][arm]=p.stamp()-t
        record["training_lengths"][arm]=(inputs[arm][1]!=-100).sum(1).tolist()
        record["labels_sha256"][arm]=sha(encoded([r["code"] for r in train]))
    t=p.stamp()
    fit(model,modules,basis,inputs["short6"],data["train"],seed+999,"short6")
    record["warmup_s"]=p.stamp()-t
    bank={}
    for s,arm in ORDER:
        tensors,row=fit(model,modules,basis,inputs[arm],data["train"],s,arm)
        bank.update({tag(s,arm)+"."+k:v for k,v in tensors.items()})
        row["ready_s"]=record["shared_s"]+record["encode_s"][arm]+row["fit_s"]
        record["runs"].append(row)
        p.save(path,record)
    artifact=path.with_name(BANK)
    p.atomic(artifact,pack(bank,metadata={"schema":SCHEMA}))
    raw=artifact.read_bytes()
    record.update(bank_sha256=sha(raw),bank_bytes=len(raw),status="LOCKED")
    bank=unpack(raw)
    p.save(path,record)
    record["symbolic"]=old.control(data["monitor"]+data["confirmation"])
    begin=p.stamp()
    ids={k:tokens(v) for k,v in SUITES.items()}
    base={k:p.drift_nll(model,v) for k,v in ids.items()}
    record["rust_lengths"]={k:{n:t.numel() for n,t in v.items()} for k,v in ids.items()}
    record["base_nll"]=base
    record["stock"]={a:{k:assess(model,tok,data[k],a,stops) for k in ("monitor","confirmation")} for a in ARMS}
    record["stock_s"]=p.stamp()-begin
    for row in record["runs"]:
        blob=recover(bank,row)
        adapter=p.Adapter(modules,basis,row["seed"])
        try:
            p.restore_int8(adapter.params,blob)
            begin=p.stamp()
            for key in ("monitor","confirmation"):
                row[key]=assess(model,tok,data[key],row["arm"],stops)
            row["nll"]={k:p.drift_nll(model,v) for k,v in ids.items()}
            row["rust"]={k:p.drift(base[k],row["nll"][k]) for k in ids}
        finally:
            adapter.close()
        row["audit_s"]=p.stamp()-begin
        row["cold_checked_s"]={stage:record["load_s"]+checked(row,stage) for stage in ("strict","typed")}
        p.save(path,record)
    record.update(status="COMPLETE",verdict=verdict(record["runs"]),job_wall_s=p.stamp()-start,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated())
    p.save(path,record)
    print(record["verdict"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.seed,args.out)
