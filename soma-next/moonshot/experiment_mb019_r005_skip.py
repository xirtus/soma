"""MB019 r005: forward skip on a new paired algorithm bank.
Uses the unchanged r004 checkpoint, calculator, cache replay and prompt contract.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
import transformers
import experiment_mb019_r004_confirm as prev
import mb019_r005_bank as bank

SEED=bank.SEED
CAP,BATCH=prev.CAP,prev.BATCH
old,calc=prev.old,prev.calc
ARMS=("stock","guard","forward","identity","transfer")
GUARDED=("guard","forward","identity")
SKIPPED=("forward","identity")
BANDS=tuple((i,i+6) for i in (8,12,16,20,24,28,32,36))
GUARD=" Never assign to any function name, including sum. For an accumulator use the variable total."
FIXTURE="b74b2e6ec365116a514ed10bee5843df18dedfb47a42e4805722c879897f3c3c"
SELECT=tuple(old.HOLD)+(
    "x = 45\nfor j in range(6):\n    x = (x + j) * 2\nprint(x)",
    "total = 0\nfor n in range(4, 77):\n    if n % 5 == 3:\n        total += n\nprint(total)",
    "a,b = 1,3\nfor i in range(13):\n    a,b = b,2*b-a\nprint(a)",
    "print((27*19+82)//11)")
POLICY=dict(
    primary="forward vs guard. Both include accumulator-name instruction. Forward bypasses six layers "
            "with a BF16-fit affine bridge from band entrance to exit, then executes in simulated Q4.",
    comparisons="Identity bypass uses identical band without bridge. Stock and 58-layer r004 transfer "
                "use the original instruction. Squares control excluded from all gates. No retries.",
    selection="Choose minimum mean BF16 next-token KL across identity and forward, on SELECT only. "
              "Fit on r004 CAL, rank 8, blend .85. Fixed band for all examples. No output-based selection.",
    gate="Forward and guard >=80% valid and >=50% correct. Forward valid deficit <=2pp and accuracy deficit "
         "<=5pp per wording. Family-bootstrap 5th percentile accuracy difference > -5pp. Wall seconds per hit "
         "ratio <=.95 and 95th percentile <1. Cold per-hit ratio <1. Also require net accuracy within 5pp "
         "and no worse wall seconds per hit vs stock. Claim bridge-specific gain only if forward also beats "
         "identity on both hits and wall seconds per hit.",
    timing="Synchronized wall from prompt formatting to bounded score, including layer replacement and cache "
           "checks. Stock pays shared snapshot hashing, load and Q4 for cold. Both skip arms also pay entire "
           "selection and fit cost. Transfer pays its own collect and fit. Warmups and proof excluded from cold. "
           "Batch throughput, no deployment latency claim.",
    uncertainty="10000 seeded paired resamples of whole families with both wordings and all six settings. "
                "Intervals describe this bank. They do not cover hardware reruns or model pretraining overlap.")
 

def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def deps():
    require(prev.prev.digest(prev)=="99dede4627ada5564aa841f9b982ba6da73dc8c4cbad3e4809a6c5b598044dfc","r004 changed")
    return {**prev.dependencies(),**{Path(f).name:hashlib.sha256(Path(f).read_bytes()).hexdigest()
                                    for f in (__file__,bank.__file__)}}


def contract():
    return dict(experiment="MB019_r005",seed=SEED,dependencies=deps(),model=prev.bench.MODEL,
        revision=prev.REV,policy=POLICY,cap=CAP,batch=BATCH,calibration=list(old.CAL),selection=list(SELECT),
        guard=GUARD,rank=8,blend=old.BLEND,bands=list(map(list,BANDS)),replay_band=list(old.BAND),fixture=FIXTURE)


def plan():
    data=bank.fixture()
    require(prev.digest(data)==FIXTURE,"frozen fixture")
    blocks=[]
    for family in (*bank.FAMILIES,bank.DIAGNOSTIC):
        for form in bank.FORMS:
            rows=[x for x in data if x["family"]==family and x["form"]==form]
            for i in range(0,len(rows),BATCH):
                blocks.append(rows[i:i+BATCH])
    random.Random(SEED).shuffle(blocks)
    for j,block in enumerate(blocks):
        k=j%len(ARMS)
        for arm in ARMS[k:]+ARMS[:k]:
            yield arm,block


def messages(q,arm):
    result=calc.messages(q,"program")
    if arm in GUARDED:
        result[0]=dict(result[0],content=result[0]["content"]+GUARD)
    return result


def prompt(q,arm):
    return "".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n"
                   for m in messages(q,arm))+"<|im_start|>assistant\n"


class Skip:
    """Bypass entire attention and MLP blocks. First and final layers always active."""
    def __init__(self,model,band,bridge):
        self.layers=model.model.layers
        self.band=band
        self.bridge=bridge
        self.calls=0
        self.tokens=0
        self.cache=None
        self.saved=[]

    def __enter__(self):
        a,b=self.band
        require(0<a<b<len(self.layers),"skip band")
        def first(hidden_states,*args,**kwargs):
            self.calls+=1
            self.tokens+=hidden_states.shape[1]
            cache=kwargs.get("cache")
            if self.cache is None:
                self.cache=cache
            require(cache is self.cache,"skip cache replaced")
            return self.bridge(hidden_states) if self.bridge is not None else hidden_states
        def passthrough(hidden_states,*args,**kwargs):
            return hidden_states
        for i in range(a,b):
            layer=self.layers[i]
            self.saved.append((layer,vars(layer).get("forward")))
            layer.forward=first if i==a else passthrough
        return self

    def __exit__(self,*exc):
        for layer,fn in self.saved:
            if fn is None:
                del layer.forward
            else:
                layer.forward=fn
        self.saved.clear()

    def proof(self,expected,steps,batch):
        require(self.cache is not None and self.tokens==expected and self.calls==steps,"skip timeline")
        lengths=[int(self.cache.get_seq_length(i)) for i in range(len(self.layers))]
        require(lengths==[0 if i in range(*self.band) else expected for i in range(len(self.layers))],"skip KV")
        size=0
        for i,n in enumerate(lengths):
            if n:
                for x in (self.cache.layers[i].keys,self.cache.layers[i].values):
                    require(x.shape[0]==batch and x.shape[-2]==n,"skip cache shape")
                    size+=x.numel()*x.element_size()
        return dict(lengths=lengths,steps=steps,batch=batch,kv_bytes=size)


def select(scores):
    require(len(scores)==len(BANDS),"candidate count")
    for b,row in zip(BANDS,scores,strict=True):
        require(row["band"]==list(b),"band order")
        for label in SKIPPED:
            require(len(row[label])==len(SELECT) and all(0<=x<math.inf for x in row[label]),"KL")
    return min(scores,key=lambda r:math.fsum(r["forward"]+r["identity"]))["band"]


@torch.no_grad()
def calibrate(model,tok):
    def ids(text):
        return tok(text,return_tensors="pt").input_ids.to(model.device)
    states=[model.model(input_ids=ids(t),use_cache=False,output_hidden_states=True).hidden_states for t in old.CAL]
    def cat(i): return torch.cat([s[i][0] for s in states])
    tests=[ids(t) for t in SELECT]
    def logs(x):
        return model(input_ids=x,use_cache=False).logits.float().log_softmax(-1)
    targets=[logs(x) for x in tests]
    scores=[]
    bridges={}
    for band in BANDS:
        a,b=band
        # old.fit(X,Y) maps Y to X. This reverses r004's replay direction.
        forward=old.fit(cat(b),cat(a),True)(model.dtype)
        bridges[band]=forward
        row=dict(band=list(band))
        for arm in SKIPPED:
            with Skip(model,band,forward if arm=="forward" else None):
                row[arm]=[max(0.,float((p.exp()*(p-logs(x))).sum(-1).mean())) for x,p in zip(tests,targets)]
        scores.append(row)
    band=select(scores)
    return scores,band,bridges[tuple(band)]


@torch.no_grad()
def skip_proof(model,ids,mask,band,bridge):
    width=ids.shape[1]
    split=width-3
    positions=(mask.cumsum(1)-1).clamp_min(0)
    cache=transformers.DynamicCache(config=model.config)
    logits=[]
    with Skip(model,band,bridge) as skip:
        for n in range(split,width+1):
            start=0 if n==split else n-1
            logits.append(model(input_ids=ids[:,start:n],attention_mask=mask[:,:n],
                position_ids=positions[:,start:n],cache=cache,use_cache=True,logits_to_keep=1).logits[:,-1].float())
        proof=skip.proof(width,4,len(ids))
    errors=[]
    agreements=[]
    with Skip(model,band,bridge):
        for i in range(len(ids)):
            pad=width-int(mask[i].sum())
            for j,cached in enumerate(logits):
                ref=model(input_ids=ids[i:i+1,pad:split+j],use_cache=False,logits_to_keep=1).logits[0,-1].float()
                errors.append(float((ref-cached[i]).abs().max()))
                agreements.append(bool(ref.argmax()==cached[i].argmax()))
    proof.update(top1_agreement=sum(agreements),comparisons=len(errors),max_logit_error=max(errors))
    return proof


def generate(model,inputs,arm,band,bridges,cap,pad):
    if arm in SKIPPED:
        with Skip(model,band,bridges.get(arm)) as skip:
            y=model.generate(**inputs,max_new_tokens=cap,use_cache=True,do_sample=False,pad_token_id=pad)
            return y,skip.proof(y.size(1)-1,y.size(1)-inputs["input_ids"].size(1),y.size(0))
    return prev.prev.generate(model,inputs,bridges.get(arm),old.BAND,cap,pad_token_id=pad)


def valid(r):
    return r["parsed"] is not None and not r["truncated"]


def contrast(rows,left,right):
    pairs={a:{r["id"]:r for r in rows if r["arm"]==a} for a in (left,right)}
    diff=Counter()
    types=Counter()
    for k,r in pairs[left].items():
        b=pairs[right][k]
        d=int(r["passed"])-int(b["passed"])
        diff[r["family"]]+=d
        if d:
            types[("win" if d>0 else "loss")+("_valid" if valid(r) and valid(b) else "_invalid")]+=1
    # Dynamic count avoids enumerating 2**24 family sign assignments.
    dist=Counter({0:1})
    for d in diff.values():
        nxt=Counter()
        for total,n in dist.items():
            nxt[total+d]+=n
            nxt[total-d]+=n
        dist=nxt
    delta=sum(diff.values())
    return dict(net=delta,by_family=dict(diff),discordance=dict(types),
                descriptive_sign_p=sum(n for t,n in dist.items() if t>=delta)/sum(dist.values()))


def bootstrap(a,b):
    rng=random.Random(SEED+1)
    gains,ratios=[],[]
    blocks=[(a[f]["hits"],b[f]["hits"],a[f]["wall"],b[f]["wall"]) for f in bank.FAMILIES]
    for _ in range(10000):
        sample=rng.choices(blocks,k=len(blocks))
        x,y,s,t=zip(*sample)
        gains.append(sum(x)-sum(y))
        ratios.append(math.fsum(s)*sum(y)/(math.fsum(t)*sum(x)) if sum(x) and sum(y) else math.inf)
    gains.sort()
    ratios.sort()
    return dict(lower_accuracy_delta=gains[499]/288,
                upper_wall_ratio=ratios[9499] if math.isfinite(ratios[9499]) else None)


def summary(rec):
    result={}
    primary=[r for r in rec["rows"] if r["family"]!=bank.DIAGNOSTIC]
    s=rec["startup_s"]
    for a in ARMS:
        rows=[r for r in primary if r["arm"]==a]
        diagnostic=[r for r in rec["rows"] if r["arm"]==a and r["family"]==bank.DIAGNOSTIC]
        def metrics(items):
            batches=[rec["batches"][j] for j in sorted({r["batch"] for r in items})]
            return dict(n=len(items),hits=sum(r["passed"] for r in items),valid=sum(valid(r) for r in items),
                        reserved=sum("reserved" in (r["error"] or "") for r in items),
                        truncated=sum(r["truncated"] for r in items),tokens=sum(len(r["ids"]) for r in items),
                        wall=math.fsum(b["wall_s"] for b in batches),generation=math.fsum(b["generate_s"] for b in batches))
        stats=metrics(rows)
        setup=s["snapshot"]+s["load"]+s["q4"]
        if a in SKIPPED:setup+=s["skip_fit_select"]
        if a=="transfer":setup+=s["replay_fit"]
        hits=stats["hits"]
        result[a]=dict(**stats,setup_s=setup,per_hit=stats["wall"]/hits if hits else None,
                       cold_per_hit=(setup+stats["wall"])/hits if hits else None,
                       diagnostic=metrics(diagnostic),
                       by_family={f:metrics([r for r in rows if r["family"]==f]) for f in bank.FAMILIES},
                       by_form={f:metrics([r for r in rows if r["form"]==f]) for f in bank.FORMS})
    result["paired"]={a+"_vs_"+b:contrast(primary,a,b) for a,b in (
        ("forward","guard"),("forward","identity"),("identity","guard"),("forward","stock"),
        ("guard","stock"),("transfer","stock"))}
    a,b,i,u=[result[k] for k in ("forward","guard","identity","stock")]
    ci=bootstrap(a["by_family"],b["by_family"])
    ratio=a["per_hit"]/b["per_hit"] if a["hits"] and b["hits"] else None
    gates=dict(floor=min(a["valid"],b["valid"])>=.8*288 and min(a["hits"],b["hits"])>=144,
               validity=a["valid"]>=b["valid"]-.02*288,
               both_forms=all(a["by_form"][f]["hits"]>=b["by_form"][f]["hits"]-.05*144 for f in bank.FORMS),
               noninferior=ci["lower_accuracy_delta"]>-.05,
               fast=ratio is not None and ratio<=.95 and ci["upper_wall_ratio"] is not None and ci["upper_wall_ratio"]<1,
               cold=ratio is not None and a["cold_per_hit"]<b["cold_per_hit"],
               vs_stock=bool(a["hits"] and u["hits"] and a["hits"]>=u["hits"]-.05*288 and a["per_hit"]<=u["per_hit"]))
    result.update(bootstrap=ci,per_hit_ratio=ratio,gates=gates,passes=all(gates.values()),
                  bridge_specific=bool(all(gates.values()) and i["hits"] and a["hits"]>i["hits"] and a["per_hit"]<i["per_hit"]))
    return result


def evidence(rec):
    return prev.digest({k:v for k,v in rec.items() if k not in ("evidence_sha256","summary")})


def check_kv(proof,band,width,steps):
    require(proof["steps"]==steps and proof["batch"]==BATCH and proof["kv_bytes"]==BATCH*42*width*4096
            and proof["lengths"]==[0 if i in range(*band) else width for i in range(48)],"skipped KV history")


def verify(rec):
    require(rec["contract"]==contract() and rec["quantized_matrices"]==336 and rec["band"]==select(rec["scores"])
            and len(rec["rows"])==1560 and len(rec["batches"])==260 and rec["evidence_sha256"]==evidence(rec),"identity")
    prev.checkpoint.check_record(rec["files"])
    prev.check_proof(rec["proof"]["transfer"])
    for arm in SKIPPED:
        p=rec["proof"][arm]
        require(18<=p["top1_agreement"]<=p["comparisons"]==24 and 0<=p["max_logit_error"]<math.inf,"skip proof")
        check_kv(p,rec["band"],p["lengths"][0],4)
    require(all(0<x<math.inf for x in rec["startup_s"].values()) and
            math.fsum(rec["startup_s"].values())+math.fsum(b["wall_s"] for b in rec["batches"])<=rec["job_s"],"clock")
    seen={}
    for j,((arm,cases),b) in enumerate(zip(plan(),rec["batches"],strict=True)):
        block=rec["rows"][j*BATCH:(j+1)*BATCH]
        w,n=b["input_width"],b["generated_width"]
        require(b["arm"]==arm and 0<b["generate_s"]<=b["wall_s"]<math.inf and
                max(len(r["input_ids"]) for r in block)==w and max(len(r["ids"]) for r in block)==n,"batch")
        proof=b["cache"]
        if arm in SKIPPED:
            check_kv(proof,rec["band"],w+n-1,n)
        elif arm=="transfer":
            require(proof["history_each"]==w+n-1 and proof["steps"]==n and proof["batch"]==BATCH
                 and proof["independent_kv_layers"]==10 and proof["extra_kv_bytes"]==BATCH*(w+n-1)*10*4096,"replay KV")
        else:
            require(proof is None,"stock cache")
        for r,case in zip(block,cases,strict=True):
            seq,ids=r["input_ids"],r["ids"]
            truncated=ids[-1] not in rec["eos"]
            require(not set(ids[:-1]).intersection(rec["eos"]) and 0<len(ids)<=CAP and (not truncated or len(ids)==CAP)
                    and prev.reconstruct(rec,seq)==prompt(case["question"],arm)
                    and seen.setdefault((case["id"],arm in GUARDED),seq)==seq,"prompt or stop")
            text=prev.reconstruct(rec,ids,True)
            score=calc.score(text,"program")
            require(r==dict(**case,batch=j,arm=arm,input_ids=seq,ids=ids,text=text,truncated=truncated,**score,
                            passed=not truncated and score["parsed"]==case["expected"]),"score "+case["id"])
    require(rec["summary"]==summary(rec),"summary")
    print("PASS 1560 reconstructions, 260 batches, skip and replay KV, calculator and family gates",flush=True)


def diagnose(path):
    r=json.loads(path.read_text())
    prev.verify(r)
    result={}
    for arm in prev.ARMS:
        entries=[x for x in r["rows"] if x["arm"]==arm]
        result[arm]=dict(invalid=sum(not valid(x) for x in entries),
                         invalid_squares=[x["id"] for x in entries if x["family"]=="squares" and not valid(x)],
                         reserved_squares=[x["id"] for x in entries if x["family"]=="squares" and
                                           x["error"]=="Invalid: reserved" and x["text"].startswith("sum = 0")])
        if arm!="stock":
            result[arm]["all_vs_stock"]=contrast(r["rows"],arm,"stock")
            result[arm]["squares_vs_stock"]=contrast([x for x in r["rows"] if x["family"]=="squares"],arm,"stock")
    print(json.dumps(result,indent=2))


@torch.no_grad()
def run(path):
    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()
    start=stamp()
    jobs=list(plan())
    torch.manual_seed(SEED)
    startup={}
    def timed(label,fn):
        t=stamp()
        result=fn()
        startup[label]=stamp()-t
        print(label,startup[label],flush=True)
        return result
    root,files=timed("snapshot",prev.snapshot)
    def load():
        tok=transformers.AutoTokenizer.from_pretrained(root,local_files_only=True,padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token=tok.eos_token
        model=transformers.AutoModelForCausalLM.from_pretrained(root,local_files_only=True,
            dtype=torch.bfloat16).cuda().eval()
        return model,tok
    model,tok=timed("load",load)
    eos=model.generation_config.eos_token_id
    rec=dict(contract=contract(),files=files,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
             transformers=transformers.__version__,startup_s=startup,rows=[],batches=[],proof={},pieces={},
             special=list(tok.all_special_ids),eos=list(eos) if isinstance(eos,(list,tuple)) else [eos])
    path.parent.mkdir(exist_ok=True,parents=True)
    scores,band,forward=timed("skip_fit_select",lambda:calibrate(model,tok))
    rec.update(scores=scores,band=band)
    def replay():
        x,y=old.collect(model,tok,old.CAL)
        return old.fit(x,y,True)(model.dtype)
    bridges=dict(forward=forward,transfer=timed("replay_fit",replay))
    rec["quantized_matrices"]=timed("q4",lambda:old.quantize_spine_asym_4bit_inplace(model,64))
    prompts=["Explain "+("very "*i)+"briefly how a sorted array can be searched for a number." for i in range(BATCH)]
    warm=tok(prompts,padding=True,return_tensors="pt").to("cuda")
    for a in (*SKIPPED,"transfer"):
        def proof():
            if a=="transfer":
                return prev.prev.check_cache(model,warm.input_ids,warm.attention_mask,old.BAND,bridges[a])
            return skip_proof(model,warm.input_ids,warm.attention_mask,band,bridges.get(a))
        proof_data=timed(a+"_proof",proof)
        rec["proof"][a]=proof_data
        prev.save(path,rec)
        require(proof_data["top1_agreement"]>=18,"cache agreement")
    for a in ARMS:
        timed(a+"_warm",lambda:generate(model,warm,a,band,bridges,6,tok.pad_token_id))
    for j,(arm,cases) in enumerate(jobs):
        begin=stamp()
        prompts=[tok.apply_chat_template(messages(c["question"],arm),tokenize=False,add_generation_prompt=True) for c in cases]
        inputs=tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False).to(model.device)
        w=inputs.input_ids.shape[1]
        g=stamp()
        generated,cache=generate(model,inputs,arm,band,bridges,CAP,tok.pad_token_id)
        gen_s=stamp()-g
        block=[]
        for case,seq,length in zip(cases,generated.tolist(),inputs.attention_mask.sum(1).tolist(),strict=True):
            ids=seq[w:]
            stop=next((i+1 for i,t in enumerate(ids) if t in rec["eos"]),None)
            ids=ids[:stop]
            text=tok.decode(ids,skip_special_tokens=True)
            score=calc.score(text,"program")
            block.append(dict(**case,batch=j,arm=arm,input_ids=seq[w-length:w],ids=ids,text=text,
                              truncated=stop is None,passed=score["parsed"]==case["expected"] and stop is not None,**score))
        wall=stamp()-begin
        for r in block:
            for i in set(r["input_ids"]+r["ids"]):
                if str(i) not in rec["pieces"]:
                    rec["pieces"][str(i)]=tok.convert_ids_to_tokens(i)
            require(prev.reconstruct(rec,r["input_ids"])==prompt(r["question"],arm) and
                    prev.reconstruct(rec,r["ids"],True)==r["text"],"tokenizer mismatch")
        rec["rows"].extend(block)
        rec["batches"].append(dict(arm=arm,input_width=w,generated_width=generated.shape[1]-w,
                                    cache=cache,generate_s=gen_s,wall_s=wall))
        print(j,arm,round(wall,3),flush=True)
        if j%len(ARMS)==len(ARMS)-1:
            prev.save(path,rec)
    rec["job_s"]=stamp()-start
    rec["peak_bytes"]=torch.cuda.max_memory_allocated()
    rec["summary"]=summary(rec)
    rec["evidence_sha256"]=evidence(rec)
    prev.save(path,rec)
    verify(rec)
    print(rec["summary"]["gates"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--out",type=Path)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--verify",type=Path)
    modes.add_argument("--diagnose-r004",type=Path)
    args=parser.parse_args()
    require(args.seed==SEED,"frozen seed")
    if args.diagnose_r004:
        diagnose(args.diagnose_r004)
    elif args.verify:
        raw=args.verify.read_bytes()
        receipt=args.verify.with_name("receipt.json")
        if receipt.exists():
            worker=json.loads(receipt.read_bytes())
            spec=json.loads(args.verify.with_name("job.json").read_bytes())
            require(worker["complete"] is True and worker["code"]==0 and
                worker["output_hashes"][args.verify.name]==hashlib.sha256(raw).hexdigest() and
                worker["job"]==spec["id"] and spec["hashes"]==deps() and
                spec["argv"]==[Path(__file__).name,"--seed",str(SEED),"--out","result.json"],"receipt")
        record=json.loads(raw)
        verify(record)
        if args.out:
            with args.out.open("x") as f:
                json.dump(dict(verified=True,receipt_checked=receipt.exists(),input_sha256=hashlib.sha256(raw).hexdigest(),
                               summary=record["summary"]),f,indent=2,allow_nan=False)
        print(record["summary"]["gates"])
    else:
        require(args.out is not None,"--out is required")
        run(args.out)
