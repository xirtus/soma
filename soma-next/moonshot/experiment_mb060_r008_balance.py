"""MB060 r008. Does replacing one quarter of the fit activations with SQL
repair the r007 SQL regression? One locked 2x2 contrast in each of two fits."""
import argparse
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch
import experiment_mb060_r007_crossfit as p
import mb060_r008_bank as bank

require=p.require
sha=p.gain.sha
SEED=p.SEED  # retain r007 signed rotations
SAMPLING=6008
FIXTURE="f571003ab4ed70198f9b5bff57674001a75da64640a0e054ad652f232d0c206a"
SPLITS=("A","B")
MIX=("narrow","balanced")
METHOD=("gain","feedback")
ORDER=["A_narrow_gain","A_narrow_feedback","A_balanced_feedback","A_balanced_gain",
       "B_balanced_gain","B_balanced_feedback","B_narrow_feedback","B_narrow_gain"]
POLICY=dict(
 design="Two matched experiments. Per fit, narrow uses 4k activations each from Rust, Python and prose. "
        "Balanced retains the first 3k of each shuffled index list and replaces k from each with 3k SQL. "
        "k is the largest shared integer up to 24 that fits all source lengths. Sample from independent "
        "per-domain contexts without replacement. Same BF16 input activations within paired encoders.",
 controls="Use the original H128 rates, codebooks, rotations, damping and cap. No C loss or C activation enters "
          "this experiment. A/B are reused discovery calibrations, SQL additions and all D texts are new. "
          "All 8 streams fixed before D scoring. No ranking, adaptive retry or executable expansion.",
 gate="For each fit, balanced feedback vs balanced gain must reduce opposite balanced fit and D pooled output "
      "SSE by >=5%, lower median D matrix ratio below 1, improve D token NLL by >=0.005 nats with no domain "
      ">0.02 worse, and limit every D macro PPL to <=1.30x BF16. Balance repair also requires SQL feedback "
      "NLL lower than narrow feedback by >=0.01 nats and no overall NLL regression >0.005 nats. Require both fits. "
      "Feedback-specific SQL improvement additionally requires a negative SQL interaction in both fits.",
 interaction="SQL interaction = (balanced feedback - balanced gain) - (narrow feedback - narrow gain). "
             "Report whether the original SQL guard failure recurs. Do not claim a reproduced failure otherwise.",
 limits="Single synthetic D panel, six texts per domain. Shared test and common random signs. "
        "Composition effect also includes removing some non-SQL samples. No r007 static arm repeated. "
        "Local SSE uses fixed BF16 activations. Packed streams decoded before inference. Event times include "
        "CPU idle gaps, wall includes packing and stream hashing. Raw streams not retained.")


def inputs(split):
    return {**{k:"\n\n".join(texts.values()) for k,texts in p.corpus.SPLITS[split].items()},"sql":bank.SQL[split]}


def contract():
    require(sha(Path(p.__file__).read_bytes())=="e81d85cab0194b147d8784edfbfb493a8738a5b283ed4d387c7b56a289a36ef3","r007 drift")
    p.corpus.check()
    texts=[v for s in p.corpus.SPLITS for v in p.corpus.documents(s).values()]
    texts+=list(bank.SQL.values())+list(bank.test_documents().values())
    require(len(texts)==len(set("".join(t.split()).lower() for t in texts))==54,"overlap")
    require(sha(json.dumps([bank.SQL,bank.D],sort_keys=True).encode())==FIXTURE,"D changed")
    return dict(experiment="MB060_r008",model=p.MODEL,revision=p.REV,seed=SEED,sampling=SAMPLING,limit=p.LIMIT,
        policy=POLICY,corpus={**{s:inputs(s) for s in SPLITS},"D":bank.D},fixture=FIXTURE,
        sources={**p.contract()["sources"],**{Path(f).name:sha(Path(f).read_bytes()) for f in (__file__,bank.__file__)}})


def indices(tokens):
    k=min([24]+[len(tokens[s+"/"+d])//(3 if d=="sql" else 4) for s in SPLITS for d in inputs(s)])
    require(k>=8,"too few matched tokens")
    out={}
    for s in SPLITS:
        for d in inputs(s):
            name=s+"/"+d
            order=list(range(len(tokens[name])))
            random.Random(f"{SAMPLING}/{name}").shuffle(order)
            for m in MIX:
                count=(0 if d=="sql" else 4*k) if m=="narrow" else 3*k
                out.setdefault(s+"_"+m,{})[d]=order[:count]
    return dict(per_fit=12*k,rows=out)


def sample(features,positions):
    groups=[(d,torch.tensor(v,dtype=torch.long,device=next(iter(features[d].values())).device))
            for d,v in positions.items() if v]
    return {n:torch.cat([features[d][n].index_select(0,idx) for d,idx in groups])
            for n in features[groups[0][0]]}


def summary(r):
    arms=r["arms"]
    stats={key:{} for key in arms}
    for key,a in arms.items():
        for domain in (*bank.D,"all"):
            data=[v for k,v in a["losses"].items() if domain=="all" or k.startswith(domain+"/")]
            n=sum(v["tokens"] for v in data)
            stats[key][domain]=dict(tokens=n,nll=math.fsum(v["tokens"]*v["nll"] for v in data)/n,
                                    macro_ppl=math.exp(statistics.mean(v["nll"] for v in data)))
    results={}
    for s in SPLITS:
        contrasts={}
        for mix in MIX:
            a=s+"_"+mix+"_feedback"
            b=s+"_"+mix+"_gain"
            delta={k:stats[a][k]["nll"]-stats[b][k]["nll"] for k in stats[a]}
            ratios={k:stats[a][k]["macro_ppl"]/stats["bf16"][k]["macro_ppl"] for k in bank.D}
            metrics={}
            for key in ("weight","own","opposite",*bank.D,"D"):
                def score(arm,n):
                    vals=arms[arm]["sse"][n]
                    return math.fsum(vals[d] for d in bank.D) if key=="D" else vals[key]
                pairs=[(score(a,n),score(b,n)) for n in arms[a]["sse"]]
                metrics[key]=dict(pooled=math.fsum(x for x,y in pairs)/math.fsum(y for x,y in pairs),
                                  median=statistics.median(x/y for x,y in pairs))
            gates=dict(opposite=metrics["opposite"]["pooled"]<=.95,
                       D=metrics["D"]["pooled"]<=.95 and metrics["D"]["median"]<1,
                       nll=delta["all"]<=-.005,domains=max(delta[d] for d in bank.D)<=.02,
                       bf16_ppl=max(ratios.values())<=1.30)
            contrasts[mix]=dict(delta=delta,macro_ratio=ratios,sse=metrics,gates=gates)
        interaction=contrasts["balanced"]["delta"]["sql"]-contrasts["narrow"]["delta"]["sql"]
        direct={k:stats[s+"_balanced_feedback"][k]["nll"]-stats[s+"_narrow_feedback"][k]["nll"]
                for k in stats["bf16"]}
        passed=all(contrasts["balanced"]["gates"].values()) and direct["sql"]<=-.01 and direct["all"]<=.005
        results[s]=dict(contrasts=contrasts,direct=direct,interaction=interaction,passes=passed,
                        sql_failure_repeated=contrasts["narrow"]["delta"]["sql"]>.02)
    ok=all(r["passes"] for r in results.values())
    return dict(stats=stats,results=results,passes_both=ok,feedback_specific=ok and all(
        x["interaction"]<0 for x in results.values()),reproduced_both=all(x["sql_failure_repeated"] for x in results.values()))


def verify(r):
    import re
    require(r["contract"]==contract() and r["complete"] is True and r["locked_before_D"] is True,"recipe")
    _,plan=p.plan(r["config"])
    require(plan==r["plan"] and r["config"]["tie_word_embeddings"] is True and r["config"]["vocab_size"]==151936,"plan")
    require(list(r["arms"])==["bf16",*ORDER] and r["indices"]==indices(r["tokens"]),"fit indices")
    docs=bank.test_documents()
    require(list(r["tokens"])==[s+"/"+k for s in SPLITS for k in inputs(s)]+list(docs)
            and all(2<=len(v)<=768 and all(type(x) is int and 0<=x<151936 for x in v) for v in r["tokens"].values())
            and len({tuple(t) for t in r["tokens"].values()})==32,"token evidence")
    common={}
    streams=set()
    mats={n for n,t in p.shapes().items() if t.ndim==2 and n!=p.EMBED}
    for key,a in r["arms"].items():
        require(a["losses"].keys()==docs.keys() and all(t["tokens"]==len(r["tokens"][k])-1 and
                0<t["nll"]<100 for k,t in a["losses"].items()),"losses")
        if key=="bf16":continue
        require(a["sizes"]==plan["sizes"] and list(a["sizes"])==list(plan["sizes"])
                and a["bytes"]==plan["bytes"]<=p.LIMIT and re.fullmatch("[0-9a-f]{64}",a["sha256"])
                and a["sha256"] not in streams,"stream")
        streams.add(a["sha256"])
        require(a["packet_sha256"].keys()==plan["sizes"].keys(),"packets")
        for name,d in a["packet_sha256"].items():
            require(re.fullmatch("[a-f0-9]{64}",d) and (name in mats or common.setdefault(name,d)==d),"hash")
        require(a["sse"].keys()==mats and all(set(v)=={"weight","own","opposite",*bank.D} and
                all(0<x<math.inf for x in v.values()) for v in a["sse"].values()),"local SSE")
    phases=r["phases"]
    order=["load","capture_A","capture_B","warmup",*["encode_"+k for k in ORDER],"bf16_D","capture_D","reference"]
    for arm in ORDER:order.extend(["decode_"+arm,"sse_"+arm,"loss_"+arm])
    require(list(phases)==order and math.fsum(x["wall_s"] for x in phases.values())<=r["job_s"],"phase order")
    for row in phases.values():
        require(0<row["wall_s"]<math.inf and 0<row["cuda_event_ms"]<math.inf and
            0<row["before_bytes"]<=row["peak_bytes"]<=row["reserved_bytes"] and row["after_bytes"]<=row["peak_bytes"],"clock")
    require(r["summary"]==summary(r),"gate")
    print("PASS equal activation counts, exact length plan, 8 streams, 216 losses, SSE and gates",flush=True)


@torch.inference_mode()
def run(path):
    import transformers
    start=time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    r=dict(contract=contract(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
           transformers=transformers.__version__,tokens={},arms={"bf16":{}},phases={},complete=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    p.old.write(path,r)
    def phase(name,fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before=torch.cuda.memory_allocated()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin=time.perf_counter()
        a.record()
        result=fn()
        b.record()
        torch.cuda.synchronize()
        stats=dict(wall_s=time.perf_counter()-begin,cuda_event_ms=a.elapsed_time(b),
                   before_bytes=before,peak_bytes=torch.cuda.max_memory_allocated(),
                   after_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved())
        r["phases"][name]=stats
        print(name,round(stats["wall_s"],3),stats["peak_bytes"],flush=True)
        return result
    # Initialize the CUDA context before the phase counters.
    h=p.c.hadamard("cuda")
    levels={b:torch.tensor(v,device="cuda") for b,v in p.LEVELS.items()}
    opts=dict(revision=p.REV,local_files_only=True)
    def load():
        tok=transformers.AutoTokenizer.from_pretrained(p.MODEL,**opts)
        model=transformers.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,
              device_map={"":0},low_cpu_mem_usage=True,**opts).eval().requires_grad_(False)
        return tok,model
    tok,model=phase("load",load)
    state=model.state_dict()
    require(state[p.HEAD].data_ptr()==state[p.EMBED].data_ptr(),"expected tied head")
    state.pop(p.HEAD)
    require({n:tuple(w.shape) for n,w in state.items()}=={n:tuple(w.shape) for n,w in p.shapes().items()} and
            all(w.dtype==torch.bfloat16 for w in state.values()),"shape or dtype")
    state={n:state[n] for n in p.shapes()}
    r["config"]=json.loads(model.config.to_json_string(use_diff=False))
    header,r["plan"]=p.plan(r["config"])
    print("whole-stream bytes",r["plan"]["bytes"],flush=True)
    def tokenize(key,text):
        ids=tok(text,return_tensors="pt").input_ids.to(model.device)
        require(2<=ids.numel()<=768,"length")
        r["tokens"][key]=ids[0].tolist()
        return ids
    for split in SPLITS:
        for domain,text in inputs(split).items():
            tokenize(split+"/"+domain,text)
    r["indices"]=indices(r["tokens"])
    features={}
    def fit_domains(s):
        by_domain={d:p.capture(model,torch.tensor([r["tokens"][s+"/"+d]],device=model.device)) for d in inputs(s)}
        for mix in MIX:
            key=s+"_"+mix
            features[key]=sample(by_domain,r["indices"]["rows"][key])
            require(len(features[key])==252,"projection coverage")
    for split in SPLITS:
        phase("capture_"+split,lambda:fit_domains(split))
    def warmup():
        gen=torch.Generator(device=h.device).manual_seed(SEED)
        for key in ("self_attn.k_proj","self_attn.q_proj","mlp.gate_proj"):
            n=f"model.layers.0.{key}.weight"
            w=state[n]
            raw=p.packet(n,w,p.rate(n,w),features["A_narrow"][n],h,levels,gen,True)
            p.restore(n,torch.empty_like(w),raw,h,levels)
    phase("warmup",warmup)
    streams={}
    for key in ORDER:
        fit=features[key.rsplit("_",1)[0]]
        packets,digest=phase("encode_"+key,lambda:p.encode(state,header,r["plan"]["bits"],fit,key.endswith("_feedback"),h,levels))
        sizes={n:len(v) for n,v in packets.items()}
        total=len(header)+sum(sizes.values())
        require(sizes==r["plan"]["sizes"] and total==r["plan"]["bytes"]<=p.LIMIT,"stream accounting")
        r["arms"][key]=dict(bytes=total,sizes=sizes,sha256=digest,packet_sha256={n:sha(v) for n,v in packets.items()})
        streams[key]=packets
        p.old.write(path,r)
    del packets
    r["locked_before_D"]=True
    r["packet_bank_bytes"]=sum(x["bytes"] for k,x in r["arms"].items() if k!="bf16")
    p.old.write(path,r)
    tests={k:tokenize(k,text) for k,text in bank.test_documents().items()}
    r["arms"]["bf16"]["losses"]=phase("bf16_D",lambda:p.losses(model,tests))
    def eval_features():
        by_domain={}
        for d in bank.D:
            xs=[p.capture(model,ids) for name,ids in tests.items() if name.startswith(d+"/")]
            by_domain[d]={n:torch.cat([x[n] for x in xs]) for n in xs[0]}
        return by_domain
    held=phase("capture_D",eval_features)
    reference=phase("reference",lambda:{n:state[n].clone() for n in features["A_narrow"]})
    for key in ORDER:
        stream=streams.pop(key)
        def decode():
            for n,w in state.items():
                p.restore(n,w,stream[n],h,levels)
        phase("decode_"+key,decode)
        del stream
        split,mix,_=key.split("_")
        other="B" if split=="A" else "A"
        xs=dict(own=features[split+"_"+mix],opposite=features[other+"_"+mix],**held)
        r["arms"][key]["sse"]=phase("sse_"+key,lambda:p.local_error(state,reference,xs))
        r["arms"][key]["losses"]=phase("loss_"+key,lambda:p.losses(model,tests))
        p.old.write(path,r)
    r.update(summary=summary(r),complete=True,job_s=time.perf_counter()-start)
    p.old.write(path,r)
    verify(r)
    print(r["summary"]["results"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    require(args.seed==SEED,"fixed seed")
    if args.verify:
        raw=args.verify.read_bytes()
        job=json.loads(args.verify.with_name("job.json").read_text())
        receipt=json.loads(args.verify.with_name("receipt.json").read_text())
        require(receipt["complete"] is True and receipt["code"]==0 and
                receipt["job"]==job["id"]==args.verify.parent.name and
                receipt["output_hashes"][args.verify.name]==sha(raw) and job["hashes"]==contract()["sources"] and
                job["argv"]==[Path(__file__).name,"--seed",str(SEED),"--out","result.json"],"archive receipt")
        data=json.loads(raw)
        verify(data)
        if args.out:
            with args.out.open("x") as out:
                json.dump(dict(verified=True,input_sha256=sha(raw),summary=data["summary"],phases=data["phases"],
                               bytes=data["plan"]["bytes"],bpp=data["plan"]["bpp"],policy=POLICY),out,indent=2,allow_nan=False)
        print(data["summary"]["results"])
    else:
        require(args.out is not None,"--out required")
        run(args.out)
