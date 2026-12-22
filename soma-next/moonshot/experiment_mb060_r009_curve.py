"""Frozen 3B H128 curve. Only the depth coverage of Q3 MLP pairs changes."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch
import experiment_mb060_r008_balance as q
import mb060_r009_panel as panel

p=q.p
require,sha,SEED=q.require,q.sha,q.SEED
FIXTURE="66760a978bb2d9a493133b1cfb6c2dd570227b6d518fa5bd8330f77b0ae683d3"
CAPS={"low":1030000000,"mid":1090000000,"high":1150000000}
# Evenly spaced bin centers for high, every other center for mid.
HIGH=tuple((2*i+1)*36//42 for i in range(21))
DEPTH={"low":(),"mid":HIGH[::2],"high":HIGH}
ORDER=[f"{s}_{b}_{m}" for s in q.SPLITS for b in (list(CAPS) if s=="A" else list(CAPS)[::-1])
       for m in (q.METHOD if s=="A" else q.METHOD[::-1])]
POLICY=dict(
 design="Same r008 A/B balanced samples, signs, codebooks, tied Q4 embedding and controls. "
        "Promote both gate/up Q2 matrices to Q3 in 0, 11, 21 fixed evenly spread blocks. "
        "Locked streams before any E loss or activation measurements. No C/D evaluation. No generations.",
 measurement="Full standalone document shifted loss. For SSE sample 16 stratified midpoint positions per "
             "document using BF16 features. Time includes host stalls. One model restored from real packets "
             "before each evaluation. Packed bytes exclude tokenizer and runtime. Streams discarded after decode.",
 gate="Both fits at the same rate must each reduce pooled opposite and E projection SSE by >=5%, "
      "median E matrix ratio <1, E token NLL >=0.005 nats below matched gain, no domain >0.02 nats worse, "
      "and E geometric mean document PPL <=1.30x BF16 per domain. Report all rates. Stability requires "
      "both mid and high point gates plus simultaneous 95% loss guard bounds at both. No executable expansion.",
 uncertainty="20000 paired within-domain document bootstrap replicates, seed 6009, common draws across "
             "arms. One-sided basic simultaneous bounds via max centered lower deviations in nats across "
             "all 54 loss contrasts (3 budgets x 2 fits x 9). SSE point criteria only. Sensitivity estimate "
             "conditional on synthetic panel and two correlated fits. No population guarantee.",
 limits="Calibration is small. Samples drawn from hand-authored examples, 16 per domain, same authorship "
        "and conventions may correlate. No inference throughput, deployment or task correctness claims.")


def contract():
    old=q.contract()
    require(old["sources"]["experiment_mb060_r008_balance.py"]=="ec4268288e15997ca07c80f62a65ce5f4d93b0cdbeb32e7a2e958ed754d2b086","r008 drift")
    texts=[v for s in p.corpus.SPLITS for v in p.corpus.documents(s).values()]
    texts+=list(q.bank.SQL.values())+list(q.bank.test_documents().values())+list(panel.documents().values())
    require(len(texts)==len(set("".join(t.split()).lower() for t in texts))==118,"overlap")
    require(sha(json.dumps(panel.E,sort_keys=True).encode())==FIXTURE,"panel changed")
    return dict(experiment="MB060_r009",model=p.MODEL,revision=p.REV,seed=SEED,sampling=q.SAMPLING,
                caps=CAPS,policy=POLICY,corpus={**{s:q.inputs(s) for s in q.SPLITS},"E":panel.E},fixture=FIXTURE,
                sources={**old["sources"],**{Path(f).name:sha(Path(f).read_bytes()) for f in (__file__,panel.__file__)}})


def plans(config):
    header,base=p.plan(config)
    result={}
    for label,layers in DEPTH.items():
        bits=base["bits"].copy()
        for i in layers:
            for proj in ("gate","up"):
                bits[f"model.layers.{i}.mlp.{proj}_proj.weight"]=3
        sizes={n:p.size(n,w,bits[n]) for n,w in p.shapes().items()}
        length=len(header)+sum(sizes.values())
        require(length<=CAPS[label] and 8*length<3*base["params"],"budget")
        result[label]=dict(base,bytes=length,bpp=8*length/base["params"],sizes=sizes,bits=bits)
    require(result["low"]==base,"base rate drift")
    return header,result


def restore(name,w,raw,bits,h,levels):
    # r007 restore assumes its fixed bit placement. The gain reader accepts Q3 upgrades.
    if bits==p.rate(name,w):
        return p.restore(name,w,raw,h,levels)
    require(bits==3 and p.rate(name,w)==2 and len(raw)==p.size(name,w,bits)
            and raw.startswith(p.c.prefix(name,w,bits)),"invalid upgrade")
    p.gain.restore(torch,p.c,name,raw,w,h,levels)


def indices(tokens):
    idx=q.indices(tokens)
    require(idx["per_fit"]==204,"r008 sampling mismatch")
    return {s:idx["rows"][s+"_balanced"] for s in q.SPLITS}


def positions(length):
    require(length>=16,"short document")
    return [(2*i+1)*length//32 for i in range(16)]


def summary(r):
    arms=r["arms"]
    results={}
    draws=20000
    rng=np.random.default_rng(6009)
    ids={d:[k for k in panel.documents() if k.startswith(d+"/")] for d in panel.E}
    weights={d:np.eye(len(names),dtype=np.float64)[rng.integers(len(names),size=(draws,len(names)))].sum(1)
             for d,names in ids.items()}
    worst=np.full(draws,-np.inf)
    def values(key,d):
        return np.array([arms[key]["losses"][k]["nll"] for k in ids[d]],dtype=np.float64)
    # Include all budgets in the same family, regardless of point outcomes.
    for budget in CAPS:
        fits={}
        for split in q.SPLITS:
            f=split+"_"+budget+"_feedback"
            g=split+"_"+budget+"_gain"
            sse={}
            for d in ("weight","own","opposite",*panel.E,"E"):
                def matrix(key,n):
                    m=arms[key]["sse"][n]
                    return math.fsum(m[t] for t in panel.E) if d=="E" else m[d]
                pairs=[(matrix(f,n),matrix(g,n)) for n in sorted(arms[f]["sse"])]
                sse[d]=dict(pooled=math.fsum(x for x,y in pairs)/math.fsum(y for x,y in pairs),
                            median=statistics.median(x/y for x,y in pairs))
            delta,ratio={},{}
            numerator=denominator=0.
            boot_num=boot_den=0.
            for d,names in ids.items():
                count=np.array([arms[f]["losses"][k]["tokens"] for k in names])
                diff=values(f,d)-values(g,d)
                gap=values(f,d)-values("bf16",d)
                w=weights[d]
                num=(count*diff).sum()
                den=count.sum()
                bn=(w*(count*diff)).sum(1)
                bd=(w*count).sum(1)
                delta[d]=float(num/den)
                ratio[d]=math.exp(gap.mean())
                worst=np.maximum(worst,np.maximum(delta[d]-bn/bd,gap.mean()-(w*gap).sum(1)/len(names)))
                numerator+=num
                denominator+=den
                boot_num+=bn
                boot_den+=bd
            delta["all"]=float(numerator/denominator)
            worst=np.maximum(worst,delta["all"]-boot_num/boot_den)
            fits[split]=dict(delta=delta,macro_ratio=ratio,sse=sse)
        results[budget]=dict(fits=fits)
    margin=max(0.,float(np.quantile(worst,.95,method="higher")))
    for budget,row in results.items():
        for fit in row["fits"].values():
            sse=fit["sse"]
            def gates(m):
                return dict(opposite=sse["opposite"]["pooled"]<=.95,
                            held=sse["E"]["pooled"]<=.95 and sse["E"]["median"]<1,
                            nll=fit["delta"]["all"]+m<=-.005,
                            domains=max(fit["delta"][d] for d in panel.E)+m<=.02,
                            bf16_ppl=max(fit["macro_ratio"].values())*math.exp(m)<=1.30)
            fit.update(point=gates(0.),simultaneous=gates(margin))
        for kind in ("point","simultaneous"):
            row[kind]=all(all(x[kind].values()) for x in row["fits"].values())
    stats={}
    for name,a in arms.items():
        stats[name]={}
        for d in (*panel.E,"all"):
            vals=[v for k,v in a["losses"].items() if d=="all" or k.startswith(d+"/")]
            n=sum(v["tokens"] for v in vals)
            stats[name][d]=dict(tokens=n,nll=math.fsum(v["nll"]*v["tokens"] for v in vals)/n,
                                macro_ppl=math.exp(statistics.mean(v["nll"] for v in vals)))
    return dict(stats=stats,margin_nats=margin,results=results,
                stable=all(results[k]["simultaneous"] for k in ("mid","high")))


def verify(r):
    import re
    require(r["contract"]==contract() and r["complete"] is True and r["locked_before_E"] is True,"recipe")
    _,rates=plans(r["config"])
    require(rates==r["rates"] and r["config"]["tie_word_embeddings"] is True and r["config"]["vocab_size"]==151936,"plan")
    require(list(r["arms"])==["bf16",*ORDER] and r["indices"]==indices(r["tokens"]),"fit indices")
    docs=panel.documents()
    require(list(r["tokens"])==[s+"/"+k for s in q.SPLITS for k in q.inputs(s)]+list(docs)
            and all(2<=len(v)<=768 and all(type(x) is int and 0<=x<151936 for x in v) for v in r["tokens"].values())
            and len({tuple(t) for t in r["tokens"].values()})==72,"token evidence")
    common={}
    streams=set()
    mats={n for n,t in p.shapes().items() if t.ndim==2 and n!=p.EMBED}
    for key,a in r["arms"].items():
        require(a["losses"].keys()==docs.keys() and all(t["tokens"]==len(r["tokens"][k])-1 and
                0<t["nll"]<100 for k,t in a["losses"].items()),"losses")
        if key=="bf16":continue
        plan=rates[key.split("_")[1]]
        require(a["sizes"]==plan["sizes"] and list(a["sizes"])==list(plan["sizes"])
                and a["bytes"]==plan["bytes"]<=CAPS[key.split("_")[1]] and re.fullmatch("[0-9a-f]{64}",a["sha256"])
                and a["sha256"] not in streams,"stream")
        streams.add(a["sha256"])
        require(a["packet_sha256"].keys()==plan["sizes"].keys(),"packets")
        for name,d in a["packet_sha256"].items():
            require(re.fullmatch("[a-f0-9]{64}",d) and (name in mats or common.setdefault(name,d)==d),"hash")
        require(a["sse"].keys()==mats and all(set(v)=={"weight","own","opposite",*panel.E} and
                all(0<x<math.inf for x in v.values()) for v in a["sse"].values()),"local SSE")
    require(r["packet_bank_bytes"]==4*sum(a["bytes"] for a in rates.values()),"bank bytes")
    for s in q.SPLITS:
        for m in q.METHOD:
            for budget in ("mid","high"):
                base=r["arms"][s+"_low_"+m]["packet_sha256"]
                alt=r["arms"][s+"_"+budget+"_"+m]["packet_sha256"]
                require(all((base[n]==alt[n])==(rates["low"]["bits"][n]==rates[budget]["bits"][n]) for n in base),"nonlocal change")
    phases=r["phases"]
    order=["load","capture_A","capture_B","warmup",*["encode_"+k for k in ORDER],"bf16_E","capture_E","reference"]
    for arm in ORDER:order.extend(["decode_"+arm,"sse_"+arm,"loss_"+arm])
    require(list(phases)==order and math.fsum(x["wall_s"] for x in phases.values())<=r["job_s"],"phase order")
    for row in phases.values():
        require(0<row["wall_s"]<math.inf and 0<row["cuda_event_ms"]<math.inf and
            0<row["before_bytes"]<=row["peak_bytes"]<=row["reserved_bytes"] and row["after_bytes"]<=row["peak_bytes"],"clock")
    def close(a,b):
        if isinstance(b,dict):
            return a.keys()==b.keys() and all(close(a[k],v) for k,v in b.items())
        if isinstance(b,float):
            return math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12)
        return a==b and type(a)==type(b)
    require(close(r["summary"],summary(r)),"gate")
    print("PASS equal activation counts, exact length plan, 12 streams, 832 losses, SSE and gates",flush=True)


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
    header,r["rates"]=plans(r["config"])
    print("whole-stream bytes",[x["bytes"] for x in r["rates"].values()],flush=True)
    def tokenize(key,text):
        ids=tok(text,return_tensors="pt").input_ids.to(model.device)
        require(2<=ids.numel()<=768,"length")
        r["tokens"][key]=ids[0].tolist()
        return ids
    for split in q.SPLITS:
        for domain,text in q.inputs(split).items():
            tokenize(split+"/"+domain,text)
    r["indices"]=indices(r["tokens"])
    features={}
    def fit_domains(s):
        by_domain={d:p.capture(model,torch.tensor([r["tokens"][s+"/"+d]],device=model.device)) for d in q.inputs(s)}
        features[s]=q.sample(by_domain,r["indices"][s])
        require(len(features[s])==252,"projection coverage")
    for split in q.SPLITS:
        phase("capture_"+split,lambda:fit_domains(split))
    def warmup():
        gen=torch.Generator(device=h.device).manual_seed(SEED)
        for key in ("self_attn.k_proj","self_attn.q_proj","mlp.gate_proj"):
            n=f"model.layers.0.{key}.weight"
            w=state[n]
            raw=p.packet(n,w,p.rate(n,w),features["A"][n],h,levels,gen,True)
            p.restore(n,torch.empty_like(w),raw,h,levels)
    phase("warmup",warmup)
    streams={}
    for key in ORDER:
        fit=features[key[0]]
        plan=r["rates"][key.split("_")[1]]
        packets,digest=phase("encode_"+key,lambda:p.encode(state,header,plan["bits"],fit,key.endswith("_feedback"),h,levels))
        sizes={n:len(v) for n,v in packets.items()}
        total=len(header)+sum(sizes.values())
        require(sizes==plan["sizes"] and total==plan["bytes"]<=CAPS[key.split("_")[1]],"stream accounting")
        r["arms"][key]=dict(bytes=total,sizes=sizes,sha256=digest,packet_sha256={n:sha(v) for n,v in packets.items()})
        streams[key]=packets
        p.old.write(path,r)
    del packets
    r["locked_before_E"]=True
    r["packet_bank_bytes"]=sum(x["bytes"] for k,x in r["arms"].items() if k!="bf16")
    p.old.write(path,r)
    tests={k:tokenize(k,text) for k,text in panel.documents().items()}
    r["arms"]["bf16"]["losses"]=phase("bf16_E",lambda:p.losses(model,tests))
    def eval_features():
        by_domain={}
        for d in panel.E:
            xs=[]
            for name,ids in tests.items():
                if name.startswith(d+"/"):
                    index=torch.tensor(positions(ids.numel()),device=ids.device)
                    xs.append({n:x.index_select(0,index) for n,x in p.capture(model,ids).items()})
            by_domain[d]={n:torch.cat([x[n] for x in xs]) for n in xs[0]}
        return by_domain
    held=phase("capture_E",eval_features)
    reference=phase("reference",lambda:{n:state[n].clone() for n in features["A"]})
    for key in ORDER:
        stream=streams.pop(key)
        def decode():
            for n,w in state.items():
                restore(n,w,stream[n],r["rates"][key.split("_")[1]]["bits"][n],h,levels)
        phase("decode_"+key,decode)
        del stream
        split,mix,_=key.split("_")
        other="B" if split=="A" else "A"
        xs=dict(own=features[split],opposite=features[other],**held)
        r["arms"][key]["sse"]=phase("sse_"+key,lambda:p.local_error(state,reference,xs))
        r["arms"][key]["losses"]=phase("loss_"+key,lambda:p.losses(model,tests))
        p.old.write(path,r)
    r.update(summary=summary(r),complete=True,job_s=time.perf_counter()-start)
    p.old.write(path,r)
    verify(r)
    print("stable",r["summary"]["stable"],flush=True)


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
                               rates={k:[v["bytes"],v["bpp"]] for k,v in data["rates"].items()},policy=POLICY),out,indent=2,allow_nan=False)
        print("stable",data["summary"]["stable"],"margin",data["summary"]["margin_nats"])
    else:
        require(args.out is not None,"--out required")
        run(args.out)
