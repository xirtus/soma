"""MB060 r007. Controlled Qwen 3B cross-calibration before any executable expansion."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

import torch
import experiment_mb060_r006_feedback as f
import mb060_r007_corpus as corpus

c,gain,old=f.c,f.gain,f.old
require=f.require
MODEL="Qwen/Qwen2.5-Coder-3B-Instruct"
REV="488639f1ff808d1d3d0ba301aef8c11461451ec5"
SEED=6007
LIMIT=1_030_000_000
EMBED="model.embed_tokens.weight"
HEAD="lm_head.weight"
FIXTURE="d2caead10b82d366ace47bbffe70b38b68cd02fdc67fc8fba3d9c41b8f1842e6"
ARMS=("static","A_gain","A_feedback","B_feedback","B_gain")
LEVELS={**c.LEVELS,4:[-2.733,-2.069,-1.618,-1.256,-.942,-.656,-.388,-.128,
                      .128,.388,.656,.942,1.256,1.618,2.069,2.733]}
POLICY=dict(
    design="H128, identical signed rotation seed and fixed rates for every arm. Tied embedding and K/V Q4, "
           "Q/O and down Q3, gate/up Q2. Vectors raw BF16. Static uses unit channel magnitudes. "
           "Gain calibrates magnitudes only. Feedback additionally corrects group codes with the r006 solve.",
    splits="Fit A and B separately. Compare each fit on its own and the opposite activations. "
           "All streams locked before measuring C. Use each C document separately at original BF16 activations "
           "for local error, and end-to-end decoded model for teacher-forced loss. No generated code.",
    gate="Each feedback arm vs its own gain-only control must cut pooled projection output SSE by >=5% "
         "on the other calibration split and on C, lower the median C matrix ratio below 1, "
         "reduce C token-weighted NLL by >=0.005 nats vs gain and beat static, with no C domain more than "
         "0.02 nats worse than gain. Require C macro PPL <=1.30x BF16 in every domain and <=1030000000 bytes. "
         "Both fits must pass. Static vs gain is secondary. No sweep, ranking or fallback.",
    limits="Synthetic documents. Both fits use the same C. SSE excludes vocabulary and is unnormalized across "
           "matrices. Pooled and median ratios both shown. BF16 restored, no packed throughput claim. "
           "Phase wall includes CPU and synchronization; CUDA event spans may include idle time during host packing. "
           "Packet SHA and exact lengths retained; stream payloads discarded after decode.")


def contract():
    corpus.check()
    require(gain.sha(json.dumps(corpus.SPLITS,sort_keys=True).encode())==FIXTURE,"corpus drift")
    return dict(experiment="MB060_r007",model=MODEL,revision=REV,seed=SEED,limit=LIMIT,policy=POLICY,
                corpus=corpus.SPLITS,fixture=FIXTURE,damping=f.DAMP,
                sources={**f.sources(),**{Path(p).name:gain.sha(Path(p).read_bytes()) for p in (__file__,corpus.__file__)}})


def shapes():
    def meta(*shape):return torch.empty(*shape,dtype=torch.bfloat16,device="meta")
    data={EMBED:meta(151936,2048)}
    for i in range(36):
        root=f"model.layers.{i}."
        for name,width in zip("qkvo",(2048,256,256,2048)):
            k=root+"self_attn."+name+"_proj."
            data[k+"weight"]=meta(width,2048)
            if name!="o":
                data[k+"bias"]=meta(width)
        for key in ("gate","up","down"):
            data[root+"mlp."+key+"_proj.weight"]=meta(2048,11008) if key=="down" else meta(11008,2048)
        for key in ("input_layernorm","post_attention_layernorm"):
            data[root+key+".weight"]=meta(2048)
    data["model.norm.weight"]=meta(2048)
    return data


def rate(n,w):
    if w.ndim==1:return 16
    if n==EMBED or n.endswith(("k_proj.weight","v_proj.weight")):return 4
    if n.endswith(("gate_proj.weight","up_proj.weight")):return 2
    return 3


def size(name,w,bits):
    if bits==16:return len(c.prefix(name,w,16))+w.nbytes
    require(bits in LEVELS and w.ndim==2 and w.size(1)%128==0,"shape")
    return len(c.prefix(name,w,bits))+2*sum(w.shape)+w.numel()//128+w.numel()*bits//8


def plan(config):
    data=shapes()
    header=c.frame(dict(codec="MB060-H128-gain8-3B-v1",config=config,model=MODEL,revision=REV,
                        levels=LEVELS,group=128,row_chunk=c.CHUNK,endianness="little",
                        alias={HEAD:EMBED},tensors=len(data),
                        layout="Framed name/shape/dtype/rate. BF16 raw vectors. Signed FP16 columns then per "
                               "chunk FP16 row maxima, uint8 gains times maximum/255, eight-value bitplanes."))
    bits={n:rate(n,w) for n,w in data.items()}
    sizes={n:size(n,w,bits[n]) for n,w in data.items()}
    total=len(header)+sum(sizes.values())
    params=sum(w.numel() for w in data.values())
    require(total<=LIMIT and params==3085938688,"budget")
    return header,dict(bytes=total,bits=bits,sizes=sizes,params=params,bpp=8*total/params,
                       header_bytes=len(header),header_sha256=gain.sha(header),bf16_bytes=2*params)


def packet(name,w,bits,samples,h,levels,gen,feedback):
    if bits==16:return c.prefix(name,w,16)+c.raw(w)
    signs=torch.randint(2,(w.size(1),),device=w.device,generator=gen)*2-1
    scale=signs.half()
    if samples is not None:
        diag=samples.float().square().mean(0)
        scale=((diag/diag.mean().clamp_min(1e-12)).pow(.25).clamp(.25,4)*signs).half()
    parts=[c.prefix(name,w,bits),c.raw(scale)]
    # Full rows for feedback and gain so that only the sequential updates differ.
    for block in (w.split(c.CHUNK) if name==EMBED else [w]):
        a=(block.float()*scale.float()).reshape(-1,c.G) @ h
        idx,_,g=gain.refine(torch,a,levels[bits])
        g=g.view(len(block),-1)
        top=g.amax(1,keepdim=True).half()
        denom=top.float().clamp_min(1e-15)
        codes=(g/denom*255).round().clamp(0,255).byte()
        idx=idx.view(len(block),-1,c.G).byte()
        if feedback and name!=EMBED:
            require(samples is not None,"feedback needs fit")
            z=((samples.float()/scale.float()).view(-1,c.G) @ h).view(len(samples),-1,c.G).transpose(0,1).contiguous()
            operators=f.operators(z)
            a=a.view(len(block),-1,c.G).transpose(0,1).contiguous()
            residual=torch.zeros(len(block),len(samples),device=w.device)
            for j in range(len(z)):
                if j:
                    index,_,current=gain.refine(torch,a[j]+residual @ operators[j],levels[bits])
                    idx[:,j]=index
                    codes[:,j:j+1]=(current/denom*255).round().clamp(0,255).byte()
                actual=levels[bits][idx[:,j].int()]*(codes[:,j:j+1].float()*top.float()/255)
                residual.addmm_(a[j]-actual,z[j].T)
        for i in range(0,len(block),c.CHUNK):
            sl=slice(i,i+c.CHUNK)
            parts.extend((c.raw(top[sl]),c.raw(codes[sl]),c.pack(idx[sl].contiguous(),bits)))
    raw=b"".join(parts)
    require(len(raw)==size(name,w,bits),"encoded length")
    return raw


def restore(name,w,raw,h,levels):
    bits=rate(name,w)
    require(len(raw)==size(name,w,bits) and raw.startswith(c.prefix(name,w,bits)),"wrong packet")
    if bits!=4:
        gain.restore(torch,c,name,raw,w,h,levels)
        return
    _,buf=c.unframe(raw)
    offset=0
    def read(n,dtype):
        nonlocal offset
        width=2 if dtype==torch.float16 else 1
        start=offset
        offset+=width*n
        return torch.frombuffer(bytearray(buf[start:offset]),dtype=dtype).to(w.device).float()
    scale=read(w.size(1),torch.float16)
    for block in w.split(c.CHUNK):
        top=read(len(block),torch.float16).view(-1,1)
        code=read(block.numel()//c.G,torch.uint8).view(len(block),-1)
        count=block.numel()*bits//8
        idx=c.unpack(buf[offset:offset+count],bits,w.device)
        offset+=count
        rotated=levels[bits][idx]*(code*top/255).view(-1,1)
        block.copy_((rotated @ h.T).view_as(block)/scale)
    require(offset==len(buf),"trailing bytes")


def capture(model,ids):
    values={}
    def hook(name):
        def collect(_,args):
            values[name]=args[0].detach().flatten(0,-2).contiguous()
        return collect
    hooks=[m.register_forward_pre_hook(hook(n+".weight")) for n,m in model.named_modules()
           if isinstance(m,torch.nn.Linear) and n!="lm_head"]
    try:
        model.model(input_ids=ids,use_cache=False)
    finally:
        for handle in hooks:handle.remove()
    return values


def encode(state,header,bits,fit,feedback,h,levels):
    import hashlib
    gen=torch.Generator(device=h.device).manual_seed(SEED)
    stream={}
    digest=hashlib.sha256(header)
    for n,w in state.items():
        stream[n]=packet(n,w,bits[n],fit.get(n),h,levels,gen,feedback)
        digest.update(stream[n])
    return stream,digest.hexdigest()


def local_error(state,reference,features):
    result={}
    for n,w in reference.items():
        error=state[n].float()-w.float()
        v=[error.square().sum()]
        for split in features.values():
            v.append((error @ split[n].float().T).square().sum())
        result[n]=torch.stack(v)
    values=torch.stack(list(result.values())).cpu().tolist()
    return {n:dict(zip(("weight",*features),nums,strict=True)) for n,nums in zip(result,values,strict=True)}


def losses(model,ids):
    return {k:dict(tokens=v.numel()-1,nll=float(model(input_ids=v,labels=v,use_cache=False).loss)) for k,v in ids.items()}


def compare(a,b):
    local={}
    for split in ("weight","A","B","C"):
        av=[v[split] for v in a["sse"].values()]
        bv=[b["sse"][k][split] for k in a["sse"]]
        local[split]=dict(pooled=math.fsum(av)/math.fsum(bv),
            median=statistics.median(x/y for x,y in zip(av,bv)),lower=sum(x<y for x,y in zip(av,bv)))
    return local


def loss_summary(rows):
    stats={}
    for domain in [*corpus.C,"all"]:
        group=[x for k,x in rows.items() if domain=="all" or k.startswith(domain+"/")]
        count=sum(x["tokens"] for x in group)
        stats[domain]=dict(tokens=count,nll=math.fsum(x["tokens"]*x["nll"] for x in group)/count,
                           macro_ppl=math.exp(statistics.mean(x["nll"] for x in group)))
    return stats


def summarize(r):
    arms=r["arms"]
    results={}
    stats={key:loss_summary(v["losses"]) for key,v in arms.items()}
    for split,other in (("A","B"),("B","A")):
        label=split+"_feedback"
        control=split+"_gain"
        s=compare(arms[label],arms[control])
        delta={k:stats[label][k]["nll"]-stats[control][k]["nll"] for k in stats[label]}
        ratio={k:stats[label][k]["macro_ppl"]/stats["bf16"][k]["macro_ppl"] for k in corpus.C}
        gates=dict(cross_sse=s[other]["pooled"]<=.95,c_sse=s["C"]["pooled"]<=.95 and s["C"]["median"]<1,
            token_nll=delta["all"]<=-.005,static=stats[label]["all"]["nll"]<stats["static"]["all"]["nll"],
            domains=max(delta[k] for k in corpus.C)<=.02,bf16_ppl=max(ratio.values())<=1.30)
        results[split]=dict(gates=gates,passes=all(gates.values()),feedback_vs_gain=s,
                            gain_vs_static=compare(arms[control],arms["static"]),nll_delta=delta,macro_ratio=ratio)
    return dict(losses=stats,results=results,passes_both=all(x["passes"] for x in results.values()))


def verify(r):
    import re
    require(r["contract"]==contract() and r["complete"] is True,"contract")
    require(r["config"]["vocab_size"]==151936 and r["config"]["tie_word_embeddings"] is True,"vocab")
    _,expected=plan(r["config"])
    require(r["plan"]==expected,"budget")
    docids=corpus.documents("C")
    require(list(r["arms"])==["bf16",*ARMS] and r["locked_before_C"] is True,"arm set")
    require(list(r["tokens"])==["A","B",*docids] and
            all(2<=len(ids)<=768 and all(type(x) is int and 0<=x<151936 for x in ids) for ids in r["tokens"].values()),
            "token evidence")
    require(len({tuple(v) for v in r["tokens"].values()})==len(r["tokens"]),"token overlap")
    mats={n for n,w in shapes().items() if w.ndim==2 and n!=EMBED}
    seen=set()
    shared={}
    for key,arm in r["arms"].items():
        require(arm["losses"].keys()==docids.keys(),"document set")
        for name,d in arm["losses"].items():
            require(d["tokens"]==len(r["tokens"][name])-1 and 0<d["nll"]<100,"document loss")
        if key=="bf16":continue
        require(arm["sizes"]==expected["sizes"] and list(arm["sizes"])==list(expected["sizes"]) and
                arm["bytes"]==expected["bytes"]<=LIMIT and re.fullmatch("[a-f0-9]{64}",arm["sha256"])
                and arm["sha256"] not in seen,"stream "+key)
        seen.add(arm["sha256"])
        require(arm["packet_sha256"].keys()==expected["sizes"].keys(),"hashes")
        for n,d in arm["packet_sha256"].items():
            require(re.fullmatch("[a-f0-9]{64}",d) and (n in mats or shared.setdefault(n,d)==d),"shared packet")
        require(arm["sse"].keys()==mats,"projection scope")
        for values in arm["sse"].values():
            require(set(values)=={"weight","A","B","C"} and all(0<v<math.inf for v in values.values()),"SSE")
    phases=r["phases"]
    names=["load","capture_A","capture_B","warmup",*["encode_"+a for a in ARMS],"bf16_C","capture_C","reference"]
    for key in ARMS:
        names.extend(["decode_"+key,"sse_"+key,"loss_"+key])
    require(list(phases)==names and math.fsum(p["wall_s"] for p in phases.values())<=r["job_s"],"phase order")
    for p in phases.values():
        require(0<p["wall_s"]<math.inf and 0<p["cuda_event_ms"]<math.inf and
                0<p["before_bytes"]<=p["peak_bytes"]<=p["reserved_bytes"] and p["after_bytes"]<=p["peak_bytes"],"timing")
    require(r["summary"]==summarize(r),"gate mismatch")
    print("PASS stream accounting, 252 matrices x 5 arms x 4 errors, 96 document losses and gates",flush=True)


@torch.inference_mode()
def run(path):
    import transformers
    start=time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    r=dict(contract=contract(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
           transformers=transformers.__version__,tokens={},arms={"bf16":{}},phases={},complete=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    old.write(path,r)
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
    h=c.hadamard("cuda")
    levels={b:torch.tensor(v,device="cuda") for b,v in LEVELS.items()}
    opts=dict(revision=REV,local_files_only=True)
    def load():
        tok=transformers.AutoTokenizer.from_pretrained(MODEL,**opts)
        model=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,
              device_map={"":0},low_cpu_mem_usage=True,**opts).eval().requires_grad_(False)
        return tok,model
    tok,model=phase("load",load)
    state=model.state_dict()
    require(state[HEAD].data_ptr()==state[EMBED].data_ptr(),"expected tied head")
    state.pop(HEAD)
    require({n:tuple(w.shape) for n,w in state.items()}=={n:tuple(w.shape) for n,w in shapes().items()} and
            all(w.dtype==torch.bfloat16 for w in state.values()),"shape or dtype")
    state={n:state[n] for n in shapes()}
    r["config"]=json.loads(model.config.to_json_string(use_diff=False))
    header,r["plan"]=plan(r["config"])
    print("whole-stream bytes",r["plan"]["bytes"],flush=True)
    def tokenize(key,text):
        ids=tok(text,return_tensors="pt").input_ids.to(model.device)
        require(2<=ids.numel()<=768,"length")
        r["tokens"][key]=ids[0].tolist()
        return ids
    features={}
    for split in ("A","B"):
        x=tokenize(split,"\n\n".join(corpus.documents(split).values()))
        features[split]=phase("capture_"+split,lambda:capture(model,x))
        require(len(features[split])==252,"missing projection")
    def warmup():
        gen=torch.Generator(device=h.device).manual_seed(SEED)
        for key in ("self_attn.k_proj","self_attn.q_proj","mlp.gate_proj"):
            n=f"model.layers.0.{key}.weight"
            w=state[n]
            raw=packet(n,w,rate(n,w),features["A"][n],h,levels,gen,True)
            restore(n,torch.empty_like(w),raw,h,levels)
    phase("warmup",warmup)
    streams={}
    for key in ARMS:
        fit={} if key=="static" else features[key[0]]
        packets,digest=phase("encode_"+key,lambda:encode(state,header,r["plan"]["bits"],fit,key.endswith("_feedback"),h,levels))
        sizes={n:len(v) for n,v in packets.items()}
        total=len(header)+sum(sizes.values())
        require(sizes==r["plan"]["sizes"] and total==r["plan"]["bytes"]<=LIMIT,"stream accounting")
        r["arms"][key]=dict(bytes=total,sizes=sizes,sha256=digest,packet_sha256={n:gain.sha(v) for n,v in packets.items()})
        streams[key]=packets
        old.write(path,r)
    del packets
    r["locked_before_C"]=True
    r["packet_bank_bytes"]=sum(x["bytes"] for k,x in r["arms"].items() if k!="bf16")
    old.write(path,r)
    tests={k:tokenize(k,text) for k,text in corpus.documents("C").items()}
    r["arms"]["bf16"]["losses"]=phase("bf16_C",lambda:losses(model,tests))
    def capture_c():
        captures=[capture(model,t) for t in tests.values()]
        return {n:torch.cat([d[n] for d in captures]) for n in features["A"]}
    features["C"]=phase("capture_C",capture_c)
    reference=phase("reference",lambda:{n:state[n].clone() for n in features["A"]})
    for key in ARMS:
        stream=streams.pop(key)
        def decode():
            for n,w in state.items():
                restore(n,w,stream[n],h,levels)
        phase("decode_"+key,decode)
        del stream
        r["arms"][key]["sse"]=phase("sse_"+key,lambda:local_error(state,reference,features))
        r["arms"][key]["losses"]=phase("loss_"+key,lambda:losses(model,tests))
        old.write(path,r)
    r.update(summary=summarize(r),complete=True,job_s=time.perf_counter()-start)
    old.write(path,r)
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
                receipt["output_hashes"][args.verify.name]==gain.sha(raw) and job["hashes"]==contract()["sources"] and
                job["argv"]==[Path(__file__).name,"--seed",str(SEED),"--out","result.json"],"archive receipt")
        data=json.loads(raw)
        verify(data)
        if args.out:
            with args.out.open("x") as out:
                json.dump(dict(verified=True,input_sha256=gain.sha(raw),summary=data["summary"],phases=data["phases"],
                               bytes=data["plan"]["bytes"],bpp=data["plan"]["bpp"],policy=POLICY),out,indent=2,allow_nan=False)
        print(data["summary"]["results"])
    else:
        require(args.out is not None,"--out required")
        run(args.out)
