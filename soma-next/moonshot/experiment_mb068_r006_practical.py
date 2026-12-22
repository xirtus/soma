"""MB-068 r006. Full weight streams. Evaluation labels and Rust harnesses stay local."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
import experiment_mb068_r005_protection as p
import experiment_mb060_r004_decimal as old
import mb068_r006_panel as panel

c=p.codec
REV="488639f1ff808d1d3d0ba301aef8c11461451ec5"
MODEL="Qwen/Qwen2.5-Coder-3B-Instruct"
SEED=6805  # retain the exact r005 shuffled layout
ARMS=("bf16","q4","q2_raw_vocab","q2","edge","shuffle")
LIMIT=1_400_000_000
CAP=256
BATCH=4
CHUNK=4096
SYSTEM=old.SYSTEM
POLICY=dict(
    primary="q2 under 1.4 billion serialized bytes including unique vocabulary, vectors, metadata. "
            "All MLP projections use dual-coset 2.25 effective bits plus channel scale/header. Attention Q4.",
    diagnostics="q2_raw_vocab isolates vocabulary compression. q4 applies Q4 to all matrices. "
                "edge and shuffle share r005's 44 Q3/6 Q4 MLP upgrades by type. Only layer indices differ.",
    gate="At least 14/24 new tasks and >=5/12 in each kind. No more than two net hits below BF16 overall "
         "or in either kind. Macro PPL <=1.30x BF16 in each of three fresh domains. All requirements conjunctive. "
         "Report every arm independently, no selection. Old PPL domains are diagnostic only.",
    generation="Greedy batches of four with left padding. Measured GPU-synchronized generate time per batch. "
               "Aggregate seconds per hit includes unsuccessful batches. Not single-request latency.",
    limits="One predeclared panel, no confidence or generalization claims. Shared public calibration. "
           "Raw packets decoded into BF16. Stream excludes tokenizer, runtime, KV and implementation.")
EMBED="model.embed_tokens.weight"
HEAD="lm_head.weight"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def sources():
    return {Path(f).name:sha(Path(f).read_bytes()) for f in (
        __file__,panel.__file__,old.__file__,p.__file__,c.__file__,c.eval_gate.__file__,
        p.prior.__file__,old.gate.__file__)}


def corpora():
    return {**panel.FRESH,"old_rust":c.eval_gate.HELD_OUT_DOMAINS,"old_prose":p.prior.PROSE,
            **{"old_"+k:v for k,v in p.FRESH.items()}}


def inputs():
    data=dict(cases=panel.cases(),ppl=corpora(),calibration=c.CAL)
    texts=[*c.CAL,*(t["prompt"] for t in data["cases"]),*(s for d in corpora().values() for s in d.values())]
    require(len(set("".join(t.split()) for t in texts))==len(texts),"overlap")
    return data


def layout(label):
    if label in ("edge","shuffle"):
        order=list(range(36))
        if label=="shuffle":
            random.Random(SEED).shuffle(order)
        else:
            order.sort(key=lambda i:min(i,35-i))
        high=set(order[:2])
        mid=set([(i,j) for j in range(3) for i in order if i not in high][:44])
        return [[4 if i in high else 3 if (i,j) in mid else 2 for j in range(3)] for i in range(36)]
    return [[{"bf16":16,"q4":4,"q2":2,"q2_raw_vocab":2}[label]]*3 for _ in range(36)]


def specs(vocab,tied):
    state={EMBED:(vocab,2048)}
    for i in range(36):
        root=f"model.layers.{i}."
        for key,out in zip(p.ATTN,(2048,256,256,2048)):
            name=root+"self_attn."+key+"."
            state[name+"weight"]=(out,2048)
            if key!="o_proj":
                state[name+"bias"]=(out,)
        for key in p.MLP:
            state[root+"mlp."+key+".weight"]=(2048,11008) if key=="down_proj" else (11008,2048)
        for key in ("input_layernorm","post_attention_layernorm"):
            state[root+key+".weight"]=(2048,)
    state["model.norm.weight"]=(2048,)
    if not tied:
        state[HEAD]=(vocab,2048)
    return state


def rate(name,label,plan):
    if label=="bf16" or not name.endswith(".weight") or "norm.weight" in name:
        return 16
    if name in (HEAD,EMBED):
        return 16 if label=="q2_raw_vocab" else 4
    if ".self_attn." in name:
        return 4
    return plan[int(name.split(".")[2])][p.MLP.index(name.split(".")[-2])]


def lengths(name,shape,bits):
    n=math.prod(shape)
    if bits==16:
        return 2*n
    require(bits in (2,3,4) and len(shape)==2 and n%1024==0,"invalid matrix")
    packets=math.ceil(shape[0]/CHUNK) if name in (HEAD,EMBED) else 1
    return packets*(p.META.size+2*shape[1])+n*{2:9,3:13,4:18}[bits]//32


def manifest(config,label):
    plan=layout(label)
    shapes=specs(config["vocab_size"],config["tie_word_embeddings"])
    entries=[[n,list(s),rate(n,label,plan)] for n,s in shapes.items()]
    sizes={n:lengths(n,s,b) for n,s,b in entries}
    header=c.frame(dict(codec="MB068-r006",checkpoint=MODEL,revision=REV,config=config,entries=entries,
             alias={HEAD:EMBED} if config["tie_word_embeddings"] else {},endian="little",books=p.BOOKS,
             layout="raw BF16 for 16 else MB068-r005, split vocab by rows",vocab_chunk=CHUNK))
    proj=c.frame(dict(codec="MB068-r005",books=p.BOOKS,layers=36,order=p.ATTN+p.MLP))
    projections=[n for n,s,b in entries if len(s)==2 and n not in (HEAD,EMBED)]
    pp=sum(math.prod(shapes[n]) for n in projections)
    pb=len(proj)+sum(sizes[n] for n in projections)
    params=sum(math.prod(s) for s in shapes.values())
    total=len(header)+sum(sizes.values())
    return header,dict(plan=plan,tensor_bytes=sizes,header_bytes=len(header),header_sha256=sha(header),
         stream_bytes=total,bpp=8*total/params,params=params,projection_bytes=pb,projection_bpp=8*pb/pp,
         projection_params=pp,decoded_bytes=2*params,within_limit=total<=LIMIT)


def encode(name,w,bits,scale,h,tables):
    if bits==16:
        return c.raw(w)
    chunks=w.split(CHUNK) if name in (HEAD,EMBED) else [w]
    return b"".join(p.encode(block,scale,bits,h,tables) for block in chunks)


def restore(name,w,bits,packet,h,tables):
    require(len(packet)==lengths(name,w.shape,bits),"packet bytes "+name)
    if bits==16:
        w.copy_(torch.frombuffer(bytearray(packet),dtype=torch.bfloat16).view_as(w))
        return
    offset=0
    for block in (w.split(CHUNK) if name in (HEAD,EMBED) else [w]):
        size=lengths(name,block.shape,bits)
        require(p.META.unpack_from(packet,offset)==(*block.shape,bits),"packet metadata")
        block.copy_(p.decode(packet[offset:offset+size],h,tables))
        offset+=size
    require(offset==len(packet),"trailing bytes")


def bank(state,moments,h,tables):
    packets={}
    for name,w in state.items():
        if w.ndim==1 or name in (EMBED,HEAD):
            scale=torch.ones(w.shape[-1],device=w.device,dtype=torch.float16)
        else:
            i,key=int(name.split(".")[2]),name.split(".")[-2]
            s=moments[i,key].clamp_min(1e-8).pow(.65 if key in p.ATTN else .45)
            scale=(s/s.mean()).clamp(.25,4).half()
        for bits in sorted({rate(name,a,layout(a)) for a in ARMS[1:]}):
            buf=encode(name,w,bits,scale,h,tables)
            require(len(buf)==lengths(name,w.shape,bits),"bad packet "+name)
            packets[name,bits]=buf
    return packets


def stream(config,state,label,h,tables,packets):
    header,info=manifest(config,label)
    digest=hashlib.sha256(header)
    hashes={}
    size=len(header)
    for n,_,bits in c.unframe(header)[0]["entries"]:
        w=state[n]
        buf=c.raw(w) if label=="bf16" else packets[n,bits]
        digest.update(buf)
        hashes[n]=sha(buf)
        size+=len(buf)
        if label!="bf16":
            restore(n,w,bits,buf,h,tables)
    require(size==info["stream_bytes"],"serialized stream")
    return dict(**info,sha256=digest.hexdigest(),packet_sha256=hashes)


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def generate(model,tok,cases):
    eos=model.generation_config.eos_token_id
    stops=[eos] if isinstance(eos,int) else list(eos)
    rows=[]
    batches=[]
    for offset in range(0,len(cases),BATCH):
        group=cases[offset:offset+BATCH]
        prompts=[tok.apply_chat_template([dict(role="system",content=SYSTEM),dict(role="user",content=t["prompt"])],
                tokenize=False,add_generation_prompt=True) for t in group]
        batch=tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
        start=stamp()
        out=model.generate(**batch,max_new_tokens=CAP,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)
        elapsed=stamp()-start
        prompt=batch.input_ids.tolist()
        ids=out[:,batch.input_ids.size(1):].tolist()
        batches.append(dict(offset=offset,seconds=elapsed,steps=len(ids[0])))
        for case,x,y in zip(group,prompt,ids,strict=True):
            k=next((i+1 for i,t in enumerate(y) if t in stops),len(y))
            rows.append(dict(id=case["id"],input_ids=x,generated_ids=y[:k],text=tok.decode(y[:k],skip_special_tokens=True)))
    return dict(stops=stops,rows=rows,batches=batches)


@torch.inference_mode()
def run(args):
    import transformers
    require(args.seed==SEED,"seed locked for r005 placement control")
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    start=stamp()
    data=inputs()
    opts=dict(revision=REV,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(MODEL,padding_side="left",**opts)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    model=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,
        device_map={"":0},low_cpu_mem_usage=True,**opts).eval().requires_grad_(False)
    config=json.loads(model.config.to_json_string(use_diff=False))
    state=model.state_dict()
    tied=state[HEAD].data_ptr()==state[EMBED].data_ptr()
    require(tied==config["tie_word_embeddings"],"alias declaration")
    if tied:
        state.pop(HEAD)
    require(specs(config["vocab_size"],tied)=={k:tuple(v.shape) for k,v in state.items()}
            and all(v.dtype==torch.bfloat16 for v in state.values()),"unexpected model weights")
    report=dict(experiment="MB068_r006",seed=SEED,revision=REV,model=MODEL,torch=str(torch.__version__),
                transformers=transformers.__version__,config=config,gpu=torch.cuda.get_device_name(),
                policy=POLICY,sources=sources(),limit=LIMIT,data=data,system=SYSTEM,batch=BATCH,cap=CAP,
                load_s=stamp()-start,arms={},complete=False)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    old.write(args.out,report)
    begin=stamp()
    h=p.prior.w12.build_hadamard(64,model.device)
    tables=[torch.tensor(v,device=model.device) for v in p.BOOKS]
    moments,_=p.calibrate(model,tok)
    packets=bank(state,moments,h,tables)
    report["encode_and_calibrate_s"]=stamp()-begin
    report["packet_cache_bytes"]=sum(map(len,packets.values()))
    # All bit assignments and codes fixed before measuring any held-out loss or answer.
    for arm in ARMS:
        begin=stamp()
        info=stream(config,state,arm,h,tables,packets)
        info["hash_and_restore_s"]=stamp()-begin
        if arm in ("q2","edge","shuffle"):
            require(info["within_limit"],"over budget")
        begin=stamp()
        info["ppl"]=old.ppl(model,tok,data["ppl"])
        info["ppl_s"]=stamp()-begin
        warm=tok("Time to begin.",return_tensors="pt").input_ids.to(model.device)
        model.generate(warm,max_new_tokens=4,do_sample=False,pad_token_id=tok.pad_token_id)
        info["generation"]=generate(model,tok,data["cases"])
        report["arms"][arm]=info
        report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),elapsed_s=stamp()-start)
        old.write(args.out,report)
        print(arm,info["stream_bytes"],info["bpp"],report["elapsed_s"],flush=True)
    report["complete"]=True
    old.write(args.out,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args())
