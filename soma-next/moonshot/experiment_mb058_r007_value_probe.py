"""MB-058 r007. Paired inverse-RoPE cache diagnostics and a 5 MiB trial.

Two independent Rust prefixes have the same symbols with different constants.
No query-specific compression. The lexical baseline selects one complete module
by exact identifier at query time and is specific to this synthetic grammar.
All file sizes are on-disk lengths. No network or cold-storage model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import tempfile
import time

import experiment_mb058_r006_split_kv as prior

REV = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
PRIOR_SHA = "7a6e4ac4a8b6f420712348b05db49955d14b8abf9e34cabc1fc5c0ececc7a8c6"
LIMIT = 5*2**20
CANDIDATE = "i4_k20_v42"
CODECS = ("raw","q4","joint30","split14_18","k14_only","v18_only",CANDIDATE)
ARMS = ("text","lexical","resident",*CODECS)
HEADER = prior.fixture().split("pub mod ",1)[0]
FIELDS = ("RPC_PORT","MAX_RING_SLOTS")
CAP = 8


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def prefixes(seed):
    # The same identifier never has the same value in both prefixes. Four digits
    # everywhere to avoid learning value length or an arithmetic progression.
    values = iter(random.Random(seed).sample(range(1000,10000),192))
    result = []
    for _ in range(2):
        blocks = []
        for i in range(48):
            blocks.append(f"pub mod crate_mod_{i:02d} {{\n"
                f"    pub const RPC_PORT_{i:02d}: u16 = {next(values)};\n"
                f"    pub const MAX_RING_SLOTS_{i:02d}: usize = {next(values)};\n"
                f"    pub fn check_epoch_{i:02d}(e: u64) -> bool {{ e >= {i*3} }}\n}}\n")
        result.append(HEADER+"".join(blocks))
    return result


def probes(seed):
    ids = [f"{f}_{i:02d}" for i in prior.PROBES for f in FIELDS]
    random.Random(seed+1).shuffle(ids)
    return ids


def question(identifier):
    return f"\nQuestion: What is {identifier}? Answer ONLY the integer.<|im_end|>\n<|im_start|>assistant\n"


def lexical(source,identifier):
    matches = [b for b in source.split("pub mod ")[1:] if re.search(r"\b"+re.escape(identifier)+r"\b",b)]
    if len(matches)!=1:
        raise ValueError("lookup not unique")
    return HEADER+"pub mod "+matches[0]


def expected(source,identifier):
    (value,) = re.findall(r"pub const "+re.escape(identifier)+r": \w+ = (\d+);",source)
    return value


def i4_pack(x):
    if x.shape[-1]%2:
        raise ValueError("odd-code width")
    nib = (x+8).to(torch.uint8)
    return nib[...,::2] | (nib[...,1::2]<<4)


def i4_unpack(x):
    return torch.stack((x&15,x>>4),dim=-1).flatten(-2).to(torch.int8)-8


def quant(x,dim,bits):
    limit = (1<<(bits-1))-1
    scale = (x.abs().amax(dim=dim,keepdim=True)/limit).clamp_min(2**-24).half()
    code = (x/scale.float()).round().clamp(-limit,limit).to(torch.int8)
    return (i4_pack(code) if bits==4 else code),scale


def component(matrix,ranks):
    mu = matrix.mean(dim=0,keepdim=True)
    u,s,vh = torch.linalg.svd(matrix-mu,full_matrices=False)
    for rank,bits in ranks:
        code,scale = quant(u[:,:rank]*s[:rank],0,bits)
        yield code,scale,vh[:rank].half(),mu.half()


def positions(rotary,sample,length):
    pos = torch.arange(length,device=sample.device)[None]
    return tuple(t.unsqueeze(1) for t in rotary(sample,pos))


def build(k,v,rotary):
    # k and v are [layers, batch=1, heads, tokens, dim]. All decompositions
    # are fit offline to the prefix alone. Reuse the same K14 and V18 bytes.
    _,_,_,length,_ = k.shape
    result = {"raw":{"k":k,"v":v}}
    # Post-RoPE K scaled by channel across prefix; V by token/head/group64.
    kc,ks = quant(k.float(),-2,4)
    vc,vs = quant(v.float().unflatten(-1,(-1,64)),-1,4)
    result["q4"] = dict(kc=kc,ks=ks,vc=vc,vs=vs)
    cos,sin = positions(rotary,k[0],length)
    bank = {name:[] for name in ("joint","k14","v18","k20","v42")}
    for key,val in zip(k,v):
        pre = key.float()*cos.float()-prior.rotate_half(key.float())*sin.float()
        a,b = (x.transpose(1,2).reshape(length,-1) for x in (pre,val.float()))
        (joint,) = component(torch.cat((a,b),dim=-1),[(30,8)])
        k14,k20 = component(a,[(14,8),(20,4)])
        v18,v42 = component(b,[(18,8),(42,4)])
        for name,parts in zip(bank,(joint,k14,v18,k20,v42)):
            bank[name].append(parts)

    def stacked(name,label):
        return {label+suffix:torch.stack(items).contiguous()
                for suffix,items in zip(("c","s","b","m"),zip(*bank[name]))}

    k14,v18 = stacked("k14","k"),stacked("v18","v")
    result.update(joint30=stacked("joint","j"),split14_18={**k14,**v18},
                  k14_only={**k14,"v":v},v18_only={"k":k,**v18},
                  i4_k20_v42={**stacked("k20","k"),**stacked("v42","v")})
    return result


def write_files(directory,source,bank):
    from safetensors.torch import save_file
    paths = {"text":directory/"source.rs"}
    paths["text"].write_bytes(source.encode())
    for arm,parts in bank.items():
        path = directory/(arm+".safetensors")
        save_file({k:v.contiguous().cpu() for k,v in parts.items()},str(path))
        paths[arm] = path
    return paths


def restore(raw,arm,rotary,device,heads):
    from safetensors.torch import load
    x = {k:v.to(device) for k,v in load(raw).items()}
    dtype = torch.bfloat16
    if arm=="raw":
        return x["k"],x["v"]
    if arm=="q4":
        def unpack(label):
            return i4_unpack(x[label+"c"]).to(dtype)*x[label+"s"].to(dtype)
        return unpack("k"),unpack("v").flatten(-2)

    def matrix(label):
        c = x[label+"c"]
        if arm==CANDIDATE:
            c = i4_unpack(c)
        latent = c.to(dtype)*x[label+"s"].to(dtype)
        return torch.bmm(latent,x[label+"b"].to(dtype))+x[label+"m"].to(dtype)

    def split(m):
        return m.reshape(m.shape[0],1,m.shape[1],heads,-1).transpose(2,3).contiguous()

    if arm=="joint30":
        pre,v = map(split,matrix("j").chunk(2,-1))
    else:
        v = x["v"] if "v" in x else split(matrix("v"))
        if "k" in x:
            return x["k"],v
        pre = split(matrix("k"))
    cos,sin = positions(rotary,pre[0],pre.shape[-2])
    return (pre*cos+prior.rotate_half(pre)*sin).contiguous(),v


def relative(a,b):
    return float(torch.linalg.vector_norm(a.float()-b.float())/torch.linalg.vector_norm(b.float()))


def summarize(rows,sizes):
    def summarize_arm(arm):
        selected = [r for r in rows if r["arm"]==arm]
        successes = {(r["prefix"],r["symbol"]) for r in selected if r["exact"]}
        baseline = {(r["prefix"],r["symbol"]) for r in rows if r["arm"]=="text" and r["exact"]}
        paired = sum((1,s) in successes for n,s in successes if n==0)
        stats = dict(n=len(selected),exact=len(successes),both_prefixes=paired,
                     gained_vs_text=len(successes-baseline),lost_vs_text=len(baseline-successes),
                     exact_by_prefix=[sum(p==n for p,s in successes) for n in (0,1)],
                     mean_output_tokens=statistics.mean(r["generated"] for r in selected),
                     truncated=sum(r["truncated"] for r in selected),bytes_by_prefix=sizes[arm])
        for field in ("read_ms","prepare_ms","prefill_ms","ttft_ms","decode_ms","total_ms"):
            times = sorted(r[field] for r in selected)
            stats[field] = dict(mean=statistics.mean(times),median=statistics.median(times),
                                p95=times[math.ceil(.95*len(times))-1])
        return stats

    summary = {name:summarize_arm(name) for name in ARMS}
    cand = summary[CANDIDATE]
    valid = all(min(summary[a]["exact_by_prefix"])>=22 for a in ("text","resident","raw"))
    passed = (max(sizes[CANDIDATE])<LIMIT and cand["lost_vs_text"]==0
              and min(cand["exact_by_prefix"])>=22 and
              0<cand["ttft_ms"]["mean"]<min(100,summary["text"]["ttft_ms"]["mean"]))
    return summary,("KEEP_LOOKUP_ONLY" if passed else "KILL") if valid else "INVALID_CONTROLS"


def measure(arm,symbol,host,tok,paths,resident,stops):
    from transformers import DynamicCache
    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()
    def encode(text):
        return tok(text,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
    start = stamp()
    blob = None if arm=="resident" else paths["text" if arm=="lexical" else arm].read_bytes()
    read = time.perf_counter()
    q = encode(question(symbol))
    cache = DynamicCache()
    if arm in ("text","lexical"):
        source = blob.decode()
        p = encode(lexical(source,symbol) if arm=="lexical" else source)
        length = p.shape[1]
        prompt = torch.cat((p,q),dim=1)
    else:
        k,v = resident if arm=="resident" else restore(blob,arm,host.model.rotary_emb,"cuda",host.config.num_key_value_heads)
        length = k.shape[-2]
        for layer in range(k.shape[0]):
            cache.update(k[layer],v[layer],layer)
        prompt = q
    prepared = stamp()
    def step(ids):
        output = host(input_ids=ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
        return output.logits[:,-1:,:].argmax(-1)
    token = step(prompt)
    idx = token.item()
    first = stamp()
    if cache.get_seq_length()!=length+q.shape[1]:
        raise ValueError("unexpected cache length")
    answer = [idx]
    while answer[-1] not in stops and len(answer)<CAP:
        token = step(token)
        answer.append(token.item())
    text = tok.decode(answer,skip_special_tokens=True)
    end = stamp()
    return dict(arm=arm,symbol=symbol,prefix_tokens=length,prefill_tokens=prompt.shape[1],
                generated=len(answer),text=text,truncated=answer[-1] not in stops,
                read_ms=1000*(read-start),prepare_ms=1000*(prepared-read),
                prefill_ms=1000*(first-prepared),ttft_ms=1000*(first-start),
                decode_ms=1000*(end-first),total_ms=1000*(end-start))


def run(seed,out,directory):
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(prior.MODEL,revision=REV,local_files_only=True)
    host = AutoModelForCausalLM.from_pretrained(prior.MODEL,revision=REV,local_files_only=True,
                                               dtype=torch.bfloat16,device_map={"":0}).eval()
    quantized = prior.quantize_spine_asym_4bit_inplace(host,64)
    eos = host.generation_config.eos_token_id
    stops = set(eos if isinstance(eos,list) else [eos])
    info = dict(experiment="MB-058_r007",seed=seed,model=prior.MODEL,revision=REV,
        prior_sha256=PRIOR_SHA,script_sha256=sha(Path(__file__).read_bytes()),
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
        quantization="r006 simulated Q4 group64 weights, BF16 compute and resident weights",
        quantized_tensors=quantized,arms=ARMS,candidate=CANDIDATE,
        gate="Text, resident and file BF16 >=22/24 each prefix. Candidate <5 MiB each, >=22/24 each, "
             "zero lost exact answers vs text and pooled mean TTFT <100 ms and below text.",
        timing="One warmup/arm/prefix. Randomized arm order per symbol. Batch one. Read may hit OS cache. "
               "Prepare includes tokenization, H2D, KV restoration and cache install. Prefill includes first "
               "argmax to CPU. Decode includes subsequent tokens through EOS or cap and detokenization. "
               "TTFT = read + prepare + prefill. Wall clock with CUDA barriers. No network measurement.",
        scope="Two synthetic fixtures paired by symbol. No independent trials or general code inference. "
              "Lexical uses full source bytes and extracts a whole module. Resident uses logical BF16 GPU bytes. "
              "Other KV sizes include safetensors metadata. Decoder, model and tokenizer shared. "
              "Each codec materializes dense KV on GPU. Timings exclude shared offline build. "
              "r006 revision unknown. New numbers are within-run comparisons.",
        cap=CAP,prefixes=[],rows=[],verdict="INCOMPLETE")
    out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        tmp = out.with_suffix(".partial")
        tmp.write_text(json.dumps(info,indent=2,allow_nan=False))
        tmp.replace(out)
    sizes = {arm:[] for arm in ARMS}
    rng = random.Random(seed+2)
    for index,source in enumerate(prefixes(seed)):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        ids = tok(source,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
        cache = prior.cache_of(host(input_ids=ids,use_cache=True,logits_to_keep=1))
        k,v = (torch.stack(g) for g in zip(*(prior.get_kv_tensors(cache,i) for i in range(len(host.model.layers)))))
        del cache
        assert k.shape==v.shape==(36,1,2,ids.shape[1],128)
        torch.cuda.synchronize()
        off = time.perf_counter()
        bank = build(k,v,host.model.rotary_emb)
        paths = write_files(directory,source,bank)
        del bank
        torch.cuda.synchronize()
        built = time.perf_counter()
        meta = dict(index=index,source_sha256=sha(source.encode()),tokens=ids.shape[1],
                    offline_prefix_s=off-begin,offline_all_codecs_write_s=built-off,files={})
        for arm in ARMS:
            if arm=="resident":
                size = (k.numel()+v.numel())*k.element_size()
                meta["files"][arm] = dict(logical_gpu_bytes=size)
            else:
                path = paths["text" if arm=="lexical" else arm]
                size = path.stat().st_size
                item = dict(bytes=size,sha256=sha(path.read_bytes()))
                if arm in CODECS:
                    a,b = restore(path.read_bytes(),arm,host.model.rotary_emb,"cuda",k.shape[2])
                    assert a.shape==k.shape and b.shape==v.shape
                    item.update(post_rope_k_relative_l2=relative(a,k),v_relative_l2=relative(b,v))
                    if arm in ("raw","v18_only"):
                        assert torch.equal(a,k)
                    if arm in ("raw","k14_only"):
                        assert torch.equal(b,v)
                    del a,b
                meta["files"][arm] = item
            sizes[arm].append(size)
        info["prefixes"].append(meta)
        print(meta,flush=True)
        save()
        for arm in ARMS:
            measure(arm,"RPC_PORT_01",host,tok,paths,(k,v),stops)
        torch.cuda.reset_peak_memory_stats()
        for symbol in probes(seed):
            for arm in rng.sample(ARMS,len(ARMS)):
                row = measure(arm,symbol,host,tok,paths,(k,v),stops)
                target = expected(source,symbol)
                row.update(prefix=index,expected=target,exact=not row["truncated"] and row["text"].strip()==target)
                info["rows"].append(row)
            print(index,symbol,"done",len(info["rows"]),flush=True)
            save()
        meta["peak_allocated_bytes_online"] = torch.cuda.max_memory_allocated()
        del k,v
    assert len(info["rows"])==480
    info["summary"],info["verdict"] = summarize(info["rows"],sizes)
    save()
    for arm,r in info["summary"].items():
        print(arm,r["exact"],r["both_prefixes"],r["bytes_by_prefix"],round(r["ttft_ms"]["mean"],2),flush=True)
    print(info["verdict"],flush=True)


def self_test():
    from safetensors.torch import load
    torch.manual_seed(58)
    torch.set_num_threads(1)
    a,b = prefixes(58007)
    symbols = probes(58007)
    assert len(set(symbols))==24 and "RPC_PORT_01" not in symbols
    for s in symbols:
        assert expected(a,s)!=expected(b,s) and expected(a,s)==expected(lexical(a,s),s)
        assert expected(a,s) not in question(s)
    codes = torch.arange(-8,8,dtype=torch.int8)
    assert torch.equal(i4_unpack(i4_pack(codes)),codes)
    def rotary(sample,pos):
        theta = (pos.float().unsqueeze(-1)*.07).expand(1,-1,64)
        return theta.cos().to(sample.dtype),theta.sin().to(sample.dtype)
    k,v = torch.randn(2,2,1,2,55,64,dtype=torch.bfloat16)
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_files(Path(tmp),a,build(k,v,rotary))
        outputs = {arm:restore(paths[arm].read_bytes(),arm,rotary,"cpu",2) for arm in CODECS}
        for arm,(x,y) in outputs.items():
            assert x.shape==k.shape and y.shape==v.shape and math.isfinite(relative(x,k)+relative(y,v))
        assert torch.equal(outputs["raw"][0],k) and torch.equal(outputs["raw"][1],v)
        assert torch.equal(outputs["k14_only"][1],v) and torch.equal(outputs["v18_only"][0],k)
        assert torch.equal(outputs["k14_only"][0],outputs["split14_18"][0])
        assert torch.equal(outputs["v18_only"][1],outputs["split14_18"][1])
        assert relative(outputs["q4"][0],k)<.2 and relative(outputs["q4"][1],v)<.2
        candidate = load(paths[CANDIDATE].read_bytes())
        assert candidate["kc"].shape[-1]==10 and candidate["vc"].shape[-1]==21
    rows = [dict(arm=arm,prefix=i,symbol=s,generated=5,exact=True,truncated=False,read_ms=1,
                 prepare_ms=2,prefill_ms=1,ttft_ms=100 if arm=="text" else 50,decode_ms=10,total_ms=60)
            for arm in ARMS for i in (0,1) for s in symbols]
    sizes = {arm:[LIMIT-1]*2 for arm in ARMS}
    assert summarize(rows,sizes)[1]=="KEEP_LOOKUP_ONLY"
    sizes[CANDIDATE][1] = LIMIT
    assert summarize(rows,sizes)[1]=="KILL"
    sizes[CANDIDATE][1] -= 1
    rows[-1]["exact"] = False
    assert summarize(rows,sizes)[1]=="KILL"
    for r in rows[:3]:
        r["exact"] = False
    assert summarize(rows,sizes)[1]=="INVALID_CONTROLS"
    print("PASS paired fixture, CPU SVD/packing/file restore, isolated channels, gate")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=58007)
    parser.add_argument("--out",type=Path,default=Path("mb058_r007_results.json"))
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if sha(Path(prior.__file__).read_bytes())!=PRIOR_SHA:
        raise ValueError("unexpected r006 helper")
    import torch
    prior.torch = torch
    with torch.no_grad():
        if args.self_test:
            self_test()
        else:
            with tempfile.TemporaryDirectory() as tmp:
                run(args.seed,args.out,Path(tmp))
